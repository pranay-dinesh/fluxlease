# FluxLease

## Paired simulation and four-L4 campaigns

The current policy adds a decode cost of 0.03 times observed mean decode duration per active decode. Each worker initializes from its first positive completion interval and uses an EWMA with weight 0.1 thereafter. The gateway subtracts first-token time from local completion time. This interval includes any stalls after the first token. Active decodes exclude prefills still waiting for their first token. The stateless fallback continues to follow JSQ.

Run the paid campaigns from this directory with a configured Modal account. Keep the local entrypoint connected for the whole GPU job. It submits one call per policy and saves a checkpoint after each. A single four-L4 container holds the servers across calls. The 3,000-second timeout applies per call. The complete campaign can take more than an hour, including startup and long session tails.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -q
modal run --detach scripts/modal_cpu_tier1_campaign.py
modal run scripts/decode_diagnostic.py
python3 scripts/report_tier1.py
modal run --detach scripts/modal_vllm_fluxlease_l4x4.py
modal run scripts/verify_l4x4.py --run-id YYYYMMDD_HHMMSS
```

The Tier 1 report and raw paired data live in `results/tier1_campaign/`. The four ablations each disable one TTFT component. The 960-session seed-0 shock regression is scored under `diagnostic` and excluded from the 12-seed benchmark. Local tests cover estimator behavior under controlled exposure. The optional decode diagnostic compares both feedback modes on the 12 shock traces with and without the extra decode cost. The phase sweep varies the six-phase density ratio and log-normal pause median while keeping the default continuous-wave σ of 1.5.

Four-L4 data live in `results/modal_l4x4/<timestamp>/`. Use that timestamp as the verification run ID. The verifier runs on Modal CPU and replays the archived policy against all requests, then adds the paired contrasts and coverage tables to the report. The randomized starting permutation rotates through three position blocks. This balances broad order effects, but three seeds cannot fully counterbalance all six positions. Always use the archived policy version to replay results from earlier experiments.

## Calibrated two-tier L4 benchmark

Run `modal run scripts/modal_vllm_fluxlease_calibrated.py` with the pilot dependencies and a configured Modal account. The paid job starts two Qwen2.5-7B-Instruct replicas on separate L4s at 0.76 and 0.88 memory utilization. The worker logs supply evaluation capacities. Each worker runs one warmup pair and eight scored cold/warm pairs. A hot sentinel must become cold on reset, then a second reset clears it before each of six policies.

The shared seed fixes 54 starts sampled from six 14-second phases with alternating 1 and 6 weights, 288 prompts, singleton 48-token continuations and log-normal pauses. Each session waits for completion before pausing. The 84-second start horizon does not bound the full replay. Realized concurrency, arrivals, migrations and cache histories can differ. Neither utilization nor eviction rate is set by the input generator.

- `FluxLeasePolicy(feedback_mode="ttft")` is the default, named `fluxlease_ttft`. The first-token callback applies the v3 detector below. It never consumes usage.
- `FluxLeasePolicy(feedback_mode="api_usage")` is named `fluxlease_api`. The completion callback uses realized cached tokens capped at the reusable prefix to correct reservations. Same-worker returns above the length floor supply half-prefix labels regardless of overlap. Missing feedback (`None`) is skipped. For [vLLM 0.21 streamed completions](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/entrypoints/openai/completion/serving.py#L399-L409) with prompt details enabled, zero hits omit the details field. The benchmark verifies this convention on both workers and supplies a zero. Other APIs require their own validation.
- Both modes learn isolated cold TTFTs and fit the same shadow-stack model. After the JSQ fallback, new sessions and migrations favor workers below 90% estimated occupancy after admission if possible, breaking work ties by remaining estimated KV tokens. This preference does not guarantee a proportional split.
- The Ray-style comparison uses previous-session affinity and switches to the shallower queue at a gap of two in-flight requests. It approximates the two-worker fallback and does not implement Ray's distributed prefix tree.

Artifacts go under `results/modal_calibrated/<timestamp>/`. To audit the archived event streams, use a single pytest process with `CALIBRATED_RUN` pointing at the saved directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 pytest -qs scripts/verify_calibrated.py
```

## Previous asymmetric benchmark (v3)

Run the asymmetric benchmark with `modal run scripts/modal_vllm_fluxlease_asymmetric.py` after installing the pilot dependencies. This starts a paid job on two L4s. It saves both workloads, both worker logs, the eight-pair probes after warmup, source snapshots, counter snapshots, request records and summaries under `results/modal_asymmetric/<timestamp>/`. Worker memory utilization is 0.72 and 0.90. Both use a 6,144-token context limit and 4,096-token batch budget. The simulator sweeps below are historical and should run only on remote compute.

The router observes gateway dispatch, first-token and finish events. It tracks each active prefill until first token, marks both sides of every same-worker overlap, and fits cold raw TTFT only from isolated first turns. The regression uses intercept, prompt length and active decodes. The variance update normalizes innovations by their prediction uncertainty to reduce the influence of cold-start slope error. The work estimate combines remaining prefill reservations with the fitted nonnegative concurrency penalty. When no prefill is pending, each active request adds another 0.5 ms to break ties. There is no serial reservation for decode. Before the first sufficiently long reusable prefix, the router delegates selection to JSQ.

For returns to the same worker, v3 skips short or low-SNR prefixes. Raw TTFT within 2.5 standard deviations above the warm prediction counts as a hit. This is a heuristic and depends on calibration. Slower returns are censored for prefill overlap, unusually high TTFT, estimated KV pressure above 85%, or more concurrent decodes than seen during isolated training. Other observations receive the Gaussian likelihood-ratio posterior. The archived request 99 had 12 active decodes and no observed prefill overlap. Request 134 had prefill overlap. The archived regression test holds the observed assignments fixed to avoid attaching measured service times to counterfactual routes.

Each replica independently fits a contaminated logistic transition to its last 80 accepted observations, with weight decay 0.95, contamination 0.03, and a Gaussian prior centered on the initial estimate with twice that standard deviation. The distance for half-prefix survival subtracts half the reusable length from the full stack distance. Routing uses full distance. The fit searches for multiple peaks between 4,096 and 256,000 tokens. A 15% per-update limit protects weakly identified windows. Two consecutive accepted misses below 75% of the estimate with posterior below 0.15 reduce old weights by a further factor of 0.30 and bypass the step limit. Censored returns provide no evidence. A window with almost no labeled misses can leave capacity weakly identified even when hit precision is high.

## Historical Tier 1 pilot (v2)

The descriptions and simulation results below refer to v2. The archived v2 policy and runner are in `results/modal_pilot/20261221_200129/preflight/`. Do not use the current simulator sweep to reproduce or overwrite historical v2 results.

From this directory with Python 3.11 or newer, run the following commands.

```sh
python3 -m pip install -e '.[test]'
python3 -m pytest -q
```

With NumPy and pytest already installed, skip installation. The test configuration loads the local source tree directly.

To exercise radix eviction on one trace, run this from the package directory.

```sh
PYTHONPATH=src python3 - <<'PY'
from fluxlease.policies import FluxLeasePolicy
from fluxlease.sim import ClusterSimulator
from fluxlease.workloads import heterogeneous_shock
trace = heterogeneous_shock(seed=11)
sim = ClusterSimulator(trace.replicas, FluxLeasePolicy(4, seed=11), mode="radix_lru")
print(sim.run(trace))
PY
```

## What the simulator observes

- Each session has a private base chain. The generator interns parent and block-signature pairs, and offsets IDs by session. All lengths are multiples of 16. Each normal turn appends the previous 64-token output and 192 fresh input tokens. First arrivals, lengths, pauses and Gaussian draws are paired across policies.
- A replica starts one prefill at a time and reserves the full deterministic decode budget on admission. When space is tight the FCFS head waits. An abrupt shrink can leave active pins above budget until completion. The oracle sees prompt blocks after prefill and generated blocks at completion. Delayed oracles replay publication and eviction events through the cutoff timestamp.
- Gateway work sums predicted remaining prefill and amortized decode. The baselines use 3 ms overhead, 0.012 ms per input token and 0.1875 ms per expected output token. These chosen constants match the synthetic service parameters at full decode occupancy. FluxLease trains its own prefill model from the first request, using the fitted intercept and slope for dispatch and backlog revisions. It reserves 16 prefill-token equivalents per output token at the dispatch slope and releases the original reservation on completion. This ratio is a heuristic. Until a prefix reaches the 256-token reuse threshold, worker selection follows JSQ exactly. Replica count is fixed at four for the sweep. Finding the least loaded replica is linear in replica count.
- FluxLease v2 maintains a 512-session LRU per worker keyed by session and prefix. It promotes the estimated FCFS head at dispatch or its predecessor’s first token, revises on first token and records actual lengths at finish. Stack distance includes the session and all more recent chains. This approximates residency when admission stalls, sessions share blocks, or the backend reorders prefills. A missing entry has infinite distance and contributes no capacity constraint.
- Per-worker EW-RLS uses an intercept, prompt length and active decodes. Only unqueued new sessions train this model. After eight samples it rejects upper residuals above 3.5 standard deviations. Returns below the SNR floor are skipped. Fast returns count as positive evidence even under load. Queue overlap, implausibly long service or more than 80% estimated memory use censors slow negative observations.
- The 64-observation logistic fit uses decay 0.94, an 8% transition scale with 512-token floor, and a further 0.35 multiplier on previous weights after a shock. The midpoint classifier tests whether at least half the prefix survived, so its threshold is modeled at stack distance less half a prefix. The full-chain lease still uses the entire stack distance. Timing estimates of partial reuse tighten persistent lower and upper bounds. Contradictory evidence resets stale bounds. To limit drift in one-sided windows, the estimate blends one part Newton fit and three parts geometric midpoint, using endpoints regularized toward a factor-of-three range around the prior. With disjoint worker intervals, a peer estimate inside this worker’s bounds can pull the center halfway toward it if the peer’s upper bound is less than 1.25 times its lower bound. This additional heuristic assumes clusters may have repeated capacity tiers.
- An 8% exploration probability applies to ambiguous returns or the first 30 observations subject to the full-hit savings bound. A 90% headroom check overrides affinity when the least-loaded worker has space. When independent capacity intervals no longer overlap, new and likely expired work can favor the free worker with the greatest lower-bound headroom within a 24 ms load differential. This encourages exposure to informative stack distances. When the least-loaded worker is also queued the policy halves the queue penalty to favor locality. With at least two prefills still pending it revises the backlog estimate at the preceding first token. No simulator counters enter the router.
- The simulator scores the complete reusable prefix on the previous worker at arrival. FluxLease predicts survival at probability ≥0.5, independent of its queue decision. TTLs start at completion. Actual token hits are counted at prefill admission, so a request can lose cache residency while queued.
- Overall capacity error includes every dispatch, including post-horizon turns. The shock occurs halfway through the session-start horizon. Worker imbalance is the coefficient of variation of accumulated prefill and decode service durations. Cold recompute counts all uncached prompt tokens, including compulsory misses.

## Scope

The pilot uses synthetic FCFS prefill and fixed output lengths. It does not model chunked scheduling or measure GPU detector precision and recall. The longer wave check changes burst duration as well as session count. Results from different policies also reflect differences in arrivals and cache contents induced by routing.

## Live L4 pilot

The optional pilot dependencies install the Modal client and HTTPX locally. The GPU image supplies vLLM. The last command below starts a paid two-GPU run when billing is enabled and all four saved simulation gates pass.

```sh
python3 -m pip install -e '.[test,pilot]'
python3 -m pytest -q
modal run scripts/modal_vllm_fluxlease_pilot.py
```

The pilot records separate worker logs, device inventory, a seeded token trace, calibration pairs, per-request streaming measurements, raw metrics snapshots, and both JSON and Markdown summaries under a timestamped subdirectory of `results/modal_pilot/`. A failure during Modal provisioning can occur before the local entrypoint executes. Preserve the Modal CLI output for those failures.

Each session starts with a private synthetic token sequence. Each turn adds exactly 48 generated tokens and 208 fresh input tokens. A singleton allowed-token list forces identical continuations across policies. This constraint can affect decode performance. Start times and tool pauses are paired. Subsequent arrivals depend on actual completion times. A single policy order and seed support an exploratory comparison only.

The HTTP client detects the first nonempty streamed token ID and verifies the generated sequence and final usage counts. Only gateway metadata, TTFT and output lengths reach the policy. Prometheus counter deltas, returned cached-token counts, and startup log capacity are used offline. An isolated warm/cold calibration estimates TTFT separation. The return detector is evaluated separately under load, including the number of returns excluded from precision and recall. The FCFS wait estimate can be inaccurate when vLLM batches or reorders prefills.
