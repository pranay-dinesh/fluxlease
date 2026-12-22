# Two feedback modes on two Modal L4s

One fixed-order run per policy, 54 sessions and 288 requests each. The same prompts, starts and pauses produce completion-dependent arrivals. Latency cells show mean / p50 / p95 / p99 in ms. Session spans include pauses. Usage counts completed prompt tokens. Prometheus counts lookup tokens.

| Policy | TTFT | E2E | Session span | Usage | Prometheus | W0 / W1 | Preemptions | Migrations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jsq_work | 1997.5 / 1018.1 / 8563.0 / 11484.6 | 7802.3 / 6259.5 / 18074.1 / 21548.1 | 51360.5 / 44614.4 / 106551.2 / 121987.1 | 51.70% | 27.85% | 125 / 163 | 0 | 84 |
| static_affinity | 1495.8 / 325.3 / 7090.9 / 9511.3 | 6539.1 / 4149.0 / 16184.4 / 19119.0 | 44623.8 / 30692.1 / 116010.8 / 130291.9 | 61.58% | 35.32% | 148 / 140 | 1 | 0 |
| ray_prefix_affinity | 1165.3 / 793.3 / 4660.2 / 8549.9 | 6026.6 / 4918.9 / 14261.8 / 17581.6 | 41889.9 / 34746.9 / 91294.5 / 105894.6 | 64.39% | 47.94% | 129 / 159 | 0 | 34 |
| wall_clock_lease_1500ms | 1388.7 / 829.9 / 6829.6 / 9675.5 | 6830.9 / 5555.5 / 16042.5 / 19333.4 | 46179.5 / 41706.6 / 104865.0 / 109606.6 | 59.63% | 37.36% | 131 / 157 | 0 | 47 |
| fluxlease_ttft | 951.1 / 298.6 / 3576.3 / 5810.2 | 6146.1 / 4489.8 / 13166.3 / 14810.1 | 42527.4 / 35761.7 / 95671.2 / 102904.7 | 66.29% | 49.45% | 109 / 179 | 0 | 25 |
| fluxlease_api | 739.5 / 303.5 / 2115.7 / 3095.1 | 6395.0 / 4775.0 / 16564.0 / 19354.2 | 43857.2 / 37924.4 / 97875.8 / 101313.1 | 67.12% | 57.85% | 122 / 166 | 0 | 25 |

## Calibration

- W0 had 32,928 KV tokens. Eight pairs after warmup averaged 636.3 ms cold and 101.4 ms warm, with pooled SNR 107.97.
- W1 had 82,544 KV tokens. Eight pairs after warmup averaged 674.4 ms cold and 102.2 ms warm, with pooled SNR 73.55.

## Same-worker returns

A hit requires half the reusable prefix. Misses do not identify eviction causes. The pinned vLLM build omits usage details on zero hits. Both workers were probed. The Ray-style baseline switches at a gap of two active requests.

- jsq_work missed 88/234 returns and 22/150 same-worker returns (14.67%).
- static_affinity missed 54/234 returns and 54/234 same-worker returns (23.08%).
- ray_prefix_affinity missed 48/234 returns and 20/200 same-worker returns (10.00%).
- wall_clock_lease_1500ms missed 63/234 returns and 20/187 same-worker returns (10.70%).
- fluxlease_ttft missed 44/234 returns and 19/209 same-worker returns (9.09%).
  Final estimates were 31799 / 68546 tokens, with 10.19% final mean absolute percentage error and 24.22% across dispatches. Coverage was 150/209 (71.77%), with [41, 109] updates by worker, 59 censored and 0 skipped.
  Labeled TP / FP / FN / TN were 149 / 0 / 0 / 1. Conditional precision and recall were 1.0 and 1.0.
- fluxlease_api missed 42/234 returns and 18/209 same-worker returns (8.61%).
  Final estimates were 32179 / 78402 tokens, with 3.65% final mean absolute percentage error and 31.64% across dispatches. Coverage was 209/209 (100.00%), with [87, 122] updates by worker, 0 censored and 0 skipped.
  API labels come from the scoring field itself. Classification accuracy is circular.

## Offline audit and interpretation

[Modal run](https://modal.com/apps/lootcopper/main/ap-YJ1YgN2PeCMra2IRCoHJt2) completed on two distinct L4s. The actual capacity ratio was 2.51 to 1 at utilization settings 0.76 and 0.88. Six phase start counts were 3, 11, 3, 19, 2 and 16. The 84-second start horizon yielded policy runtimes of 165–188 seconds. No direct measure establishes the proposed 0.70–0.85 load. Both FluxLease same-worker miss rates fell below the 20–45% target. Even counting migrations, their miss rates were 18.80% and 17.95%. Usage and Prometheus use different populations. The API run had 980,864 completed prompt tokens and 1,183,696 lookup tokens.

The audit reconstructed all 1,728 routes and compared startup logs, probes, token counts, percentiles, counters and policy state. For each FluxLease history it then held routes and event times fixed and applied both feedback modes. These paired estimates isolate the effect of feedback on a recorded history. They cannot predict latency under a different route.

| Fixed event history | Feedback | Updates W0 / W1 | Final estimate W0 / W1 | Final mean absolute percentage error |
|---|---|---:|---:|---:|
| TTFT | TTFT | 41 / 109 | 31,799 / 68,546 | 10.19% |
| TTFT | API | 74 / 135 | 32,391 / 71,914 | 7.26% |
| API | TTFT | 50 / 93 | 42,262 / 79,047 | 16.29% |
| API | API | 87 / 122 | 32,179 / 78,402 | 3.65% |

- API had the lowest mean and p99 TTFT and the highest usage hit rate. Ray-style affinity had the lowest mean E2E and session time. TTFT had the lowest p99 E2E. API had higher average capacity error across dispatches than TTFT despite a more accurate endpoint. The initial 32,768-token prior was already within 0.5% of W0. Two W0 shock triggers occurred under API feedback while physical capacity was fixed.
- TTFT censored 57 overlaps and two high-pressure observations, including 18 of 19 same-worker misses. It saw no W1 misses. The largest W1 stack distances were 67,840 under TTFT and 73,808 under API, both below the measured 82,544 tokens. API still recorded four W1 misses. Queueing can distort the relationship between gateway stack distance and eventual reuse even when reuse is observed directly.
- Session starts, prompts and pauses were paired. Completion times and subsequent dispatches differed. This single seed and fixed order support a comparison on this workload. They do not establish universal superiority, a theoretical TTFT ceiling, or the exact causes of misses.
- [vLLM 0.21.0](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/entrypoints/openai/completion/serving.py#L399-L409) emits the detail only for nonzero cached tokens when enabled. Other providers can differ. [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) exposes cache reads as `cache_read_input_tokens`. The [Ray-style baseline](https://docs.ray.io/en/latest/serve/llm/user-guides/prefix-aware-routing.html) uses session identity and two-worker queue depth as a proxy for prefix affinity.

From the fluxlease directory, rerun the audit with the following command. See verification.log for results.

```sh
CALIBRATED_RUN=results/modal_calibrated/20261221_210157 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -qs scripts/verify_calibrated.py
```
