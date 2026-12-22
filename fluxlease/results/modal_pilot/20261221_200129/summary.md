# FluxLease on two Modal L4s

One seeded trace of 48 sessions and 256 requests per policy. Each latency cell gives mean / p50 / p95 / p99 in ms. Prefix hit rate uses summed Prometheus counter changes across both workers.

| Policy | TTFT | E2E | Session makespan | Prefix hit | Requests W0 / W1 |
|---|---:|---:|---:|---:|---:|
| jsq_work | 881.8 / 824.0 / 2256.4 / 2842.3 | 6152.5 / 6175.9 / 9309.5 / 10735.6 | 42151.9 / 33030.3 / 90180.0 / 104279.5 | 48.14% | 137 / 119 |
| static_affinity | 457.7 / 231.9 / 1372.9 / 2062.9 | 4149.2 / 3820.8 / 6203.6 / 6653.8 | 31467.1 / 23577.3 / 69974.8 / 89036.1 | 78.96% | 148 / 108 |
| wall_clock_lease_1500ms | 654.5 / 539.1 / 1491.5 / 1933.9 | 5166.9 / 5002.6 / 7749.6 / 8595.9 | 36895.3 / 28846.1 / 81008.6 / 94485.5 | 65.06% | 125 / 131 |
| fluxlease | 526.0 / 264.2 / 1331.5 / 1794.7 | 4581.8 / 4156.5 / 7345.4 / 8031.0 | 33774.9 / 26380.0 / 76177.9 / 88999.0 | 74.35% | 126 / 130 |

| GPU | Cold TTFT | Warm TTFT | Pooled SNR | True tokens | Final estimate | Final error | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 639.6 | 97.7 | 158.64 | 39760 | 42153 | 6.02% | 79 |
| 1 | 655.0 | 99.2 | 92.66 | 39760 | 64116 | 61.26% | 95 |

Capacity MAE across all dispatches and workers was 28.98%. The detector labeled 174 of 193 same-worker returns. On labeled returns, precision was 98.8% and recall was 99.4% for at least half the reusable prefix cached.

FluxLease censored 1 confounded observations and skipped 18 at the prefix length or SNR check. The detector scored 170 true positives, 172 predicted hits and 171 actual hits on labeled returns.

SNR uses eight isolated cold/warm pairs per worker after warmup. Their mean difference is divided by the pooled sample standard deviation. The pilot uses synthetic token IDs and singleton constrained generation to keep 48-token continuations identical. The fixed policy order and single seed limit causal inference. Session times include tool pauses.

## Offline checks and interpretation

All 1,024 replay requests completed. The trace had 826,176 prompt tokens and 12,288 generated tokens per policy. Both workers passed cache reset verification before each policy. All first turns reported zero cached tokens. The archived replay reproduced each FluxLease route, posterior and capacity trajectory with relative tolerance 1e-10 for floating point values.

FluxLease reduced mean TTFT by 40.35% versus JSQ and 19.64% versus the wall-clock lease. Against static affinity, FluxLease reduced p99 TTFT by 13.00% but increased mean TTFT by 14.92%, mean E2E by 10.43% and mean session makespan by 7.33%. A single ordered run cannot establish a reliable advantage.

| Policy | Prometheus hits / queries | Usage cached / prompt | Usage hit rate |
|---|---:|---:|---:|
| jsq_work | 436,832 / 907,328 | 436,832 / 826,176 | 52.87% |
| static_affinity | 652,384 / 826,176 | 652,384 / 826,176 | 78.96% |
| wall_clock_lease_1500ms | 537,504 / 826,176 | 537,504 / 826,176 | 65.06% |
| fluxlease | 635,632 / 854,976 | 611,104 / 826,176 | 73.97% |

Prometheus measures cache lookups. Per-request usage measures cached tokens on completed requests. vLLM records lookups before successful scheduling is guaranteed, so repeated lookups could explain the differences. The snapshots show zero preemptions. The pilot did not trace individual scheduler attempts.

### Detector and capacity

The 174 labeled returns included 171 hits and three misses. The detector identified one of those three misses. Its 170 true positives, two false positives, one false negative and one true negative yield 98.84% precision and 99.42% recall. An always-hit rule on the same subset would score 98.28% precision and 100% recall. The remaining 19 same-worker returns were all hits. This trace provides little evidence about miss detection.

Worker 1 labeled all 95 scored returns as hits. On request 134, the gateway subtracted 1,767.74 ms of estimated wait from 1,768.68 ms TTFT. This left 0.93 ms of inferred service for a request with zero cached tokens. The false positive at stack distance 49,696 raised the estimated lower bound to 48,124 tokens, above the true 39,760. The estimate jumped from 53,645 to 65,302. No later observation repaired the bound. Worker 0 also saw a transient drop from 58,342 to 8,267 on a false negative at request 99. See replay.log for the event-level checks.

Final fitted slopes were 0.2960 and 0.2912 ms per prompt token from 13 and 11 accepted cold samples. These are regression coefficients under load. The 16-to-1 amortized decode conversion remains a heuristic. A useful follow-up would deliberately probe both sides of eviction and test how subtracting overlapping first-token waits affects the inferred service time.

### Reproduction

From this directory, run `python3 preflight/verify.py .` and `python3 preflight/replay.py` with NumPy installed. The archived preflight files include the exact policy and pilot source, test output and Week 1 results.
