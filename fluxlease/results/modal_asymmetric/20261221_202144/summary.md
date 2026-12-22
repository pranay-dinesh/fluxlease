# FluxLease v3 on two Modal L4s

One fixed-order run per policy. The main trace contains 336 requests across 64 sessions. Latencies show mean / p50 / p95 / p99 in ms. Session times include pauses. Prometheus counts lookups and usage counts completed prompt tokens.

| Workload | Policy | TTFT | E2E | Session makespan | Prometheus | Usage | W0 / W1 |
|---|---|---:|---:|---:|---:|---:|---:|
| main | jsq_work | 8378.6 / 1113.3 / 56575.1 / 73934.8 | 14134.3 / 7436.9 / 59428.2 / 76625.3 | 86462.0 / 75027.4 / 169486.6 / 204700.0 | 7.05% | 55.04% | 70 / 266 |
| main | static_affinity | 18114.8 / 1907.8 / 73451.3 / 78650.9 | 23317.7 / 10685.6 / 76155.5 / 81344.1 | 134673.8 / 88353.1 / 274448.0 / 381663.6 | 5.09% | 46.59% | 136 / 200 |
| main | ray_prefix_affinity | 20057.8 / 2417.4 / 73746.7 / 76095.9 | 25000.9 / 12145.9 / 76752.9 / 78798.1 | 143510.4 / 84908.3 / 434564.6 / 450720.0 | 2.14% | 39.94% | 152 / 184 |
| main | wall_clock_lease_1500ms | 12779.4 / 1725.1 / 62707.5 / 66417.3 | 20109.3 / 11473.5 / 65625.0 / 69236.5 | 117829.7 / 96650.3 / 226938.4 / 233562.4 | 4.87% | 44.18% | 98 / 238 |
| main | fluxlease | 11659.0 / 5846.4 / 40341.1 / 44229.8 | 22524.2 / 20651.8 / 44963.5 / 48380.8 | 130508.1 / 122680.6 / 205917.3 / 240453.3 | 8.08% | 34.62% | 90 / 246 |
| control | jsq_work | 7053.0 / 1342.3 / 23886.8 / 25000.8 | 12930.1 / 10653.8 / 27108.5 / 27936.4 | 12930.1 / 10653.8 / 27108.5 / 27936.5 | 0.00% | 0.00% | 28 / 36 |
| control | fluxlease | 6676.4 / 1396.2 / 22754.2 / 24709.9 | 12498.5 / 10165.9 / 26154.2 / 27686.4 | 12498.5 / 10166.0 / 26154.2 / 27686.4 | 0.00% | 0.00% | 27 / 37 |

| Worker | Cold ms | Warm ms | SNR | KV tokens | Estimate | Error | Updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 670.3 | 102.4 | 151.18 | 6160 | 23702 | 284.77% | 4 |
| 1 | 644.0 | 101.8 | 224.27 | 80592 | 32829 | 59.27% | 5 |

Final mean absolute percentage error was 172.02%. Across all dispatches and workers it was 244.86%.

FluxLease had 172/272 misses on all returns and 158/258 on same-worker returns (W0 and W1 misses [60, 98]). A hit requires at least half the reusable prefix in the completed request’s usage.

On 9/258 same-worker returns with labels, TP / FP / FN / TN were 8 / 0 / 0 / 1. Precision was 100.00%, recall 100.00%, balanced accuracy 100.00%. 249 were censored, including 196 overlapping prefills and 157 misses. 0 failed the SNR or length gate.

On 64 single turns, mean TTFT changed by -5.34% and mean E2E by -3.34% versus JSQ. The 2% mean regression check passed. FluxLease uses JSQ for stateless traffic. A single run cannot establish equivalence.

## Interpretation and offline audit

The workload overshot the 15–45% target. FluxLease missed on 63.24% of returns. Same-worker misses occurred on both replicas. Eight preemptions were recorded under FluxLease, compared with two for JSQ, six for static, five for Ray and three for the wall-clock lease. Neither a completed request's cache usage nor a counter delta identifies the exact scheduling cause. There were 12,324,672 Prometheus lookup tokens versus 1,191,552 completed prompt tokens under FluxLease.

Against JSQ, FluxLease lowered p95 and p99 TTFT by 28.69% and 40.18%. Mean TTFT increased 39.15%, mean E2E increased 59.36%, and mean session makespan increased 50.94%. The fixed 250 ms Ray threshold used the inherited synthetic work estimates. It produced no migrations. A single fixed-order run with different completion-dependent arrivals cannot establish a general policy advantage.

The detector labeled 3.49% of same-worker returns and just 1 of 158 actual same-worker misses. In priority order, censoring accounted for 196 overlaps, 2 unusually long TTFTs, 21 high reservations and 30 additional exclusions outside the trained decode concurrency range. The workers supplied only 2 and 1 isolated cold samples. At the recorded model states, all 30 additional exclusions would have been correct positive classifications by the Gaussian rule. This retrospective diagnostic holds routing and estimates fixed. Removing the guard online could change both. The 100% conditional scores do not establish useful detection under pressure.

The decode extrapolation guard was added because archived request 99 had 12 concurrent decodes, above the training maximum of 8, but no same-worker prefill overlap. Request 134 did overlap. Both leave v3 capacity unchanged in fixed-route replay. Regression innovations are normalized by prediction uncertainty. Ordinary capacity updates are limited to 15% because bounded per-sample loss does not bound the displacement of the fitted optimum. Confirmed shocks bypass this limit. The fit retains the half-prefix distance adjustment.

Both servers used a 6,144-token context and 4,096-token batch budget. The main trace used six 9 s phases and the control used 625 ms arrival spacing. A successful sentinel reset preceded each policy. All 1,808 completions had 48 output tokens. The offline audit checked prompt lengths, calibration cache usage, startup capacities, recorded counters, percentiles, and both FluxLease gateway event sequences including overlap, routing, censoring, posteriors and capacity trajectories. See verification.log. From the fluxlease directory, run the following to repeat the audit.

```sh
ASYMMETRIC_RUN=results/modal_asymmetric/20261221_202144 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 pytest -qs scripts/verify_asymmetric.py
```
