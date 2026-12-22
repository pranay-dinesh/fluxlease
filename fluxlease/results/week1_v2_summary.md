# Week 1 falsification · FluxLease v2

Four replicas with flat LRU. Original seeds 11–15 preserve the v1 comparison and informed development along with seeds 0–9 and 101–112. Fresh validation uses paired seeds 201–212 on both waves and shock. Cells average per-seed statistics unless specified. Times in ms. All gates here concern simulation only.

| Gate | Verdict | Evidence |
|---|---|---|
| 1. Wave lease errors | **Pass** | Minimum combined error reduction 71.0%. Largest validation p=0.0005. |
| 2. Capacity within 15% | **Pass** | Original shock MAE 12.84%. Worst overall or late post-shock error 13.90%. Slowest median recovery 11.5 updates. |
| 3. ≥80% recovery, ≥85% long waves | **Pass** | Minimum long wave 90.98%. TTFT / makespan vs JSQ. skewed_agent 99.93% / 99.85%, heterogeneous_shock 95.09% / 94.03% |
| 4. ≤2% p99 regression | **Pass** | Worst delta +0.00% across both metrics and both baselines. |

## Wave lease errors and recovery

| Set | Trace | Sessions | FE | FE + zombie | Best TTL error | Reduction | Max p | TTFT recovery | Makespan recovery |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | nonstationary_wave | 320 | 0.150% | 0.476% | 2.033% (wall_clock_lease_300ms) | 76.6% | 0.0625 | 98.50% | 98.49% |
| Original | nonstationary_wave | 960 | 0.105% | 1.574% | 5.436% (wall_clock_lease_300ms) | 71.0% | 0.0625 | 91.04% | 90.98% |
| Original | continuous_wave | 320 | 0.219% | 0.967% | 19.431% (wall_clock_lease_1500ms) | 95.0% | 0.0625 | 97.42% | 97.38% |
| Original | continuous_wave | 960 | 0.048% | 0.398% | 11.773% (wall_clock_lease_300ms) | 96.6% | 0.0625 | 106.57% | 106.45% |
| Validation | nonstationary_wave | 320 | 0.188% | 0.447% | 2.053% (wall_clock_lease_300ms) | 78.2% | 0.0005 | 99.10% | 99.10% |
| Validation | nonstationary_wave | 960 | 0.065% | 1.350% | 5.426% (wall_clock_lease_300ms) | 75.1% | 0.0005 | 107.22% | 107.27% |
| Validation | continuous_wave | 320 | 0.145% | 1.077% | 19.199% (wall_clock_lease_1500ms) | 94.4% | 0.0005 | 101.00% | 101.04% |
| Validation | continuous_wave | 960 | 0.099% | 0.781% | 12.822% (wall_clock_lease_300ms) | 93.9% | 0.0005 | 101.79% | 101.60% |

## Negative controls

| Workload | TTFT vs JSQ | TTFT vs P2C | E2E vs JSQ | E2E vs P2C |
|---|---:|---:|---:|---:|
| neg_no_reuse | +0.00% | -4.50% | +0.00% | -2.67% |
| neg_short_prefix | +0.00% | -15.14% | +0.00% | -7.26% |
| neg_uniform | -8.05% | -29.27% | -3.64% | -13.11% |
| neg_infinite | -22.97% | -33.01% | -8.72% | -14.26% |

## Capacity tracking

| Set | Sessions | Overall MAE | Shocked early | Shocked late | Median recovery ms | Local turns | Accepted updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 320 | 12.84% | 54.11% | 3.82% | 1522 | 23 | 10 |
| Original | 960 | 7.76% | 7.26% | 0.88% | 313 | 9 | 3 |
| Validation | 320 | 13.90% | 54.70% | 6.40% | 1651 | 23 | 11.5 |
| Validation | 960 | 6.42% | 10.37% | 1.52% | 481 | 9.5 | 4.5 |

Recovery counts local TTFT callbacks and accepted observations through first entry within 15% after the shrink, reported as medians. Early and late errors refer to replica 2 over 0.50–0.75 T and 0.75–1.00 T. The table below uses the original 320-session runs.

Mean estimates in tokens, with mean absolute percentage error in parentheses. Windows use the session-start horizon T. Overall errors include startup and all turns after T.

| Window | Replica 0 | Replica 1 | Replica 2 | Replica 3 |
|---|---:|---:|---:|---:|
| True before → after | 20000 | 20000 | 56000 → 18000 | 56000 |
| 0.25–0.50 T | 20114 (11.98%) | 20485 (12.00%) | 54340 (8.42%) | 59645 (10.15%) |
| 0.50–0.75 T | 21426 (15.17%) | 21642 (12.24%) | 27436 (54.11%) | 59815 (9.63%) |
| 0.75–1.00 T | 24415 (27.66%) | 20585 (2.92%) | 18556 (3.82%) | 59040 (7.94%) |

The 960-session trace triples each wave phase duration and the session-start horizon. This changes the overlap of long-running sessions. It is not a continuation of the shorter sample.

## Full sweep

FE and zombie are percentages of all eligible returns, measured at arrival against the complete reusable chain on the last replica. A queue-driven migration is independent of this survival prediction. Dashes indicate an undefined rate or a policy without leases.

### skewed_agent · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 46.43 | 117.54 | 214.08 | 17806.78 | 96110.76 | 22.47 | — | — |
| p2c | 48.16 | 121.13 | 218.19 | 17821.56 | 96089.65 | 22.56 | — | — |
| jsq_work | 44.69 | 114.30 | 210.52 | 17794.31 | 96028.30 | 24.52 | — | — |
| static_affinity | 29.44 | 128.33 | 225.85 | 17685.13 | 95384.39 | 60.79 | — | — |
| ray_prefix_affinity | 28.92 | 116.30 | 214.68 | 17680.81 | 95391.28 | 60.58 | — | — |
| wall_clock_lease_300ms | 28.58 | 106.74 | 202.84 | 17676.66 | 95478.61 | 57.65 | 1.84 | 0.13 |
| wall_clock_lease_1500ms | 28.58 | 106.74 | 202.84 | 17676.66 | 95478.61 | 57.65 | 1.84 | 0.13 |
| wall_clock_lease_5000ms | 28.50 | 108.86 | 205.51 | 17676.64 | 95499.82 | 58.78 | 0.91 | 9.61 |
| fluxlease | 27.02 | 102.02 | 198.20 | 17664.24 | 95314.84 | 58.48 | 0.19 | 0.20 |
| whitebox_oracle_0ms | 27.01 | 102.32 | 198.54 | 17664.04 | 95337.00 | 58.35 | — | — |
| whitebox_oracle_50ms | 26.66 | 100.56 | 196.62 | 17661.68 | 95315.29 | 59.01 | — | — |
| whitebox_oracle_200ms | 27.71 | 102.16 | 198.32 | 17669.35 | 95294.60 | 56.83 | — | — |

### nonstationary_wave · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 46.89 | 118.11 | 215.88 | 17244.73 | 92601.24 | 22.50 | — | — |
| p2c | 48.65 | 118.87 | 215.96 | 17258.67 | 92549.97 | 22.19 | — | — |
| jsq_work | 44.70 | 113.81 | 210.59 | 17228.75 | 92389.88 | 24.79 | — | — |
| static_affinity | 29.54 | 154.29 | 252.85 | 17122.39 | 91715.42 | 61.05 | — | — |
| ray_prefix_affinity | 28.33 | 109.68 | 207.23 | 17113.21 | 91803.24 | 61.06 | — | — |
| wall_clock_lease_300ms | 28.27 | 105.71 | 202.02 | 17111.06 | 92001.67 | 58.04 | 1.90 | 0.14 |
| wall_clock_lease_1500ms | 28.27 | 105.71 | 202.02 | 17111.06 | 92001.67 | 58.04 | 1.90 | 0.14 |
| wall_clock_lease_5000ms | 28.51 | 109.60 | 206.08 | 17113.61 | 92029.52 | 58.92 | 0.94 | 9.86 |
| fluxlease | 26.86 | 99.60 | 195.65 | 17100.16 | 91775.64 | 58.89 | 0.15 | 0.33 |
| whitebox_oracle_0ms | 26.59 | 99.73 | 196.04 | 17098.19 | 91731.79 | 59.16 | — | — |
| whitebox_oracle_50ms | 26.64 | 99.55 | 195.74 | 17098.53 | 91716.92 | 58.91 | — | — |
| whitebox_oracle_200ms | 27.58 | 100.08 | 196.15 | 17105.35 | 91805.84 | 57.38 | — | — |

### heterogeneous_shock · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 47.66 | 119.69 | 216.38 | 17816.15 | 96146.62 | 20.46 | — | — |
| p2c | 49.98 | 122.08 | 219.54 | 17835.63 | 96152.49 | 19.49 | — | — |
| jsq_work | 46.45 | 115.63 | 211.94 | 17807.56 | 96061.99 | 21.44 | — | — |
| static_affinity | 34.47 | 183.73 | 282.56 | 17721.67 | 95532.12 | 55.99 | — | — |
| ray_prefix_affinity | 34.25 | 166.82 | 265.35 | 17719.89 | 95498.32 | 55.90 | — | — |
| wall_clock_lease_300ms | 32.06 | 125.08 | 222.79 | 17701.90 | 95659.41 | 53.75 | 2.49 | 6.41 |
| wall_clock_lease_1500ms | 32.06 | 125.08 | 222.79 | 17701.90 | 95659.41 | 53.75 | 2.49 | 6.41 |
| wall_clock_lease_5000ms | 32.16 | 135.84 | 234.02 | 17703.37 | 95589.82 | 54.59 | 1.04 | 16.25 |
| fluxlease | 28.81 | 104.44 | 200.47 | 17678.84 | 95348.77 | 55.71 | 0.30 | 0.77 |
| whitebox_oracle_0ms | 27.90 | 102.97 | 199.06 | 17670.68 | 95295.72 | 56.93 | — | — |
| whitebox_oracle_50ms | 28.04 | 103.88 | 200.06 | 17671.65 | 95271.23 | 57.12 | — | — |
| whitebox_oracle_200ms | 29.76 | 111.20 | 208.24 | 17684.29 | 95398.19 | 54.50 | — | — |

### continuous_wave · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 52.15 | 148.20 | 247.40 | 17709.96 | 118319.02 | 18.41 | — | — |
| p2c | 53.71 | 139.82 | 239.26 | 17723.31 | 118362.39 | 18.81 | — | — |
| jsq_work | 49.54 | 131.35 | 229.82 | 17690.85 | 118126.75 | 20.72 | — | — |
| static_affinity | 36.77 | 159.20 | 258.42 | 17599.05 | 117755.84 | 55.33 | — | — |
| ray_prefix_affinity | 35.30 | 150.65 | 251.36 | 17587.73 | 117743.73 | 55.98 | — | — |
| wall_clock_lease_300ms | 41.70 | 114.20 | 210.83 | 17632.96 | 117987.88 | 34.47 | 27.73 | 0.12 |
| wall_clock_lease_1500ms | 36.11 | 135.28 | 233.98 | 17592.90 | 117916.44 | 50.12 | 4.06 | 15.37 |
| wall_clock_lease_5000ms | 37.25 | 154.47 | 254.26 | 17602.26 | 117930.13 | 52.60 | 0.69 | 34.72 |
| fluxlease | 31.21 | 103.63 | 200.54 | 17555.28 | 117725.46 | 53.04 | 0.22 | 0.75 |
| whitebox_oracle_0ms | 30.73 | 104.54 | 201.88 | 17551.64 | 117710.14 | 54.01 | — | — |
| whitebox_oracle_50ms | 31.23 | 104.62 | 201.66 | 17555.49 | 117721.09 | 53.73 | — | — |
| whitebox_oracle_200ms | 33.29 | 112.58 | 210.78 | 17570.74 | 117706.77 | 50.73 | — | — |

### neg_no_reuse · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 33.69 | 42.08 | 138.48 | 129.75 | 138.48 | 0.00 | — | — |
| p2c | 33.99 | 44.07 | 142.48 | 130.26 | 142.48 | 0.00 | — | — |
| jsq_work | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| static_affinity | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| ray_prefix_affinity | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| wall_clock_lease_300ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| wall_clock_lease_1500ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| wall_clock_lease_5000ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| fluxlease | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| whitebox_oracle_0ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| whitebox_oracle_50ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |
| whitebox_oracle_200ms | 33.69 | 42.08 | 138.67 | 129.77 | 138.67 | 0.00 | — | — |

### neg_short_prefix · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rr | 34.89 | 59.17 | 157.42 | 8428.72 | 25124.06 | 0.83 | — | — |
| p2c | 36.27 | 70.41 | 170.41 | 8435.49 | 25134.58 | 0.88 | — | — |
| jsq_work | 34.91 | 59.75 | 158.05 | 8429.07 | 25127.21 | 0.88 | — | — |
| static_affinity | 38.94 | 94.57 | 195.73 | 8447.21 | 25134.98 | 2.48 | — | — |
| ray_prefix_affinity | 37.21 | 77.56 | 177.04 | 8439.82 | 25126.56 | 2.36 | — | — |
| wall_clock_lease_300ms | 37.03 | 80.32 | 180.56 | 8438.57 | 25123.40 | 2.41 | 1.75 | 0.00 |
| wall_clock_lease_1500ms | 37.03 | 80.32 | 180.56 | 8438.57 | 25123.40 | 2.41 | 1.75 | 0.00 |
| wall_clock_lease_5000ms | 37.56 | 83.71 | 184.04 | 8441.03 | 25124.05 | 2.44 | 0.88 | 9.50 |
| fluxlease | 34.91 | 59.75 | 158.05 | 8429.07 | 25127.21 | 0.88 | 0.04 | 0.25 |
| whitebox_oracle_0ms | 34.70 | 58.49 | 156.79 | 8428.20 | 25122.31 | 1.37 | — | — |
| whitebox_oracle_50ms | 34.70 | 58.49 | 156.79 | 8428.20 | 25122.31 | 1.37 | — | — |
| whitebox_oracle_200ms | 34.72 | 58.62 | 157.17 | 8428.32 | 25121.64 | 1.35 | — | — |

### neg_uniform · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p2c | 35.08 | 70.39 | 169.95 | 8430.62 | 25133.22 | 16.29 | — | — |
| jsq_work | 33.45 | 54.14 | 153.24 | 8423.23 | 25132.00 | 17.14 | — | — |
| fluxlease | 23.56 | 49.78 | 147.66 | 8385.00 | 25102.33 | 46.04 | 0.40 | 0.31 |

### neg_infinite · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p2c | 24.37 | 69.61 | 168.67 | 17642.75 | 94953.37 | 62.60 | — | — |
| jsq_work | 22.72 | 60.53 | 158.43 | 17628.62 | 94867.28 | 63.67 | — | — |
| fluxlease | 11.86 | 46.63 | 144.61 | 17551.57 | 94678.59 | 84.89 | 4.81 | 0.00 |

### nonstationary_wave · 960 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jsq_work | 206.51 | 928.76 | 1028.84 | 17941.36 | 96537.37 | 13.73 | — | — |
| wall_clock_lease_300ms | 105.52 | 704.66 | 804.78 | 17213.43 | 94372.09 | 46.64 | 0.61 | 4.82 |
| wall_clock_lease_1500ms | 105.52 | 704.66 | 804.78 | 17213.43 | 94372.09 | 46.64 | 0.61 | 4.82 |
| wall_clock_lease_5000ms | 108.65 | 766.82 | 866.28 | 17233.21 | 94398.64 | 45.89 | 0.28 | 15.12 |
| fluxlease | 104.98 | 715.08 | 815.39 | 17209.00 | 94259.40 | 44.75 | 0.11 | 1.47 |
| whitebox_oracle_0ms | 94.99 | 699.10 | 799.43 | 17136.37 | 93793.34 | 45.26 | — | — |

### continuous_wave · 960 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jsq_work | 333.91 | 1320.68 | 1420.92 | 19535.72 | 116007.96 | 8.22 | — | — |
| wall_clock_lease_300ms | 294.09 | 1281.04 | 1379.68 | 19235.48 | 115669.38 | 18.31 | 9.44 | 2.33 |
| wall_clock_lease_1500ms | 306.35 | 1313.68 | 1413.55 | 19328.61 | 115807.00 | 24.06 | 1.17 | 34.21 |
| wall_clock_lease_5000ms | 311.87 | 1353.17 | 1452.84 | 19371.22 | 115813.43 | 24.59 | 0.19 | 55.74 |
| fluxlease | 294.62 | 1297.32 | 1397.00 | 19240.31 | 115559.37 | 24.26 | 0.05 | 0.35 |
| whitebox_oracle_0ms | 297.05 | 1306.32 | 1406.76 | 19258.21 | 115629.38 | 24.38 | — | — |

## Interpretation and limits

- The v2 simulation criterion for a large effect is at least 25% relative error reduction in each wave cell. The original plan gave no numeric cutoff. Validation requires every two-sided paired sign test against each TTL to pass at 5% in every wave cell. The original five pairs cannot reach 5%.
- The 300 and 1500 ms TTLs tie on bimodal pauses. Continuous pauses are log-normal with median 800 ms and log standard deviation 1.5. The TTL grid is unchanged.
- Capacity requires ≤15% overall and late shocked-worker error and median recovery within 15 accepted updates. First entry can precede stable recovery. Early-window error includes the wait for informative returns.
- Each policy induces its own future cache contents and arrivals. Error differences therefore include routing feedback. A frozen-trace classifier ablation would isolate prediction quality.
- Capacity error averages absolute relative error across workers at each dispatch. The simulator knows the capacity, the gateway does not. A 32,768-token prior sits close to the 32,000-token homogeneous setting. The shock trace tests identification away from that prior.
- Recovery divides the JSQ-to-FluxLease improvement by the JSQ-to-exact-oracle improvement. The greedy oracle can lose to another policy. The 50 and 200 ms variants replay timestamped cache changes.
- Negative controls compare ratios of five-seed mean p99s. Short-prefix traffic uses a 128-token shared history and 8 ms noise. Below 256 reusable tokens FluxLease falls back to JSQ by construction. The uniform control has four turns, the infinite control has one billion tokens per replica.
- These are synthetic FCFS prefill trials with concurrent decode and reserved output space. They do not establish behavior with chunked prefill, live GPU batching or public arrival traces.
