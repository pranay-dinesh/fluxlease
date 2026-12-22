# Week 1 falsification pilot

Five paired seeds (11–15), 320 sessions per trace, four replicas, flat LRU. Each cell averages the per-seed statistic. Development used seeds 0–2. Times are in ms.

| Gate | Verdict | Evidence |
|---|---|---|
| 1. Wave lease errors | **Partial** | 1.624% vs 2.033% (wall_clock_lease_300ms), reduction 20.16%, paired p=0.0625 |
| 2. Capacity within 15% | **Fail** | Shock MAE 26.59%. Live vLLM precision and recall remain untested. |
| 3. ≥80% oracle recovery | **Pass** | Mean TTFT / mean session makespan vs JSQ. skewed_agent 100.79% / 100.86%, nonstationary_wave 99.06% / 99.14%, heterogeneous_shock 99.31% / 99.57% |
| 4. ≤2% p99 regression | **Pass** | Worst delta +0.00% across both metrics and both baselines. |

## Negative controls

| Workload | TTFT vs JSQ | TTFT vs P2C | E2E vs JSQ | E2E vs P2C |
|---|---:|---:|---:|---:|
| neg_no_reuse | +0.00% | -4.50% | +0.00% | -2.67% |
| neg_short_prefix | +0.00% | -15.14% | +0.00% | -7.26% |
| neg_uniform | -7.60% | -28.92% | -3.31% | -12.82% |
| neg_infinite | -27.93% | -37.33% | -10.63% | -16.06% |

## Capacity tracking

Mean estimates in tokens, with mean absolute percentage error in parentheses. Windows use the session-start horizon T. Overall errors include startup and all turns after T.

| Window | Replica 0 | Replica 1 | Replica 2 | Replica 3 |
|---|---:|---:|---:|---:|
| True before → after | 20000 | 20000 | 56000 → 18000 | 56000 |
| 0.25–0.50 T | 29174 (47.06%) | 31184 (55.92%) | 38578 (31.11%) | 39421 (29.61%) |
| 0.50–0.75 T | 23656 (27.09%) | 27983 (49.00%) | 27878 (57.70%) | 45344 (19.03%) |
| 0.75–1.00 T | 20520 (20.13%) | 21410 (22.43%) | 18633 (16.16%) | 48416 (13.54%) |

## Longer exposure check

At 960 sessions and the same mean arrival rate, wave lease errors were 14.630% vs 5.436% (wall_clock_lease_300ms), reduction -169.15%, paired p=0.0625. Shock capacity MAE was 16.69%. These sensitivity checks are separate from the primary gates.

On the longer wave, FluxLease recovered 73.42% of the oracle TTFT gain and 73.50% of its makespan gain. Both fall below 80%. False expirations accounted for 12.17% of all returns.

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
| fluxlease | 26.87 | 101.44 | 197.55 | 17662.93 | 95289.29 | 58.79 | 0.08 | 1.38 |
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
| fluxlease | 26.76 | 99.61 | 195.78 | 17099.32 | 91730.03 | 59.11 | 0.05 | 1.57 |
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
| fluxlease | 28.03 | 103.51 | 199.73 | 17671.26 | 95360.07 | 56.74 | 0.99 | 3.80 |
| whitebox_oracle_0ms | 27.90 | 102.97 | 199.06 | 17670.68 | 95295.72 | 56.93 | — | — |
| whitebox_oracle_50ms | 28.04 | 103.88 | 200.06 | 17671.65 | 95271.23 | 57.12 | — | — |
| whitebox_oracle_200ms | 29.76 | 111.20 | 208.24 | 17684.29 | 95398.19 | 54.50 | — | — |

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
| fluxlease | 34.91 | 59.75 | 158.05 | 8429.07 | 25127.21 | 0.88 | 0.00 | 0.08 |
| whitebox_oracle_0ms | 34.70 | 58.49 | 156.79 | 8428.20 | 25122.31 | 1.37 | — | — |
| whitebox_oracle_50ms | 34.70 | 58.49 | 156.79 | 8428.20 | 25122.31 | 1.37 | — | — |
| whitebox_oracle_200ms | 34.72 | 58.62 | 157.17 | 8428.32 | 25121.64 | 1.35 | — | — |

### neg_uniform · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p2c | 35.08 | 70.39 | 169.95 | 8430.62 | 25133.22 | 16.29 | — | — |
| jsq_work | 33.45 | 54.14 | 153.24 | 8423.23 | 25132.00 | 17.14 | — | — |
| fluxlease | 23.42 | 50.03 | 148.16 | 8384.39 | 25099.89 | 46.36 | 0.02 | 0.73 |

### neg_infinite · 320 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p2c | 24.37 | 69.61 | 168.67 | 17642.75 | 94953.37 | 62.60 | — | — |
| jsq_work | 22.72 | 60.53 | 158.43 | 17628.62 | 94867.28 | 63.67 | — | — |
| fluxlease | 11.27 | 43.62 | 141.59 | 17547.21 | 94683.93 | 86.02 | 2.40 | 0.00 |

### nonstationary_wave · 960 sessions

| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jsq_work | 206.51 | 928.76 | 1028.84 | 17941.36 | 96537.37 | 13.73 | — | — |
| wall_clock_lease_300ms | 105.52 | 704.66 | 804.78 | 17213.43 | 94372.09 | 46.64 | 0.61 | 4.82 |
| wall_clock_lease_1500ms | 105.52 | 704.66 | 804.78 | 17213.43 | 94372.09 | 46.64 | 0.61 | 4.82 |
| wall_clock_lease_5000ms | 108.65 | 766.82 | 866.28 | 17233.21 | 94398.64 | 45.89 | 0.28 | 15.12 |
| fluxlease | 124.63 | 817.47 | 917.02 | 17349.72 | 94547.60 | 42.75 | 12.17 | 2.46 |
| whitebox_oracle_0ms | 94.99 | 699.10 | 799.43 | 17136.37 | 93793.34 | 45.26 | — | — |

## Interpretation and limits

- The best fixed TTL minimizes mean combined error over the same five wave seeds. The paired two-sided sign test is descriptive after TTL selection. Its smallest possible p-value is 0.0625. The plan did not quantify a large effect.
- The 300 and 1500 ms TTLs tie because pauses are either 80–250 ms or 2000–12000 ms. Both expire on exactly the cold-pause mode.
- Each policy induces its own future cache contents and arrivals. Error differences therefore include routing feedback. A frozen-trace classifier ablation would isolate prediction quality.
- Capacity error averages absolute relative error across workers at each dispatch. The simulator knows the capacity, the gateway does not. A 32,768-token prior sits close to the 32,000-token homogeneous setting. The shock trace tests identification away from that prior.
- Recovery divides the JSQ-to-FluxLease improvement by the JSQ-to-exact-oracle improvement. The greedy oracle can lose to another policy. The 50 and 200 ms variants replay timestamped cache changes.
- Negative controls compare ratios of five-seed mean p99s. Short-prefix traffic uses a 128-token shared history and 8 ms noise. Below 256 reusable tokens FluxLease falls back to JSQ by construction. The uniform control has four turns, the infinite control has one billion tokens per replica.
- These are synthetic FCFS prefill trials with concurrent decode and reserved output space. They do not establish behavior with chunked prefill, live GPU batching or public arrival traces.
