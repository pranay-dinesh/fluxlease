# Four-L4 paired benchmark

21/21 runs saved. Startup KV capacities in tokens were [32928, 32928, 82544, 82544].
Mean ± sample SD across trace seeds. Latencies in ms. Session spans include pauses.
Usage hit rate counts completed prompt tokens. Prometheus counts cache lookups.

|Policy|n|TTFT|p99 TTFT|E2E|Session span|Usage %|Prometheus %|Final MAPE %|Dispatch MAPE %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|jsq_work|3|1693.30 ± 294.56|6816.02 ± 1058.14|8069.48 ± 977.79|55822.65 ± 3755.60|30.62 ± 2.88|18.03 ± 4.29|—|—|
|static_affinity|3|574.23 ± 71.20|2657.39 ± 166.64|4291.79 ± 367.42|35674.88 ± 2554.89|75.46 ± 3.37|71.39 ± 10.83|—|—|
|ray_prefix_affinity|3|1386.40 ± 222.08|4943.06 ± 854.23|6456.27 ± 478.07|47218.79 ± 1947.08|46.49 ± 1.48|37.92 ± 6.99|—|—|
|wall_clock_lease_1500ms|3|1090.99 ± 164.02|4496.21 ± 1392.25|5925.28 ± 525.27|44387.80 ± 2165.23|52.07 ± 0.80|43.95 ± 8.61|—|—|
|fluxlease_ttft|3|552.29 ± 41.11|2295.19 ± 603.55|4399.91 ± 58.71|36251.72 ± 2413.73|73.25 ± 1.17|68.45 ± 1.14|31.76 ± 12.16|37.94 ± 3.43|
|fluxlease_api|3|561.12 ± 42.71|2112.28 ± 503.22|4337.94 ± 52.47|35924.24 ± 2438.76|73.44 ± 1.40|72.66 ± 2.10|9.12 ± 3.36|26.20 ± 3.55|

## Final absolute percentage error by worker

|Policy|W0|W1|W2|W3|
|---|---:|---:|---:|---:|
|fluxlease_ttft|35.30 ± 29.58|40.51 ± 9.47|23.15 ± 5.84|28.09 ± 5.98|
|fluxlease_api|4.87 ± 5.69|6.38 ± 2.98|8.23 ± 2.34|17.00 ± 6.42|

## Single-turn control

|Policy|TTFT|p99 TTFT|E2E|Usage %|
|---|---:|---:|---:|---:|
|jsq_work|895.90|1696.56|6405.14|0.00|
|fluxlease_ttft|922.21|1568.88|6627.93|0.00|
|fluxlease_api|895.54|1370.32|6497.60|0.00|

## Scheduled order

- 1001 — wall_clock_lease_1500ms, fluxlease_ttft, ray_prefix_affinity, fluxlease_api, static_affinity, jsq_work
- 1002 — ray_prefix_affinity, fluxlease_api, static_affinity, jsq_work, wall_clock_lease_1500ms, fluxlease_ttft
- 1003 — jsq_work, static_affinity, fluxlease_ttft, wall_clock_lease_1500ms, fluxlease_api, ray_prefix_affinity

## Verification and interpretation

Offline replay checked 28,512 events in 9,504 requests, including routing, completion-only API updates, latency summaries and raw Prometheus counters. All four servers passed a hot-sentinel reset before each run. The client checked 48 forced token IDs and final usage for every measured completion.

The same four L4s served all 18 main runs of Qwen/Qwen2.5-7B-Instruct. Main runs used 96 sessions and 512 requests each. All policies saw the same session starts, tokens and pauses within a seed. Later turns depended on completion times. Each policy occupied an early, a middle and a late position once. Three seeds cannot rule out carryover or hardware effects. The single-turn control used 96 unique prompts at 300 ms spacing on seed 1001. One run cannot establish equivalence.

The headline hit rate divides total cached tokens by prompt tokens reported at completion. Prometheus counts lookups with a different denominator. The p99 column averages within-run p99s. Final MAPE averages the four workers’ final absolute percentage errors. Dispatch MAPE includes cold start. A small final error alone cannot establish accurate learning on every worker.

|Worker|KV tokens|Cold TTFT|Warm TTFT|Pooled SNR|
|---|---:|---:|---:|---:|
|0|32928|622.63|103.32|145.69|
|1|32928|658.24|102.63|119.74|
|2|82544|667.77|104.16|105.17|
|3|82544|666.68|103.38|67.39|

## Paired latency changes

Changes compare the three-seed averages. Negative values indicate lower latency.

|Policy|Reference|Mean TTFT %|p99 TTFT %|E2E %|Session span %|
|---|---|---:|---:|---:|---:|
|fluxlease_ttft|ray_prefix_affinity|-60.16|-53.57|-31.85|-23.23|
|fluxlease_ttft|static_affinity|-3.82|-13.63|+2.52|+1.62|
|fluxlease_ttft|jsq_work|-67.38|-66.33|-45.47|-35.06|
|fluxlease_api|ray_prefix_affinity|-59.53|-57.27|-32.81|-23.92|
|fluxlease_api|static_affinity|-2.28|-20.51|+1.08|+0.70|
|fluxlease_api|jsq_work|-66.86|-69.01|-46.24|-35.65|

## Feedback coverage

A miss means less than half the reusable prefix survived. The TTFT classifier may censor misses. The API policy takes labels directly from completed usage, so its agreement with those labels is circular.

|Seed|Policy|Same-worker returns|Labeled|Same-worker misses|Labeled misses|Final estimates W0 / W1 / W2 / W3|
|---|---|---:|---:|---:|---:|---|
|1001|fluxlease_ttft|399|220|23|0|53329 / 47276 / 60744 / 53940|
|1001|fluxlease_api|388|388|12|12|33179 / 31509 / 88054 / 69062|
|1002|fluxlease_api|399|399|12|12|33746 / 31267 / 73531 / 73519|
|1002|fluxlease_ttft|410|261|25|1|31784 / 42771 / 68999 / 63596|
|1003|fluxlease_ttft|390|256|21|0|46255 / 48755 / 60565 / 60538|
|1003|fluxlease_api|375|375|4|4|36672 / 36153 / 88395 / 62960|

## Individual runs

|Seed|Policy|Mean TTFT|p99 TTFT|E2E|Session span|Usage %|Prometheus %|Preemptions|Migrations|Elapsed s|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1001|wall_clock_lease_1500ms|981.23|4121.17|5703.98|46106.01|52.02|44.83|0|152|212.6|
|1001|fluxlease_ttft|529.66|1887.23|4332.69|38791.38|72.93|68.39|0|17|197.3|
|1001|ray_prefix_affinity|1321.81|5794.66|6228.94|48904.20|47.01|38.99|0|170|212.1|
|1001|fluxlease_api|523.48|1807.97|4286.54|38547.64|73.17|70.83|0|28|197.8|
|1001|static_affinity|583.59|2815.39|4264.43|38426.82|75.00|76.14|0|0|197.8|
|1001|jsq_work|1439.84|5965.95|7612.71|56284.48|32.17|21.71|1|264|218.1|
|1002|ray_prefix_affinity|1633.61|4948.30|7005.58|47664.77|44.83|30.45|0|169|169.8|
|1002|fluxlease_api|552.34|1835.73|4391.41|33726.04|74.95|74.95|0|17|145.5|
|1002|static_affinity|640.29|2673.50|4672.13|35219.56|72.34|58.99|0|0|159.7|
|1002|jsq_work|2016.46|8001.12|9192.06|59325.97|27.30|13.32|2|279|181.8|
|1002|wall_clock_lease_1500ms|1279.53|6037.56|6524.98|45101.59|51.29|34.93|0|127|163.0|
|1002|fluxlease_ttft|527.47|2009.84|4441.13|33987.56|74.54|67.34|0|6|145.1|
|1003|jsq_work|1623.58|6481.00|7403.65|51857.49|32.41|19.07|1|272|215.0|
|1003|static_affinity|498.80|2483.28|3938.82|33378.26|79.03|79.03|0|0|194.9|
|1003|fluxlease_ttft|599.74|2988.51|4425.91|35976.22|72.27|69.63|0|26|201.3|
|1003|wall_clock_lease_1500ms|1012.21|3329.90|5546.87|41955.79|52.88|52.09|0|144|204.9|
|1003|fluxlease_api|607.54|2693.12|4335.89|35499.03|72.19|72.19|0|41|194.3|
|1003|ray_prefix_affinity|1203.77|4086.22|6134.30|45087.41|47.64|44.31|1|170|212.9|

## Control rerun

At 200 ms spacing one preemption coincided with usage reporting 1296 cached tokens despite zero Prometheus hits. All three controls were repeated on a new allocation.
The initial attempt remains in `excluded_control_attempt/`. The replacement measurements share a fresh set of four warm L4s with startup capacities [32928, 32928, 82544, 82544]. They support within-control comparisons only. Their inventory, probes, server logs and harness have the `retry_` prefix.
