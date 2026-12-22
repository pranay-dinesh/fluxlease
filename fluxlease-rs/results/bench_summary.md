# FluxLease v3 · single-threaded benchmark

All times in ns. Nearest-rank quantiles, no timer subtraction. Empty timer median 41 ns. Elapsed 9.120 s.

## Routing and memory (API)

| Sessions | K | p50 | p95 | p99 | p99.9 | Batch ns/op | M routes/s | B/session | Router bytes | Process RSS bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4 | 167 | 209 | 250 | 292 | 158.12 | 6.324 | 300.000 | 30000 | 2113536 |
| 1000 | 4 | 167 | 250 | 250 | 292 | 191.35 | 5.226 | 130.768 | 130768 | 2326528 |
| 10000 | 4 | 291 | 334 | 375 | 417 | 277.43 | 3.604 | 118.965 | 1189648 | 3473408 |
| 100000 | 4 | 416 | 583 | 667 | 833 | 377.94 | 2.646 | 114.672 | 11467152 | 13877248 |
| 1000000 | 4 | 1292 | 1709 | 1958 | 2291 | 1290.16 | 0.775 | 112.407 | 112407184 | 123666432 |
| 10000 | 2 | 250 | 333 | 334 | 416 | 273.76 | 3.653 | 118.504 | 1185040 | 14204928 |
| 10000 | 16 | 250 | 333 | 334 | 375 | 266.00 | 3.759 | 121.730 | 1217296 | 14303232 |
| 10000 | 64 | 333 | 375 | 417 | 458 | 335.34 | 2.982 | 133.096 | 1330960 | 15073280 |

## Callback pairs with a full MLE refit

| Sessions | K | Mode | p50 | p95 | p99 | p99.9 |
|---:|---:|:---|---:|---:|---:|---:|
| 100 | 4 | api_usage | 99625 | 103208 | 106750 | 114208 |
| 100 | 4 | ttft | 119125 | 125042 | 130834 | 134583 |
| 1000 | 4 | api_usage | 99541 | 100042 | 103041 | 108709 |
| 1000 | 4 | ttft | 118792 | 119458 | 122875 | 126458 |
| 10000 | 4 | api_usage | 99416 | 99958 | 101542 | 112334 |
| 10000 | 4 | ttft | 118834 | 119542 | 122334 | 126958 |
| 100000 | 4 | api_usage | 99542 | 100125 | 101208 | 105583 |
| 100000 | 4 | ttft | 119000 | 119625 | 120792 | 125167 |
| 1000000 | 4 | api_usage | 99791 | 103208 | 104291 | 110792 |
| 1000000 | 4 | ttft | 118958 | 119625 | 120625 | 124833 |
| 10000 | 2 | api_usage | 99500 | 100084 | 100333 | 101959 |
| 10000 | 2 | ttft | 118792 | 119500 | 121083 | 126333 |
| 10000 | 16 | api_usage | 99875 | 100459 | 101417 | 105542 |
| 10000 | 16 | ttft | 119459 | 120000 | 121584 | 130584 |
| 10000 | 64 | api_usage | 99833 | 100458 | 101375 | 106375 |
| 10000 | 64 | ttft | 119500 | 120000 | 121292 | 127084 |

Each row uses 32768 random returns balanced by replica and 32768 separately batched decisions (batch size K). Callback pairs use 4096 hot returns, each with a full 80-sample MLE refit. Route throughput excludes callbacks. Both modes use the same routing code. The JSON includes routing measurements for both. K=4, N=10000 is shared by both sweeps.

Router bytes include fixed capacity and pending storage. RSS includes the entire process. See [method](../README.md) and [hardware and timer data](bench_summary.json).
