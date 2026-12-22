# FluxLease: Black-Box Virtual-Clock Locality Leases for Multi-Turn Agent LLM Serving

Companion code, benchmarks, archived experimental results, and LaTeX source for **FluxLease: Black-Box Virtual-Clock Locality Leases for Multi-Turn Agent LLM Serving** ([paper/main.pdf](paper/main.pdf)).

## Overview

Multi-turn LLM agents pause between turns while external tools run, leaving their prompt KV blocks exposed to LRU eviction on the GPU replica that served their previous turn. FluxLease is a strictly black-box gateway router that requires no engine modifications or KV-eviction event streams:

1. **Shadow-LRU virtual clock:** Tracks distinct intervening token footprints per replica in $O(\log N)$ time instead of wall-clock TTL timeouts, making cache-age estimates invariant to non-stationary arrival waves.
2. **Two-tier black-box capacity learning:** Learns each replica's unknown effective KV capacity online via a redescending $\epsilon$-contaminated survival MLE using either zero-metadata raw TTFT (`FluxLease-TTFT`, with prefill-overlap censoring) or standard OpenAI-compatible `cached_tokens` responses (`FluxLease-API`).
3. **Marginal-value queue gating:** Keeps a returning session on its warm replica only when expected prefill savings outweigh predicted excess queue wait.

## Repository Layout

- `fluxlease/` — Python discrete-event simulator, all 13 routing baselines (including 0/50/200 ms white-box oracles), live Modal multi-GPU vLLM harnesses (`L4:2` and `L4:4`), unit tests, and archived JSON summaries.
- `fluxlease-rs/` — Dependency-free, zero-allocation hot-path Rust router (`Shadow-LRU` via an array-backed order-statistic AVL tree, 3-feature EW-RLS with covariance-windup protection, and $\epsilon$-contaminated MLE) plus single-threaded nanosecond microbenchmarks.
- `paper/` — USENIX-style two-column LaTeX source, `scripts/build_figures_and_tables.py` (programmatically regenerates every figure, table, and inline macro directly from archived JSON), compiled [paper/main.pdf](paper/main.pdf), and standalone arXiv bundle [paper/fluxlease-arxiv.tar.gz](paper/fluxlease-arxiv.tar.gz).

## Headline Results

- **Live asymmetric 4-GPU vLLM (`Qwen/Qwen2.5-7B-Instruct` on 4 NVIDIA L4s, `[32,928, 32,928, 82,544, 82,544]` KV tokens, 3 paired seeds):** `FluxLease-API` cut mean TTFT by **59.5%** and p99 TTFT by **57.3%** against a Ray-style affinity baseline while identifying per-GPU capacities within **9.12% MAPE**; against static affinity, it cut p99 TTFT by **20.5%** at a **1.08%** increase in mean E2E.
- **Observability tradeoff:** On live vLLM V1, chunked-prefill co-batching broke naive FCFS queue-wait subtraction (creating phantom hits), and conservative overlap censoring hid `68/69` live misses in timing-only mode (`31.76%` MAPE vs. `9.12%` with standard `cached_tokens`).
- **Simulation (2,499 runs, 12 paired seeds):** Both modes recovered **96.8%–102.2%** of a greedy white-box exact-KV oracle's mean TTFT gain on 320-session workloads and won **24/25** cells on the non-stationary phase grid, while degrading under heavy 960-session mid-run capacity shocks (`35.5%–39.7%` recovery).
- **Rust data plane (Apple M3, single-threaded, 0 hot-path heap allocations):** `route()` p99 latency stays below 1 µs through 100,000 active sessions (`375 ns` at 10k sessions / $K=4$, `417 ns` at $K=64$, `1.958 µs` p99 at 1,000,000 sessions using `112.4 B/session`).

## Reproducing Paper Exhibits and Tests

```bash
# 1. Run Python simulator & policy unit tests
cd fluxlease
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -q

# 2. Run Rust differential tests & zero-allocation router benchmark
cd ../fluxlease-rs
cargo test --release
cargo run --release --bin bench

# 3. Regenerate all figures, LaTeX tables, and compiled paper PDF from archived JSON
cd ../paper
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/build_figures_and_tables.py
tectonic main.tex
```

To rerun the remote Modal experiments (requires a configured Modal account):

```bash
cd fluxlease
modal run scripts/modal_cpu_tier1_campaign.py
modal run scripts/modal_vllm_fluxlease_l4x4.py
```

## License

MIT License — see [LICENSE](LICENSE).
