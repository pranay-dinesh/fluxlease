# FluxLease v3 in Rust

The single-owner router has no external crates. Run from this directory with a recent Rust toolchain supporting edition 2024.

```sh
CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=1 cargo test --release
CARGO_BUILD_JOBS=2 cargo run --release --bin bench
```

The benchmark writes [Markdown](results/bench_summary.md) and [JSON](results/bench_summary.json). The latter includes both feedback modes, hardware, compiler, timer calibration, route and callback distributions, throughput and memory accounting.

## Calling convention

```rust
use fluxlease::{Config, Mode, Request, Router};

let mut router = Router::new(Config { mode: Mode::ApiUsage, ..Config::default() });
let decision = router.route(Request {
    id: 3, key: (42, 7), prompt: 2304, reusable: 2048,
    max_output: 64, arrival_ms: 1000.0,
}).unwrap();
let worker = decision.worker;
router.on_first_token(3, 9.0).unwrap();
router.on_request_finish(3, 32, Some(2048)).unwrap();
```

Use a unique in-flight request ID and a (session, prefix) key. Supply TTFT as a duration in milliseconds. The final argument is cached tokens or None for absent usage. TTFT mode ignores it. Call each callback once in order per request. Different requests may complete out of order. A full pending table returns Error::Full before changing state.

## Implementation and limits

- An array-backed AVL tree stores last-touch order and subtree token sums per replica. Distances include the target. Detach and append reuse the slot. Full histories recycle the oldest slot. Tree operations take O(log N), with expected O(1) fixed hash index access. The deterministic separate-chaining hash assumes nonadversarial numeric keys. No timestamps index growing storage.
- Config defaults to Python's 512 shadow entries per worker. Size the separate completion directory with `sessions` distinct keys. When full it evicts the least recently completed key, whereas Python retains unbounded last-worker history. An expired shadow entry with a retained lease has infinite age. Storage grows with the configured directory, total shadow slots, workers and in-flight limit.
- The router runs JSQ until the first long prefix, then checks headroom and marginal value with NumPy-compatible PCG64 probing. A dispatch counter detects overlap in either direction. A running sum of queued uncached tokens and a count give the affine remaining prefill cost without a scan.
- EW-RLS uses three features, a 3×3 covariance and a one-sided outlier filter. One deliberate numerical safeguard handles rank-deficient streams. A nonfinite or impossible innovation or invalid covariance diagonal resets uncertainty to its initial matrix while preserving coefficients and observations. The reference produced NaNs after 25,000 identical (2304 tokens, 28.04 ms, zero active) samples on this machine. The `covariance_resets` counter exposes recovery.
- Each finite eligible observation runs the full contaminated logistic fit over an 80-sample ring, including all coarse peaks and shrinking grid refinements. The ordinary 15% step bound and two-miss shock rule follow v3. Floating-point summation order can differ from NumPy. Tests check a Python-generated trace with 1,026 events and an absolute tolerance of 1e-7 for continuous outputs. Regenerate with `OPENBLAS_NUM_THREADS=1 python3 -B tests/reference.py` if the sibling Python checkout and NumPy are available. Cargo tests use the saved fixture directly.
- A separate test binary counts global allocations over both modes, including evictions, feedback and window wrap. The benchmark uses the normal allocator.

## Measurement protocol

One thread runs eight unique (N, K) configurations in each mode. Both sweeps include (10,000, 4). Each run reserves N directory slots, ceil(N/K) shadow entries per worker and 64 pending slots. Cold JSQ waves populate all N keys. Each request has a 2,304-token prompt and a 64-token output reservation. Returns specify a 2,048-token reusable prefix and finish with 32 tokens.

**Routing.** Each simultaneous wave draws one key uniformly within each replica in worker order. This controls occupancy and avoids migration. Missing API usage or censored TTFT holds the survival model fixed. After 2,048 warmups, 32,768 individual Instant intervals provide nearest-rank quantiles. Another 32,768 decisions timed in batches of K give route-only throughput. Per-call timer overhead is reported separately and stays in the samples. Individual measurements on this machine are quantized in roughly 42 ns steps.

**Feedback.** A separate 14-key cycle on worker zero places the inclusive distance at 32,704 tokens. Alternating observations use 2,048 or zero cached tokens in API mode and 9 or 28.04 ms in TTFT mode. After 128 warmups, every one of 4,096 callback pairs per case runs one full-window fit. Assertions check the distance and update count. The JSON field `batch_hot_cycle_ns` includes the hot-key route and both callbacks over 16 batches of 16 cycles. The p99.9 callback estimate has only four samples above it. Treat tail values as single-run observations.

**Memory.** Router bytes are the exact object and owned buffer sizes, including unused slots and alignment within Rust types. Bytes per active session divide that total by N. Current process RSS is sampled after the routing sweep and includes code, measurement buffers and allocator retention from earlier cases. The two measurements answer different questions. No process-wide peak is attributed to the router.

This controlled benchmark isolates routing and synchronous learning costs. It does not predict an end-to-end request rate for a production traffic mix. Full-window MLE work dominates when feedback is frequent.
