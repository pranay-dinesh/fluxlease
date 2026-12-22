# FluxLease paper

Use Python 3.11 with NumPy 2.4.3 and Matplotlib 3.10.8, Tectonic 0.17.0, and Poppler for validation. From the project root run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 paper/scripts/build_figures_and_tables.py
/opt/homebrew/bin/tectonic -X compile --keep-logs --keep-intermediates paper/main.tex
python3 paper/scripts/check_paper.py
```

The last step validates the TeX and BibTeX logs, PDF text, vector exhibits, inclusion counts and page count. It produces a self-contained TeX source archive with the generated bibliography. Extract that archive into an empty directory and run `tectonic -X compile main.tex` to typeset the paper without Python or the measurements. Only the full repository supports regenerating the exhibits. The archive excludes raw input logs and device identifiers.

## Data lineage

Paths below are relative to the project root unless specified. The generator reads local inputs without launching any measured workloads.

- Under `fluxlease/results/modal_l4x4/20261221_214809`, `summary.json` supplies live aggregates, per-seed runs, calibration, verified controls and capacity targets. The script checks seed-level TTFT means and sample SD, capacity errors and percentage changes. Usage measures completed prompt tokens. Prometheus lookup counters use a different denominator.
- Under `fluxlease/results/modal_calibrated/20261221_210157`, `summary.json` supplies measured two-worker outcomes. The archived `policies.py` and both `fluxlease_*_requests.json` event histories supply the fixed-route replay. The script checks the diagonal final estimates and update counts. Off-diagonal MAE and MAPE are computed, never transcribed from Markdown.
- Under `fluxlease/results/modal_pilot/20261221_200129`, `fluxlease_requests.json` identifies the unique predicted hit with zero cached tokens. The script checks its fields against `replay.log`. Only the pilot prose uses the log's before/after estimator state at update time. The dispatch snapshot is earlier.
- `fluxlease/results/tier1_campaign/tier1_results.json` supplies all simulation exhibits. The generator recomputes seed means, all plotted intervals, paired Ray contrasts and recovery intervals from the recorded bootstrap seed. It checks winners and flat/radix agreement. The grid compares the gateway policies evaluated in each cell, a subset of the full benchmark.
- `fluxlease-rs/results/bench_summary.json` supplies the Rust quantiles, timing protocol and memory. The allocation-test design is documented in `fluxlease-rs/tests/allocations.rs`. Timing the generator does not rerun the Rust benchmarks.

All empirical exhibit values are data-derived. Plot positions, typography, rounding, unit conversions and percentile names are presentation choices. The theory, model definitions, implementation thresholds and experimental setup also contain numerical constants. Their sources include the supplied theory, the Python implementation, the simulator and the archived live harnesses. They are distinct from measured results. The manuscript imports measured prose values through `generated/facts.tex`. Keep generated files under version control for offline typesetting.

The long-form raw simulation report, per-seed statistics, live control exclusion and policy order remain available in the sibling results directories. Live allocation order was only partially balanced. The replay and the Monte Carlo summaries cannot establish effects on unseen production traces.
