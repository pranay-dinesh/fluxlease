"""Run from any directory with Python 3.11+ and NumPy."""

# ruff: noqa: E402
import json
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
from math import comb
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fluxlease.policies import (
    FluxLeasePolicy,
    JSQWorkPolicy,
    PowerOfTwoPolicy,
    RayPrefixAffinityPolicy,
    RoundRobinPolicy,
    StaticAffinityPolicy,
    WallClockLeasePolicy,
    WhiteBoxOraclePolicy,
)
from fluxlease.sim import ClusterSimulator
from fluxlease.workloads import NAMES, CONTROLS, generate

SEEDS = range(11, 16)
VALIDATION = range(201, 213)
TTLS = (300, 1500, 5000)
DELAYS = (0, 50, 200)
WAVE, SHOCK, CONTINUOUS = NAMES[1:4]
WAVES = (WAVE, CONTINUOUS)
FLUX = FluxLeasePolicy.name
ORACLE = "whitebox_oracle_0ms"
JSQ = "jsq_work"
BASES = (JSQ, "p2c")
TTL_NAMES = [f"wall_clock_lease_{t}ms" for t in TTLS]


def batch(args):
    name, seed, n = args
    trace = generate(name, seed, n)
    k = len(trace.replicas)
    policies = [
        cls(k, seed)
        for cls in (
            RoundRobinPolicy,
            PowerOfTwoPolicy,
            JSQWorkPolicy,
            StaticAffinityPolicy,
            RayPrefixAffinityPolicy,
        )
    ]
    policies.extend(WallClockLeasePolicy(k, seed, t) for t in TTLS)
    policies.append(FluxLeasePolicy(k, seed))
    policies.extend(WhiteBoxOraclePolicy(k, seed, t) for t in DELAYS)
    if name in CONTROLS:
        policies = [p for p in policies if p.name in (*BASES, FLUX)]
    if n > 320 or seed in VALIDATION:
        policies = [
            p
            for p in policies
            if p.name == FLUX
            or (name in WAVES and (p.is_lease or p.name in (JSQ, ORACLE)))
        ]
    return dict(
        workload=name,
        seed=seed,
        sessions=n,
        horizon_ms=trace.horizon_ms,
        replicas=[vars(c) for c in trace.replicas],
        policies={
            p.name: ClusterSimulator(trace.replicas, p).run(trace) for p in policies
        },
    )


def sign_test(differences):
    n = sum(d != 0 for d in differences)
    wins = sum(d > 0 for d in differences)
    tail = sum(comb(n, j) for j in range(min(wins, n - wins) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(rows):
    def series(name, policy, metric, n=320, seeds=SEEDS):
        return [
            r["policies"][policy][metric]
            for r in rows
            if r["workload"] == name and r["sessions"] == n and r["seed"] in seeds
        ]

    def avg(*args):
        return mean(series(*args))

    def error(name, policy, n, seeds):
        return [
            a + b
            for a, b in zip(
                series(name, policy, "false_expiration_rate", n, seeds),
                series(name, policy, "zombie_lease_rate", n, seeds),
                strict=True,
            )
        ]

    def recovered(name, metric, n=320, seeds=SEEDS):
        ref = avg(name, JSQ, metric, n, seeds)
        gap = ref - avg(name, ORACLE, metric, n, seeds)
        if gap <= 0:
            raise ValueError("Nonpositive oracle gain, recovery undefined")
        return 100 * (ref - avg(name, FLUX, metric, n, seeds)) / gap

    wave_rows, reductions, validation_p, gains, long_gains = [], [], [], [], []
    for seeds, label in [(SEEDS, "Original"), (VALIDATION, "Validation")]:
        for name in WAVES:
            for n in (320, 960):
                flux = error(name, FLUX, n, seeds)
                walls = {t: error(name, t, n, seeds) for t in TTL_NAMES}
                best = min(walls, key=lambda t: mean(walls[t]))
                wall = walls[best]
                reduction = 100 * (1 - mean(flux) / mean(wall))
                reductions.append(reduction)
                # Require wins against every candidate (intersection-union test).
                p = max(
                    sign_test([a - b for a, b in zip(v, flux)]) for v in walls.values()
                )
                if seeds == VALIDATION:
                    validation_p.append(p)
                fe = avg(name, FLUX, "false_expiration_rate", n, seeds)
                ttft, span = [
                    recovered(name, metric, n, seeds)
                    for metric in ("mean_ttft_ms", "mean_session_makespan_ms")
                ]
                (long_gains if n == 960 else gains).extend([ttft, span])
                wave_rows.append(
                    f"| {label} | {name} | {n} | {100 * fe:.3f}% | {100 * mean(flux):.3f}% | {100 * mean(wall):.3f}% ({best}) | {reduction:.1f}% | {p:.4f} | {ttft:.2f}% | {span:.2f}% |"
                )

    g1 = "Pass" if min(reductions) >= 25 and max(validation_p) < 0.05 else "Fail"
    detail = f"Minimum combined error reduction {min(reductions):.1f}%. Largest validation p={max(validation_p):.4f}."
    mae = avg(SHOCK, FLUX, "capacity_mae_pct")
    shock_rows, errors_all, recovery_counts = [], [], []
    for seeds, label in [(SEEDS, "Original"), (VALIDATION, "Validation")]:
        for n in (320, 960):
            overall = avg(SHOCK, FLUX, "capacity_mae_pct", n, seeds)
            early, late = [
                mean(x[2] for x in series(SHOCK, FLUX, key + "_mae_pct", n, seeds))
                for key in ("early_post", "late_post")
            ]
            rec = [r[2] for r in series(SHOCK, FLUX, "recovery", n, seeds)]

            def med(key):
                return median(
                    r[key] if r[key] is not None else float("inf") for r in rec
                )

            errors_all.extend([overall, late])
            recovery_counts.append(med("recovery_updates"))
            shock_rows.append(
                f"| {label} | {n} | {overall:.2f}% | {early:.2f}% | {late:.2f}% | {med('recovery_ms'):.0f} | {med('recovery_turns'):g} | {med('recovery_updates'):g} |"
            )
    g2 = "Pass" if max(errors_all) <= 15 and max(recovery_counts) <= 15 else "Fail"
    recovery = []
    for name in (NAMES[0], SHOCK):
        vals = [
            recovered(name, metric)
            for metric in ("mean_ttft_ms", "mean_session_makespan_ms")
        ]
        gains.extend(vals)
        recovery.append(f"{name} {vals[0]:.2f}% / {vals[1]:.2f}%")
    g3 = "Pass" if min(gains) >= 80 and min(long_gains) >= 85 else "Fail"
    negative = []
    deltas = []
    for name in NAMES[4:] + CONTROLS:
        vals = []
        for metric in ("p99_ttft_ms", "p99_e2e_ms"):
            for policy in BASES:
                delta = 100 * (avg(name, FLUX, metric) / avg(name, policy, metric) - 1)
                vals.append(f"{delta:+.2f}%")
                deltas.append(delta)
        negative.append(f"| {name} | " + " | ".join(vals) + " |")
    g4 = "Pass" if max(deltas) <= 2 else "Fail"
    gates = [
        ("1. Wave lease errors", g1, detail),
        (
            "2. Capacity within 15%",
            g2,
            f"Original shock MAE {mae:.2f}%. Worst overall or late post-shock error {max(errors_all):.2f}%. Slowest median recovery {max(recovery_counts):g} updates.",
        ),
        (
            "3. ≥80% recovery, ≥85% long waves",
            g3,
            f"Minimum long wave {min(long_gains):.2f}%. TTFT / makespan vs JSQ. "
            + ", ".join(recovery),
        ),
        (
            "4. ≤2% p99 regression",
            g4,
            f"Worst delta {max(deltas):+.2f}% across both metrics and both baselines.",
        ),
    ]
    lines = [
        "# Week 1 falsification · FluxLease v2",
        "",
        "Four replicas with flat LRU. Original seeds 11–15 preserve the v1 comparison and informed development along with seeds 0–9 and 101–112. Fresh validation uses paired seeds 201–212 on both waves and shock. Cells average per-seed statistics unless specified. Times in ms. All gates here concern simulation only.",
        "",
        "| Gate | Verdict | Evidence |",
        "|---|---|---|",
        *[f"| {a} | **{b}** | {c} |" for a, b, c in gates],
        "",
        "## Wave lease errors and recovery",
        "",
        "| Set | Trace | Sessions | FE | FE + zombie | Best TTL error | Reduction | Max p | TTFT recovery | Makespan recovery |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *wave_rows,
        "",
        "## Negative controls",
        "",
        "| Workload | TTFT vs JSQ | TTFT vs P2C | E2E vs JSQ | E2E vs P2C |",
        "|---|---:|---:|---:|---:|",
        *negative,
        "",
        "## Capacity tracking",
        "",
        "| Set | Sessions | Overall MAE | Shocked early | Shocked late | Median recovery ms | Local turns | Accepted updates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *shock_rows,
        "",
        "Recovery counts local TTFT callbacks and accepted observations through first entry within 15% after the shrink, reported as medians. Early and late errors refer to replica 2 over 0.50–0.75 T and 0.75–1.00 T. The table below uses the original 320-session runs.",
        "",
        "Mean estimates in tokens, with mean absolute percentage error in parentheses. Windows use the session-start horizon T. Overall errors include startup and all turns after T.",
        "",
        "| Window | Replica 0 | Replica 1 | Replica 2 | Replica 3 |",
        "|---|---:|---:|---:|---:|",
        "| True before → after | 20000 | 20000 | 56000 → 18000 | 56000 |",
    ]
    for key, window in [
        ("pre", "0.25–0.50 T"),
        ("early_post", "0.50–0.75 T"),
        ("late_post", "0.75–1.00 T"),
    ]:
        estimates = series(SHOCK, FLUX, key + "_estimate")
        errors = series(SHOCK, FLUX, key + "_mae_pct")
        lines.append(
            "| "
            + window
            + " | "
            + " | ".join(
                f"{mean(e):.0f} ({mean(d):.2f}%)"
                for e, d in zip(zip(*estimates), zip(*errors))
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The 960-session trace triples each wave phase duration and the session-start horizon. This changes the overlap of long-running sessions. It is not a continuation of the shorter sample.",
            "",
            "## Full sweep",
            "",
            "FE and zombie are percentages of all eligible returns, measured at arrival against the complete reusable chain on the last replica. A queue-driven migration is independent of this survival prediction. Dashes indicate an undefined rate or a policy without leases.",
            "",
        ]
    )
    comparisons = [(name, 320) for name in NAMES + CONTROLS] + [
        (name, 960) for name in WAVES
    ]
    for name, n in comparisons:
        lines.extend(
            [
                f"### {name} · {n} sessions",
                "",
                "| Policy | TTFT mean | TTFT p99 | E2E p99 | Session mean | Session p99 | Hit % | FE % | Zombie % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for policy in next(
            r["policies"]
            for r in rows
            if r["workload"] == name and r["sessions"] == n and r["seed"] in SEEDS
        ):
            vals = []
            for metric in (
                "mean_ttft_ms",
                "p99_ttft_ms",
                "p99_e2e_ms",
                "mean_session_makespan_ms",
                "p99_session_makespan_ms",
                "cache_hit_token_rate",
                "false_expiration_rate",
                "zombie_lease_rate",
            ):
                values = series(name, policy, metric, n)
                vals.append(
                    "—"
                    if values[0] is None
                    else f"{mean(values) * (100 if metric.endswith('_rate') else 1):.2f}"
                )
            lines.append(f"| {policy} | " + " | ".join(vals) + " |")
        lines.append("")
    lines.extend(
        [
            "## Interpretation and limits",
            "",
            "- The v2 simulation criterion for a large effect is at least 25% relative error reduction in each wave cell. The original plan gave no numeric cutoff. Validation requires every two-sided paired sign test against each TTL to pass at 5% in every wave cell. The original five pairs cannot reach 5%.",
            "- The 300 and 1500 ms TTLs tie on bimodal pauses. Continuous pauses are log-normal with median 800 ms and log standard deviation 1.5. The TTL grid is unchanged.",
            "- Capacity requires ≤15% overall and late shocked-worker error and median recovery within 15 accepted updates. First entry can precede stable recovery. Early-window error includes the wait for informative returns.",
            "- Each policy induces its own future cache contents and arrivals. Error differences therefore include routing feedback. A frozen-trace classifier ablation would isolate prediction quality.",
            "- Capacity error averages absolute relative error across workers at each dispatch. The simulator knows the capacity, the gateway does not. A 32,768-token prior sits close to the 32,000-token homogeneous setting. The shock trace tests identification away from that prior.",
            "- Recovery divides the JSQ-to-FluxLease improvement by the JSQ-to-exact-oracle improvement. The greedy oracle can lose to another policy. The 50 and 200 ms variants replay timestamped cache changes.",
            "- Negative controls compare ratios of five-seed mean p99s. Short-prefix traffic uses a 128-token shared history and 8 ms noise. Below 256 reusable tokens FluxLease falls back to JSQ by construction. The uniform control has four turns, the infinite control has one billion tokens per replica.",
            "- These are synthetic FCFS prefill trials with concurrent decode and reserved output space. They do not establish behavior with chunked prefill, live GPU batching or public arrival traces.",
            "",
        ]
    )
    return gates, "\n".join(lines)


def main():
    start = perf_counter()
    jobs = [(name, seed, 320) for name in NAMES + CONTROLS for seed in SEEDS]
    jobs.extend((name, seed, 960) for name in (*WAVES, SHOCK) for seed in SEEDS)
    jobs.extend(
        (name, seed, n)
        for name in (*WAVES, SHOCK)
        for seed in VALIDATION
        for n in (320, 960)
    )
    with ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(batch, jobs))
    gates, summary = summarize(rows)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    (output / "week1_v2_falsification.json").write_text(
        json.dumps(
            dict(mode="flat_lru", gates=gates, runs=rows), indent=2, allow_nan=False
        )
        + "\n"
    )
    (output / "week1_v2_summary.md").write_text(summary)
    print(summary.split("## Full sweep")[0])
    print(
        f"{sum(len(r['policies']) for r in rows)} runs in {perf_counter() - start:.2f} seconds"
    )


if __name__ == "__main__":
    main()
