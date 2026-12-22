"""Run via modal run --detach scripts/modal_cpu_tier1_campaign.py."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src") if modal.is_local() else "/root/src")
app = modal.App("fluxlease-tier1")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6")
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    .add_local_dir(
        ROOT / "src/fluxlease",
        remote_path="/root/src/fluxlease",
        ignore=["__pycache__", "*.pyc"],
    )
)
SEEDS = list(range(301, 313))
JSQ, STATIC, RAY = "jsq_work", "static_affinity", "ray_prefix_affinity"
TTFT, API = "fluxlease_ttft", "fluxlease_api"
TTL = [f"wall_clock_lease_{t}ms" for t in (300, 1500, 5000)]
ORACLES = [f"whitebox_oracle_{t}ms" for t in (0, 50, 200)]
ORACLE = ORACLES[0]
MAIN = ["rr", "p2c", JSQ, STATIC, RAY, *TTL, TTFT, API, *ORACLES]
PHASE = [JSQ, STATIC, TTL[1], TTFT, API, ORACLE]
RADIX = [JSQ, STATIC, RAY, TTL[1], TTFT, API, ORACLE]
ABLATIONS = ["no_overlap_censoring", "no_shadow_lru", "no_robust_mle", "no_queue_gate"]
CONTROLS = ["neg_no_reuse", "neg_short_prefix", "neg_uniform", "neg_infinite"]
WAVE, CW, SHOCK = "nonstationary_wave", "continuous_wave", "heterogeneous_shock"
ABL_CASES = [(WAVE, 960), (CW, 320), (SHOCK, 320)]
MAIN_CASES = [("skewed_agent", 320)] + [
    (w, n) for w in (WAVE, CW, SHOCK) for n in (320, 960)
]
METRICS = (
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_e2e_ms",
    "mean_session_makespan_ms",
    "hit_pct",
    "lease_error_pct",
    "capacity_mae_pct",
)
KAPPAS, PAUSES = (1, 2, 4, 6, 10), (250, 600, 1200, 2500, 5000)


def jobs():
    for seed in SEEDS:
        for w, n in MAIN_CASES:
            yield "main", w, n, seed, 6, 800
        for w in (CW, SHOCK):
            yield "radix", w, 320, seed, 6, 800
        for w in CONTROLS:
            yield "control", w, 320, seed, 6, 800
    for k in KAPPAS:
        for pause in PAUSES:
            for seed in SEEDS[:6]:
                yield "phase", CW, 320, seed, k, pause
    yield "diagnostic", SHOCK, 960, 0, 6, 800


def policy(name, seed):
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

    if name in ABLATIONS:
        return FluxLeasePolicy(4, seed, **{name.replace("no_", "enable_", 1): False})
    if name == "before_decode":

        class Prior(FluxLeasePolicy):
            def work(self, t):
                return [
                    max(0.0, self.free[w] - t)
                    + (max(0.0, float(m.coef[2])) + (0 if self.queued[w] else 0.5))
                    * self.active_requests[w]
                    for w, m in enumerate(self.models)
                ]

        return Prior(4, seed)
    if name in TTL:
        return WallClockLeasePolicy(4, seed, int(name.split("_")[-1][:-2]))
    if name in ORACLES:
        return WhiteBoxOraclePolicy(4, seed, int(name.split("_")[-1][:-2]))
    if name == RAY:
        return RayPrefixAffinityPolicy(4, seed, imbalance_threshold_reqs=2)
    if name == API:
        return FluxLeasePolicy(4, seed, feedback_mode="api_usage")
    return {
        TTFT: FluxLeasePolicy,
        JSQ: JSQWorkPolicy,
        STATIC: StaticAffinityPolicy,
        "rr": RoundRobinPolicy,
        "p2c": PowerOfTwoPolicy,
    }[name](4, seed)


def batch(args):
    if modal.is_local():
        raise RuntimeError("Campaign simulations must run on Modal")
    from fluxlease.sim import ClusterSimulator
    from fluxlease.workloads import generate

    group, w, n, seed, k, pause = args
    mode = "radix_lru" if group == "radix" else "flat_lru"
    names = {
        "main": MAIN + (ABLATIONS if (w, n) in ABL_CASES else []),
        "control": ["p2c", JSQ, TTFT, API],
        "radix": RADIX,
        "phase": PHASE,
        "diagnostic": ["before_decode", TTFT, API],
    }[group]
    trace = generate(w, seed, n, burst_ratio=k, pause_median_ms=pause)
    results = {}
    for name in names:
        p = policy(name, seed)
        r = ClusterSimulator(trace.replicas, p, mode).run(trace)
        assert r["requests"] == sum(len(s.turns) for s in trace.sessions)
        r["hit_pct"] = 100 * r["cache_hit_token_rate"]
        r["lease_error_pct"] = (
            100 * (r["false_expirations"] + r["zombie_leases"]) / r["lease_returns"]
            if r["lease_returns"]
            else None
        )
        if w == SHOCK and "late_post_estimate" in r:
            pre, late = r["pre_estimate"], r["late_post_estimate"]
            r["shock_gate"] = bool(
                max(pre[:2]) < 32768 < min(pre[2:])
                and abs(late[2] - 18000) < min(2700, abs(pre[2] - 18000))
                and min(late[3], pre[3]) > 40000
                and all(r["updates"])
            )
        results[name] = r
    return dict(
        group=group,
        workload=w,
        sessions=n,
        seed=seed,
        mode=mode,
        kappa=k,
        pause_median_ms=pause if w == CW else None,
        replicas=[vars(c) for c in trace.replicas],
        horizon_ms=trace.horizon_ms,
        policies=results,
    )


def sign_test(d):
    n = sum(int(x != 0) for x in d)
    wins = sum(int(x < 0) for x in d)
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(wins, n - wins) + 1)) / 2**n)


def summarize(rows):
    import numpy as np

    rng = np.random.default_rng(4827)
    summaries = {}
    for row in rows:
        group = row["group"]
        key = f"{group}/{row['workload']}/{row['sessions']}"
        if group == "phase":
            key += f"/{row['kappa']}/{row['pause_median_ms']}"
        summaries.setdefault(key, []).append(row)
    for key, runs in summaries.items():
        n = len(runs)
        assert [r["seed"] for r in runs] == (
            SEEDS[:6]
            if key.startswith("phase")
            else [0]
            if key.startswith("diagnostic")
            else SEEDS
        )
        ix = rng.integers(n, size=(1000, n))
        names = list(runs[0]["policies"])
        data = {
            name: {
                metric: np.array([r["policies"][name][metric] for r in runs])
                for metric in METRICS
                if runs[0]["policies"][name][metric] is not None
            }
            for name in names
        }

        def estimate(x):
            return dict(
                mean=float(x.mean()),
                ci95=np.percentile(x[ix].mean(axis=1), [2.5, 97.5]).tolist(),
            )

        stats, paired, recovery = {}, {}, {}
        for name in names:
            stats[name] = {m: estimate(x) for m, x in data[name].items()}
            if "shock_gate" in runs[0]["policies"][name]:
                stats[name]["shock_gate_passes"] = sum(
                    r["policies"][name]["shock_gate"] for r in runs
                )
        for a, b in combinations(names, 2):
            paired[a + " minus " + b] = {
                m: dict(**estimate(x - data[b][m]), p=sign_test(x - data[b][m]))
                for m, x in data[a].items()
                if m in data[b]
            }
        if ORACLE in names:
            for name in (TTFT, API):
                recovery[name] = {}
                for m in METRICS[:4]:
                    gain, gap = (
                        data[JSQ][m] - data[name][m],
                        data[JSQ][m] - data[ORACLE][m],
                    )
                    den = gap[ix].mean(axis=1)
                    recovery[name][m] = dict(
                        pct=float(100 * gain.mean() / gap.mean())
                        if gap.mean() > 0
                        else None,
                        ci95=np.percentile(
                            100 * gain[ix].mean(axis=1) / den, [2.5, 97.5]
                        ).tolist()
                        if (den > 0).all()
                        else None,
                        nonpositive_draws=int((den <= 0).sum()),
                    )

        def winner(options):
            return min(options, key=lambda a: stats[a]["mean_ttft_ms"]["mean"])

        summaries[key] = dict(
            n=n,
            stats=stats,
            paired=paired,
            recovery=recovery,
            winner=winner(names),
            gateway_winner=winner(
                [a for a in names if a not in ORACLES and a not in ABLATIONS]
            ),
        )
    return summaries


@app.function(image=image, cpu=16, memory=8192, timeout=1800)
def campaign():
    tasks = list(jobs())
    start = time.monotonic()
    rows = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(batch, job): i for i, job in enumerate(tasks)}
        for count, future in enumerate(as_completed(futures), 1):
            rows[futures[future]] = future.result()
            if count % 10 == 0 or count == len(tasks):
                print(
                    f"{count}/{len(tasks)} batches in {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    result = dict(
        seeds=SEEDS,
        resamples=1000,
        bootstrap_seed=4827,
        rows=rows,
        summaries=summarize(rows),
    )
    return json.dumps(result, allow_nan=False, separators=(",", ":")).encode()


@app.local_entrypoint()
def main():
    dest = ROOT / "results/tier1_campaign"
    dest.mkdir(parents=True, exist_ok=True)
    for source in [Path(__file__), *(ROOT / "src/fluxlease").glob("*.py")]:
        (dest / source.name).write_bytes(source.read_bytes())
    (dest / "tier1_results.json").write_bytes(campaign.remote())
    sys.path.insert(0, str(ROOT / "scripts"))
    from report_tier1 import write_report

    write_report(dest)
    print(dest, flush=True)
