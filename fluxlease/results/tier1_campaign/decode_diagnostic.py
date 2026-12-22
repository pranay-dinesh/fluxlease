"""Supplementary paired check on the 960-session shock. All simulation is remote."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts") if modal.is_local() else "/root/scripts")
from modal_cpu_tier1_campaign import API, TTFT, SEEDS, SHOCK, image, policy, sign_test  # noqa: E402

app = modal.App("fluxlease-shock-diagnostic")
image = image.add_local_file(
    ROOT / "scripts/modal_cpu_tier1_campaign.py",
    "/root/scripts/modal_cpu_tier1_campaign.py",
)


def run_pair(seed):
    if modal.is_local():
        raise RuntimeError("Run on Modal")
    from fluxlease.sim import ClusterSimulator
    from fluxlease.workloads import generate

    trace = generate(SHOCK, seed, 960)
    result = {}
    for name in (TTFT, API):
        p = policy("before_decode", seed)
        if name == API:
            p.feedback_mode = "api_usage"
            p.name = API
        x = ClusterSimulator(trace.replicas, p).run(trace)
        pre, late = x["pre_estimate"], x["late_post_estimate"]
        x["shock_gate"] = bool(
            max(pre[:2]) < 32768 < min(pre[2:])
            and abs(late[2] - 18000) < min(2700, abs(pre[2] - 18000))
            and min(late[3], pre[3]) > 40000
            and all(x["updates"])
        )
        result[name] = x
    return result


@app.function(image=image, cpu=16, memory=8192, timeout=1800)
def diagnostic(current):
    import numpy as np

    with ProcessPoolExecutor(max_workers=12) as executor:
        prior = list(executor.map(run_pair, SEEDS))
    rng = np.random.default_rng(4827)
    ix = rng.integers(12, size=(1000, 12))
    paired = {}
    for name in (TTFT, API):
        paired[name] = {}
        for key in (
            "mean_ttft_ms",
            "p99_ttft_ms",
            "mean_e2e_ms",
            "mean_session_makespan_ms",
            "capacity_mae_pct",
            "shock_gate",
        ):
            a, b = [
                np.array([r[name][key] for r in source], float)
                for source in (prior, current)
            ]
            d = b - a
            paired[name][key] = dict(
                before=float(a.mean()),
                after=float(b.mean()),
                delta=float(d.mean()),
                ci95=np.percentile(d[ix].mean(axis=1), [2.5, 97.5]).tolist(),
                p=sign_test(d),
            )
    return dict(seeds=SEEDS, prior=prior, paired=paired)


@app.local_entrypoint()
def main():
    dest = ROOT / "results/tier1_campaign"
    rows = json.loads((dest / "tier1_results.json").read_text())["rows"]
    runs = [
        r
        for r in rows
        if r["group"] == "main" and r["workload"] == SHOCK and r["sessions"] == 960
    ]
    assert [r["seed"] for r in runs] == SEEDS
    result = diagnostic.remote([r["policies"] for r in runs])
    (dest / "decode_diagnostic.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    (dest / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print(json.dumps(result["paired"]))
