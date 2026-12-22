"""Run with modal run scripts/modal_vllm_fluxlease_calibrated.py."""

import math
import random
import sys
import time
import traceback
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if not modal.is_local():
    sys.path.insert(0, "/root/fluxlease/scripts")
from modal_vllm_fluxlease_asymmetric import (  # noqa: E402
    OUTPUT, SEED, collect, decode_id, experiment, image,
)

app = modal.App("fluxlease-calibrated")
image = image.add_local_file(
    ROOT / "scripts/modal_vllm_fluxlease_asymmetric.py",
    "/root/fluxlease/scripts/modal_vllm_fluxlease_asymmetric.py",
)
UTILIZATIONS = ("0.76", "0.88")


def trace():
    rng = random.Random(SEED)
    sessions = []
    for sid in range(54):
        phase = rng.choices(range(6), weights=[1, 6] * 3)[0]
        start = (phase + rng.random()) * 14000
        base = rng.randrange(138, 188) * 16
        turns = 12 if sid < 9 else 4
        pauses = [rng.lognormvariate(math.log(1300), 1.15) for _ in range(turns - 1)]
        tokens = [rng.randrange(1000, 25000) for _ in range(base)]
        for turn in range(turns - 1):
            tokens.extend([decode_id(sid, turn)] * OUTPUT)
            tokens.extend(rng.randrange(1000, 25000) for _ in range(256 - OUTPUT))
        sessions.append(dict(sid=sid, start=start, base=base, pauses=pauses, tokens=tokens))
    return sessions


def policies():
    from fluxlease.policies import (
        FluxLeasePolicy, JSQWorkPolicy, RayPrefixAffinityPolicy,
        StaticAffinityPolicy, WallClockLeasePolicy,
    )

    return [
        JSQWorkPolicy(2, SEED),
        StaticAffinityPolicy(2, SEED),
        RayPrefixAffinityPolicy(2, SEED, imbalance_threshold_reqs=2),
        WallClockLeasePolicy(2, SEED),
        FluxLeasePolicy(2, SEED, feedback_mode="ttft"),
        FluxLeasePolicy(2, SEED, feedback_mode="api_usage"),
    ]


def report(results, probes):
    lines = [
        "# Two feedback modes on two Modal L4s", "",
        "One fixed-order run per policy, 54 sessions and 288 requests each. "
        "The same prompts, starts and pauses produce completion-dependent arrivals. "
        "Latency cells show mean / p50 / p95 / p99 in ms. Session spans include pauses. "
        "Usage counts completed prompt tokens. Prometheus counts lookup tokens.", "",
        "| Policy | TTFT | E2E | Session span | Usage | Prometheus | W0 / W1 | Preemptions | Migrations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cells = [
            " / ".join(f"{r[field][q]:.1f}" for q in ("mean", "p50", "p95", "p99"))
            for field in ("ttft_ms", "e2e_ms", "makespan_ms")
        ]
        lines.append(
            f"| {r['policy']} | " + " | ".join(cells)
            + f" | {r['usage_hit_pct']:.2f}% | {r['prefix_hit_pct']:.2f}% "
            + f"| {r['worker_counts'][0]} / {r['worker_counts'][1]} "
            + f"| {r['preemptions']} | {r['migrations']} |"
        )
    lines += ["", "## Calibration", ""]
    for w, p in enumerate(probes):
        lines.append(
            f"- W{w} had {results[0]['true_kv_capacity_tokens'][w]:,} KV tokens. "
            f"Eight pairs after warmup averaged {p['cold']['mean']:.1f} ms cold "
            f"and {p['warm']['mean']:.1f} ms warm, with pooled SNR {p['pooled_snr']:.2f}."
        )
    lines += ["", "## Same-worker returns", "",
              "A hit requires half the reusable prefix. Misses do not identify eviction causes. "
              "The pinned vLLM build omits usage details on zero hits. Both workers were probed. "
              "The Ray-style baseline switches at a gap of two active requests.", ""]
    for r in results:
        n = r["same_worker_returns"]
        lines.append(
            f"- {r['policy']} missed {r['misses']}/{r['returns']} returns and "
            f"{r['same_worker_misses']}/{n} same-worker returns ({100*r['same_worker_misses']/n:.2f}%)."
        )
        if "detector" not in r:
            continue
        d = r["detector"]
        lines.append(
            f"  Final estimates were {r['C_hat'][0]:.0f} / {r['C_hat'][1]:.0f} tokens, "
            f"with {r['final_mae_pct']:.2f}% final mean absolute percentage error "
            f"and {r['capacity_mae_pct']:.2f}% across dispatches. "
            f"Coverage was {d['usable']}/{n} ({100*d['usable']/n:.2f}%), "
            f"with {r['updates']} updates by worker, {sum(r['censored'])} censored "
            f"and {sum(r['skipped'])} skipped."
        )
        if r["policy"] == "fluxlease_ttft":
            lines.append(
                f"  Labeled TP / FP / FN / TN were {d['true_positive']} / {d['false_positive']} / "
                f"{d['false_negative']} / {d['true_negative']}. "
                f"Conditional precision and recall were {d['precision']} and {d['recall']}."
            )
        else:
            lines.append("  API labels come from the scoring field itself. Classification accuracy is circular.")
    return "\n".join(lines) + "\n"


async def calibrated(directory):
    await experiment(directory, utilizations=UTILIZATIONS, make_trace=trace,
                     policies=policies(), render=report)


@app.function(
    image=image, gpu="L4:2", timeout=3600, scaledown_window=2, max_containers=1,
    volumes={
        "/root/.cache/huggingface": modal.Volume.from_name("locality-huggingface-cache"),
        "/root/.cache/vllm": modal.Volume.from_name("locality-vllm-cache"),
    },
)
def run():
    return collect(calibrated)


@app.local_entrypoint()
def main():
    dest = ROOT / "results/modal_calibrated" / time.strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    for source in [Path(__file__), ROOT / "scripts/modal_vllm_fluxlease_asymmetric.py",
                   ROOT / "scripts/modal_vllm_fluxlease_pilot.py", ROOT / "src/fluxlease/policies.py"]:
        (dest / source.name).write_bytes(source.read_bytes())
    try:
        files = run.remote()
    except Exception:
        (dest / "launch_error.txt").write_text(traceback.format_exc())
        raise
    for name, data in files.items():
        (dest / name).write_bytes(data)
    print(dest)
    if "error.txt" in files:
        raise RuntimeError(files["error.txt"].decode())
