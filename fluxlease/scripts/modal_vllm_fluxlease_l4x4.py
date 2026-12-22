"""modal run --detach scripts/modal_vllm_fluxlease_l4x4.py"""

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import traceback
from statistics import mean, stdev

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(
    0, str(ROOT / "scripts") if modal.is_local() else "/root/fluxlease/scripts"
)
from modal_vllm_fluxlease_asymmetric import OUTPUT, decode_id, image, workers  # noqa: E402

app = modal.App("fluxlease-l4x4")
image = image.add_local_file(
    ROOT / "scripts/modal_vllm_fluxlease_asymmetric.py",
    "/root/fluxlease/scripts/modal_vllm_fluxlease_asymmetric.py",
)
SEEDS = (1001, 1002, 1003)
UTILIZATIONS = ("0.76", "0.76", "0.88", "0.88")
POLICIES = (
    "jsq_work",
    "static_affinity",
    "ray_prefix_affinity",
    "wall_clock_lease_1500ms",
    "fluxlease_ttft",
    "fluxlease_api",
)
CONTROL = ("jsq_work", "fluxlease_ttft", "fluxlease_api")


def order(seed):
    # Randomize the base order once. Each policy occupies one early, one
    # middle and one late position, with mean position 3.33 or 3.67.
    names = list(POLICIES)
    random.Random(SEEDS[0]).shuffle(names)
    return [
        names[i]
        for i in ((0, 1, 2, 3, 4, 5), (2, 3, 4, 5, 0, 1), (5, 4, 1, 0, 3, 2))[
            SEEDS.index(seed)
        ]
    ]


def policy_for(name, seed):
    from fluxlease.policies import (
        FluxLeasePolicy,
        JSQWorkPolicy,
        RayPrefixAffinityPolicy,
        StaticAffinityPolicy,
        WallClockLeasePolicy,
    )

    options = [
        JSQWorkPolicy(4, seed),
        StaticAffinityPolicy(4, seed),
        RayPrefixAffinityPolicy(4, seed, imbalance_threshold_reqs=2),
        WallClockLeasePolicy(4, seed),
        FluxLeasePolicy(4, seed),
        FluxLeasePolicy(4, seed, feedback_mode="api_usage"),
    ]
    return next(p for p in options if p.name == name)


def trace(seed, control=False):
    rng = random.Random(seed)
    sessions = []
    for sid in range(96):
        phase = rng.choices(range(6), weights=[1, 6] * 3)[0]
        start = (phase + rng.random()) * 14000
        base = rng.randrange(138, 188) * 16
        turns = 12 if sid < 16 else 4
        pauses = [rng.lognormvariate(math.log(1300), 1.15) for _ in range(turns - 1)]
        tokens = [rng.randrange(1000, 25000) for _ in range(base)]
        for turn in range(turns - 1):
            tokens.extend([decode_id(sid, turn)] * OUTPUT)
            tokens.extend(rng.randrange(1000, 25000) for _ in range(256 - OUTPUT))
        if control:
            start, pauses, tokens = 300 * sid, [], tokens[:base]
        sessions.append(
            dict(sid=sid, start=start, base=base, pauses=pauses, tokens=tokens)
        )
    return sessions


@app.cls(
    image=image,
    gpu="L4:4",
    timeout=3000,
    scaledown_window=45,
    max_containers=1,
    volumes={
        "/root/.cache/huggingface": modal.Volume.from_name(
            "locality-huggingface-cache"
        ),
        "/root/.cache/vllm": modal.Volume.from_name("locality-vllm-cache"),
    },
)
class Benchmark:
    @modal.enter()
    async def setup(self):
        self.directory = Path(tempfile.mkdtemp())
        inventory = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        )
        print(inventory, flush=True)
        (self.directory / "devices.txt").write_text(inventory)
        lines = inventory.splitlines()
        if (
            len(lines) != 4
            or len({line.split(",")[1] for line in lines}) != 4
            or not all("NVIDIA L4" in line for line in lines)
        ):
            raise RuntimeError("Expected four distinct L4s")
        self.servers = workers(self.directory, UTILIZATIONS)
        self.run_one, _ = await self.servers.__aenter__()

    @modal.exit()
    async def cleanup(self):
        if hasattr(self, "run_one"):
            await self.servers.__aexit__(None, None, None)

    @modal.method()
    async def measure(self, seed, name, control):
        workload = "control" if control else "main"
        prefix = f"{workload}_{seed}"
        label = prefix + "_" + name
        sessions = trace(seed, control)
        directory = self.directory
        trace_file = directory / f"{prefix}_trace.json"
        if not trace_file.exists():
            trace_file.write_text(json.dumps(sessions))
        result = None
        try:
            result = await self.run_one(
                label, workload, policy_for(name, seed), sessions
            )
            result.update(seed=seed, label=label)
            print(
                "Completed", label, result["elapsed_ms"], result["ttft_ms"], flush=True
            )
        except Exception:
            (directory / "error.txt").write_text(traceback.format_exc())
        files = {
            p.name: p.read_bytes()
            for p in directory.iterdir()
            if p.name.startswith(label)
            or p.suffix in (".log", ".txt")
            or p.name == "calibration.json"
            or p == trace_file
        }
        return result, files


def aggregate(results):
    summary = {}
    for name in POLICIES:
        runs = [r for r in results if r["workload"] == "main" and r["policy"] == name]
        if not runs:
            continue
        metrics = {
            key: [r[key]["mean"] for r in runs]
            for key in ("ttft_ms", "e2e_ms", "makespan_ms")
        }
        metrics["p99_ttft_ms"] = [r["ttft_ms"]["p99"] for r in runs]
        for key in (
            "usage_hit_pct",
            "prefix_hit_pct",
            "final_mae_pct",
            "capacity_mae_pct",
        ):
            if key in runs[0]:
                metrics[key] = [r[key] for r in runs]
        if "C_hat" in runs[0]:
            for w in range(4):
                for key in ("C_hat", "final_error_pct"):
                    metrics[f"{key}_{w}"] = [r[key][w] for r in runs]
        summary[name] = {
            k: dict(mean=mean(v), std=stdev(v) if len(v) > 1 else None, n=len(v))
            for k, v in metrics.items()
        }
    return summary


def save(dest, results):
    summary = aggregate(results)
    caps = results[0]["true_kv_capacity_tokens"]
    (dest / "summary.json").write_text(
        json.dumps(
            dict(
                runs=results,
                aggregate=summary,
                capacities=caps,
                complete=len(results) == 21,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    lines = [
        "# Four-L4 paired benchmark",
        "",
        f"{len(results)}/21 runs saved. Startup KV capacities in tokens were {caps}.",
        "Mean ± sample SD across trace seeds. Latencies in ms. Session spans include pauses.",
        "Usage hit rate counts completed prompt tokens. Prometheus counts cache lookups.",
        "",
        "|Policy|n|TTFT|p99 TTFT|E2E|Session span|Usage %|Prometheus %|Final MAPE %|Dispatch MAPE %|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(m):
        if m is None:
            return "—"
        return f"{m['mean']:.2f}" + (
            f" ± {m['std']:.2f}" if m["std"] is not None else ""
        )

    for name, metrics in summary.items():
        lines.append(
            f"|{name}|{metrics['ttft_ms']['n']}|"
            + "|".join(
                fmt(metrics.get(k))
                for k in (
                    "ttft_ms",
                    "p99_ttft_ms",
                    "e2e_ms",
                    "makespan_ms",
                    "usage_hit_pct",
                    "prefix_hit_pct",
                    "final_mae_pct",
                    "capacity_mae_pct",
                )
            )
            + "|"
        )
    lines += [
        "",
        "## Final absolute percentage error by worker",
        "",
        "|Policy|W0|W1|W2|W3|",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in summary.items():
        if "C_hat_0" in metrics:
            lines.append(
                f"|{name}|"
                + "|".join(fmt(metrics[f"final_error_pct_{w}"]) for w in range(4))
                + "|"
            )
    lines += [
        "",
        "## Single-turn control",
        "",
        "|Policy|TTFT|p99 TTFT|E2E|Usage %|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["workload"] == "control":
            lines.append(
                f"|{r['policy']}|{r['ttft_ms']['mean']:.2f}|{r['ttft_ms']['p99']:.2f}|"
                f"{r['e2e_ms']['mean']:.2f}|{r['usage_hit_pct']:.2f}|"
            )
    lines += ["", "## Scheduled order", ""] + [
        f"- {s} — {', '.join(order(s))}" for s in SEEDS
    ]
    (dest / "summary.md").write_text("\n".join(lines) + "\n")


@app.local_entrypoint()
def main(controls_only: bool = False):
    dest = ROOT / "results/modal_l4x4" / time.strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    for source in [
        Path(__file__),
        ROOT / "scripts/modal_vllm_fluxlease_asymmetric.py",
        ROOT / "scripts/modal_vllm_fluxlease_pilot.py",
        ROOT / "src/fluxlease/policies.py",
    ]:
        (dest / source.name).write_bytes(source.read_bytes())
    benchmark = Benchmark()
    results = []
    jobs = [(s, n, False) for s in SEEDS for n in order(s)] + [
        (1001, n, True) for n in CONTROL
    ]
    if controls_only:
        jobs = jobs[-3:]
    for job in jobs:
        result, files = benchmark.measure.remote(*job)
        for name, data in files.items():
            path = dest / name
            if (
                path.exists()
                and name in ("devices.txt", "calibration.json")
                and path.read_bytes() != data
            ):
                raise RuntimeError("GPU container changed between calls")
            path.write_bytes(data)
        if result is None:
            raise RuntimeError(files["error.txt"].decode())
        print(result["label"], result["elapsed_ms"], result["ttft_ms"], flush=True)
        results.append(result)
        save(dest, results)
