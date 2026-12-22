"""Run with modal run scripts/modal_vllm_fluxlease_asymmetric.py."""

import asyncio
from contextlib import asynccontextmanager
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from statistics import mean, stdev

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
if not modal.is_local():
    sys.path.insert(0, "/root/fluxlease/scripts")
from modal_vllm_fluxlease_pilot import (  # noqa: E402
    MODEL, URL, OUTPUT, SEED, capacity, completion, counters, decode_id,
    evaluate, image, replay, reset_worker, stats,
)

app = modal.App("fluxlease-v3-asymmetric")
image = image.add_local_file(
    ROOT / "scripts/modal_vllm_fluxlease_pilot.py",
    "/root/fluxlease/scripts/modal_vllm_fluxlease_pilot.py",
)
UTILIZATIONS = ("0.72", "0.90")


def trace():
    rng = random.Random(SEED)
    sessions = []
    for sid in range(64):
        phase = rng.choices(range(6), weights=[1, 6] * 3)[0]
        start = (phase + rng.random()) * 9000
        base = rng.randrange(144, 201) * 16
        turns = 12 if sid < 10 else 4
        pauses = [rng.lognormvariate(math.log(1400), 1.25) for _ in range(turns - 1)]
        tokens = [rng.randrange(1000, 25000) for _ in range(base)]
        for turn in range(turns - 1):
            tokens.extend([decode_id(sid, turn)] * OUTPUT)
            tokens.extend(rng.randrange(1000, 25000) for _ in range(208))
        sessions.append(
            dict(sid=sid, start=start, base=base, pauses=pauses, tokens=tokens)
        )
    return sessions


def control_trace():
    # Independent first turns at evenly spaced arrivals. No reusable prefix.
    return [
        dict(sid=i, base=s["base"], start=i * 625, pauses=[], tokens=s["tokens"][:s["base"]])
        for i, s in enumerate(trace())
    ]


def diagnose(result, rows, caps):
    evaluate(result, rows, caps)
    result["usage_hits"] = sum(r["cached_tokens"] for r in rows)
    result["usage_queries"] = sum(r["prompt_tokens"] for r in rows)
    result["usage_hit_pct"] = 100 * result["usage_hits"] / result["usage_queries"]
    returns = [r for r in rows if r["turn"]]
    same = [r for r in returns if r["worker"] == r["previous_worker"]]

    def miss(r):
        return 2 * r["cached_tokens"] < r["reusable"]

    result.update(
        returns=len(returns),
        misses=sum(map(miss, returns)),
        same_worker_returns=len(same),
        same_worker_misses=sum(map(miss, same)),
        same_worker_misses_by_worker=[
            sum(miss(r) for r in same if r["worker"] == w) for w in range(len(caps))
        ],
    )
    if "detector" not in result:
        return
    result["final_mae_pct"] = mean(result["final_error_pct"])
    d = result["detector"]
    tp = d["true_positive"]
    fp, fn = d["predicted_hits"] - tp, d["actual_hits"] - tp
    tn = d["usable"] - tp - fp - fn
    d.update(
        false_positive=fp, false_negative=fn, true_negative=tn,
        balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2
        if (tp + fn) and (tn + fp) else None,
        censored_overlapped=sum(r["prefill_overlapped"] and r["censored"] for r in same),
        censored_misses=sum(r["censored"] and miss(r) for r in same),
    )


def report(results, probes):
    lines = [
        "# FluxLease v3 on two Modal L4s", "",
        "One fixed-order run per policy. The main trace contains 336 requests across "
        "64 sessions. Latencies show mean / p50 / p95 / p99 in ms. Session times include pauses. "
        "Prometheus counts lookups and usage counts completed prompt tokens.", "",
        "| Workload | Policy | TTFT | E2E | Session makespan | Prometheus | Usage | W0 / W1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        cells = [
            " / ".join(f"{r[field][q]:.1f}" for q in ("mean", "p50", "p95", "p99"))
            for field in ("ttft_ms", "e2e_ms", "makespan_ms")
        ]
        lines.append(
            f"| {r['workload']} | {r['policy']} | " + " | ".join(cells)
            + f" | {r['prefix_hit_pct']:.2f}% | {r['usage_hit_pct']:.2f}% "
            + f"| {r['worker_counts'][0]} / {r['worker_counts'][1]} |"
        )
    f, jsq, control = results[-3:]
    d = f["detector"]

    def pct(v):
        return f"{100 * v:.2f}%" if v is not None else "undefined"

    lines += ["", "| Worker | Cold ms | Warm ms | SNR | KV tokens | Estimate | Error | Updates |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for w, probe in enumerate(probes):
        lines.append(
            f"| {w} | {probe['cold']['mean']:.1f} | {probe['warm']['mean']:.1f} "
            f"| {probe['pooled_snr']:.2f} | {f['true_kv_capacity_tokens'][w]} "
            f"| {f['C_hat'][w]:.0f} | {f['final_error_pct'][w]:.2f}% | {f['updates'][w]} |"
        )
    lines += [
        "",
        f"Final mean absolute percentage error was {f['final_mae_pct']:.2f}%. "
        f"Across all dispatches and workers it was {f['capacity_mae_pct']:.2f}%.",
        "",
        f"FluxLease had {f['misses']}/{f['returns']} misses on all returns and "
        f"{f['same_worker_misses']}/{f['same_worker_returns']} on same-worker returns "
        f"(W0 and W1 misses {f['same_worker_misses_by_worker']}). A hit requires "
        "at least half the reusable prefix in the completed request’s usage.",
        "",
        f"On {d['usable']}/{d['same_worker']} same-worker returns with labels, "
        f"TP / FP / FN / TN were {d['true_positive']} / {d['false_positive']} / "
        f"{d['false_negative']} / {d['true_negative']}. Precision was {pct(d['precision'])}, "
        f"recall {pct(d['recall'])}, balanced accuracy {pct(d['balanced_accuracy'])}. "
        f"{sum(f['censored'])} were censored, including {d['censored_overlapped']} overlapping "
        f"prefills and {d['censored_misses']} misses. {sum(f['skipped'])} failed the SNR or length gate.",
        "",
    ]
    changes = [100 * (control[k]["mean"] / jsq[k]["mean"] - 1) for k in ("ttft_ms", "e2e_ms")]
    lines.append(
        f"On 64 single turns, mean TTFT changed by {changes[0]:+.2f}% and mean E2E "
        f"by {changes[1]:+.2f}% versus JSQ. The 2% mean regression check "
        f"{'passed' if max(changes) <= 2 else 'failed'}. FluxLease uses JSQ for "
        "stateless traffic. A single run cannot establish equivalence."
    )
    return "\n".join(lines) + "\n"


@asynccontextmanager
async def workers(directory, utilizations):
    import httpx
    def write(name, obj):
        (directory / name).write_text(json.dumps(obj, indent=2, allow_nan=False))

    URL[:] = [f"http://127.0.0.1:{8000+w}" for w in range(len(utilizations))]
    processes = []
    generation = 0

    def stop():
        for proc in processes:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for proc in processes:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        processes.clear()

    async def start():
        nonlocal generation
        generation += 1
        paths = []
        for w in range(len(utilizations)):
            path = directory / f"worker_{w}_{generation}.log"
            paths.append(path)
            cmd = [
                "vllm",
                "serve",
                MODEL,
                "--host",
                "127.0.0.1",
                "--port",
                str(8000 + w),
                "--generation-config",
                "vllm",
                "--max-model-len",
                "6144",
                "--max-num-batched-tokens",
                "4096",
                "--gpu-memory-utilization",
                utilizations[w],
                "--block-size",
                "16",
                "--max-num-seqs",
                "32",
                "--enable-prefix-caching",
                "--enable-prompt-tokens-details",
            ]
            with path.open("w") as log:
                processes.append(
                    subprocess.Popen(
                        cmd,
                        env=dict(
                            os.environ,
                            CUDA_VISIBLE_DEVICES=str(w),
                            VLLM_SERVER_DEV_MODE="1",
                        ),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
        for attempt in range(240):
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("Worker stopped during startup")
            if attempt % 10 == 0:
                print(
                    "Startup",
                    attempt,
                    [p.read_text(errors="replace")[-220:] for p in paths],
                    flush=True,
                )
            try:
                ready = await asyncio.gather(
                    *(client.get(url + "/health", timeout=2) for url in URL)
                )
                if all(r.is_success for r in ready):
                    caps = [capacity(p.read_text(errors="replace")) for p in paths]
                    print("Startup KV capacities", caps, flush=True)
                    return caps
            except httpx.HTTPError:
                pass
            await asyncio.sleep(3)
        raise TimeoutError("Worker startup timed out")

    async def snapshot(label):
        totals = []
        for w, url in enumerate(URL):
            raw = (await client.get(url + "/metrics")).raise_for_status().text
            (directory / f"{label}_{w}.prom").write_text(raw)
            totals.append(counters(raw))
        return totals

    async def calibration(w):
        probes = []
        for i in range(9):
            ids = [30000 + w * 10 + i] * 2496
            for warm in (False, True):
                t = time.perf_counter()
                first = []
                usage = await completion(
                    client,
                    w,
                    ids + ([500] * 208 if warm else []),
                    500,
                    lambda: first.append((time.perf_counter() - t) * 1000),
                    limit=2,
                )
                probes.append(dict(pair=i, warm=warm, ttft_ms=first[0], usage=usage))
        cold, hot = (
            [r["ttft_ms"] for r in probes if r["pair"] and r["warm"] == warm]
            for warm in [False, True]
        )
        return dict(
            raw=probes,
            cold=stats(cold),
            warm=stats(hot),
            pooled_snr=(mean(cold) - mean(hot))
            / math.sqrt((stdev(cold) ** 2 + stdev(hot) ** 2) / 2),
        )

    async with httpx.AsyncClient(timeout=150, trust_env=False) as client:
        try:
            caps = await start()
            probes = await asyncio.gather(*(calibration(w) for w in range(len(utilizations))))
            write("calibration.json", probes)
            if max(caps[:len(caps)//2]) >= min(caps[len(caps)//2:]) or min(caps) < 6144:
                raise RuntimeError(f"Unexpected startup capacities {caps}")
            for w, probe in enumerate(probes):
                for row in probe["raw"]:
                    details = row["usage"].get("prompt_tokens_details") or {}
                    if details.get("cached_tokens", 0) != (2496 if row["warm"] else 0):
                        raise RuntimeError(f"Calibration failed on worker {w}: {row}")
                print("Calibration", w, probe["cold"], probe["warm"], flush=True)

            async def run_one(name, workload, policy, batch):
                print("Starting", name, flush=True)
                resets = await asyncio.gather(*(reset_worker(client, w) for w in range(len(caps))))
                if not all(resets):
                    raise RuntimeError(f"Cache reset failed before {name}: {resets}")
                await asyncio.sleep(1.5)
                before = await snapshot(name + "_before")
                result, rows = await replay(client, policy, batch)
                diagnose(result, rows, caps)
                write(name + "_requests.json", rows)
                await asyncio.sleep(1.5)
                after = await snapshot(name + "_after")

                def delta(key):
                    return sum(
                        v - before[w].get(k, 0)
                        for w, a in enumerate(after)
                        for k, v in a.items()
                        if key in k
                    )

                hits, queries = delta("hits"), delta("queries")
                result.update(
                    preemptions=int(delta("num_preemptions")),
                    migrations=result["returns"] - result["same_worker_returns"],
                    before=before,
                    after=after,
                    cache_init="verified_reset",
                    workload=workload,
                    true_kv_capacity_tokens=caps,
                    prefix_hits=hits,
                    prefix_queries=queries,
                    prefix_hit_pct=100 * hits / queries if queries else None,
                    cold_start_hits=sum(
                        r["cached_tokens"] for r in rows if r["turn"] == 0
                    ),
                )
                if (
                    result["cold_start_hits"]
                    or not (0 <= hits <= queries and queries > 0)
                    or (workload == "main" and not hits)
                    or (workload == "control" and hits)
                    or any(
                        not all(
                            any(key in metric for metric in snapshot)
                            for key in ("hits", "queries", "num_preemptions")
                        )
                        for snapshot in before + after
                    )
                ):
                    raise RuntimeError(
                        f"Cold start or metric verification failed: {result}"
                    )
                return result

            yield run_one, probes
        finally:
            stop()


async def experiment(directory, *, utilizations=UTILIZATIONS, make_trace=trace,
                     policies=None, render=report):
    from fluxlease.policies import (
        JSQWorkPolicy,
        RayPrefixAffinityPolicy,
        StaticAffinityPolicy,
        WallClockLeasePolicy,
        FluxLeasePolicy,
    )

    def write(name, obj):
        (directory / name).write_text(json.dumps(obj, indent=2, allow_nan=False))

    async with workers(directory, utilizations) as (run_one, probes):
        sessions = make_trace()
        write("trace.json", sessions)
        results = []
        if policies is None:
            control = control_trace()
            write("control_trace.json", control)
            policies = [
                JSQWorkPolicy(2, SEED),
                StaticAffinityPolicy(2, SEED),
                RayPrefixAffinityPolicy(2, SEED, imbalance_threshold_ms=250.0),
                WallClockLeasePolicy(2, SEED),
                FluxLeasePolicy(2, SEED),
            ]
            jobs = [("main", p, sessions) for p in policies] + [
                ("control", cls(2, SEED), control) for cls in (JSQWorkPolicy, FluxLeasePolicy)
            ]
        else:
            jobs = [("main", p, sessions) for p in policies]
        for workload, policy, batch in jobs:
            name = ("" if workload == "main" else "control_") + policy.name
            result = await run_one(name, workload, policy, batch)
            print(json.dumps(result), flush=True)
            results.append(result)
            write("summary.json", results)
        (directory / "summary.md").write_text(render(results, probes))



@app.function(
    image=image,
    gpu="L4:2",
    timeout=3600,
    scaledown_window=2,
    max_containers=1,
    volumes={
        "/root/.cache/huggingface": modal.Volume.from_name(
            "locality-huggingface-cache"
        ),
        "/root/.cache/vllm": modal.Volume.from_name("locality-vllm-cache"),
    },
)
def run():
    return collect(experiment)


def collect(run_experiment):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        try:
            inventory = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
            )
            print(inventory, flush=True)
            (directory / "devices.txt").write_text(inventory)
            if len(set(line.split(",")[1] for line in inventory.splitlines())) != 2:
                raise RuntimeError("Expected two distinct GPUs")
            asyncio.run(run_experiment(directory))
        except Exception:
            traceback.print_exc()
            (directory / "error.txt").write_text(traceback.format_exc())
        return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}


@app.local_entrypoint()
def main():
    dest = ROOT / "results/modal_asymmetric" / time.strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    for source in [Path(__file__), ROOT / "scripts/modal_vllm_fluxlease_pilot.py",
                   ROOT / "src/fluxlease/policies.py"]:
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
