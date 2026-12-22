"""Single-container paired pilot. Run with modal run scripts/modal_vllm_fluxlease_pilot.py."""

import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess
import time
import traceback
from pathlib import Path
from statistics import mean, stdev

import modal

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-7B-Instruct"
URL = ["http://127.0.0.1:8000", "http://127.0.0.1:8001"]
SEED = 1234
OUTPUT = 48
app = modal.App("fluxlease-v2-l4-pilot")
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.21.0",
        "fastapi>=0.121.0,<0.130",
        "starlette>=0.49.1,<1.0",
        "prometheus-fastapi-instrumentator>=7.1.0,<8.0",
        "typer>=0.12",
        "rich>=13.7",
        "pydantic>=2.7",
        "pydantic-settings>=2.3",
        "pyyaml>=6.0",
        "matplotlib>=3.8",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
            "PYTHONPATH": "/root/fluxlease/src",
        }
    )
    .add_local_dir(
        ROOT / "src" / "fluxlease",
        remote_path="/root/fluxlease/src/fluxlease",
        ignore=["__pycache__", "*.pyc"],
    )
)


def trace():
    rng = random.Random(SEED)
    sessions = []
    for sid in range(48):
        phase = rng.choices(range(6), weights=[1, 6] * 3)[0]
        start = (phase + rng.random()) * 11000
        base = rng.randrange(128, 185) * 16
        turns = 12 if sid < 8 else 4
        pauses = [rng.lognormvariate(math.log(1150), 1.05) for _ in range(turns - 1)]
        tokens = [rng.randrange(1000, 25000) for _ in range(base)]
        for turn in range(turns - 1):
            tokens.extend([decode_id(sid, turn)] * OUTPUT)
            tokens.extend(rng.randrange(1000, 25000) for _ in range(208))
        sessions.append(
            dict(sid=sid, start=start, base=base, pauses=pauses, tokens=tokens)
        )
    return sessions


def decode_id(sid, turn):
    # A singleton logit mask makes the generated history identical even when
    # different batch shapes would break ties differently in greedy decoding.
    return 500 + sid * 12 + turn


def capacity(log):
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    tokens = re.search(r"GPU KV cache size:\s*([\d,]+) tokens", clean, re.I)
    blocks = re.search(r"# GPU blocks:\s*([\d,]+)", clean, re.I)

    def parse(m):
        return int(m[1].replace(",", ""))

    if tokens:
        return parse(tokens)
    if blocks:
        return 16 * parse(blocks)
    raise ValueError("No GPU KV size in startup log")


def counters(raw):
    totals = {}
    for line in raw.splitlines():
        match = re.match(
            r"^(vllm:(?:prefix_cache_(?:queries|hits)|num_preemptions)(?:_total)?)(?:\{.*?\})?\s+([\d.eE+\-]+)",
            line,
        )
        if match:
            totals[match[1]] = totals.get(match[1], 0) + float(match[2])
    return totals


async def completion(client, w, ids, forced, first, limit=OUTPUT):
    body = dict(
        model=MODEL,
        prompt=ids,
        temperature=0.0,
        max_tokens=limit,
        ignore_eos=True,
        allowed_token_ids=[forced],
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=True,
    )
    output = []
    usage = None
    async with client.stream("POST", URL[w] + "/v1/completions", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError((await response.aread()).decode()[:1600])
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            if line[5:].strip() == "[DONE]":
                break
            msg = json.loads(line[5:])
            if "error" in msg:
                raise RuntimeError(msg["error"])
            for choice in msg.get("choices", []):
                new = choice.get("token_ids") or []
                if new and not output:
                    first()
                output.extend(new)
            usage = msg.get("usage") or usage
    if (
        output != [forced] * limit
        or not usage
        or usage["completion_tokens"] != limit
        or usage["prompt_tokens"] != len(ids)
    ):
        raise ValueError(f"Trace mismatch: {usage}, generated {len(output)}")
    return usage


def stats(values):
    import numpy as np

    return dict(
        mean=mean(values),
        **{f"p{q}": float(np.percentile(values, q)) for q in [50, 95, 99]},
    )


async def replay(client, policy, sessions):
    from fluxlease.policies import RequestMeta, FluxLeasePolicy

    rows, spans = [], []
    flux = isinstance(policy, FluxLeasePolicy)
    epoch = time.perf_counter()

    def now():
        return 1000 * (time.perf_counter() - epoch)

    async def session(s):
        await asyncio.sleep(max(0, s["start"] - now()) / 1000)
        sid = s["sid"]
        start = now()
        for turn in range(len(s["pauses"]) + 1):
            rid = sid * 12 + turn
            ids = s["tokens"][: s["base"] + turn * 256]
            arrival = now()
            meta = RequestMeta(
                rid, sid, sid, len(ids), len(ids) - 208 if turn else 0, OUTPUT, arrival
            )
            lease = policy.last.get((sid, sid))
            dist = policy.distance(lease.worker, (sid, sid)) if flux and lease else None
            w = policy.route(meta)
            pending = policy.pending[rid]
            row = dict(
                id=rid,
                sid=sid,
                turn=turn,
                worker=w,
                arrival_ms=arrival,
                prompt_tokens=len(ids),
                reusable=meta.estimated_reusable_prefix_tokens,
                previous_worker=lease.worker if lease else None,
                estimated_wait=pending.wait,
                queued=pending.queued_at_arrival,
                active=pending.active_at_start,
                stack_dist=dist if dist is not None and math.isfinite(dist) else None,
                fluxlease_C_hat=policy.C_hat.copy() if flux else None,
            )

            def first():
                row["ttft_ms"] = now() - arrival
                policy.on_first_token(rid, row["ttft_ms"])
                row.update(
                    prefill_overlapped=pending.prefill_overlapped,
                    fluxlease_posterior_hit=pending.posterior,
                    censored=pending.censored,
                )

            usage = await completion(client, w, ids, decode_id(sid, turn), first)
            finish = now()
            policy.gateway_ms = finish
            # vLLM 0.21 omits prompt details on zero hits. The calibrated
            # benchmark checks this convention with hot and cold probes.
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            if flux and policy.feedback_mode == "api_usage":
                policy.on_request_finish(rid, OUTPUT, cached_tokens=cached)
                row["fluxlease_posterior_hit"] = pending.posterior
            else:
                policy.on_request_finish(rid, OUTPUT)
            row.update(
                e2e_ms=finish - arrival,
                decode_duration_ms=max(0.0, finish - arrival - row["ttft_ms"]),
                session_elapsed_ms=finish - start,
                usage=usage,
                cached_tokens=cached,
            )
            rows.append(row)
            if turn < len(s["pauses"]):
                await asyncio.sleep(s["pauses"][turn] / 1000)
        spans.append(finish - start)

    await asyncio.gather(*(session(s) for s in sessions))
    if len(rows) != sum(1 + len(s["pauses"]) for s in sessions) or policy.pending:
        raise RuntimeError("Incomplete replay")
    result = dict(
        policy=policy.name,
        requests=len(rows),
        elapsed_ms=now(),
        ttft_ms=stats([r["ttft_ms"] for r in rows]),
        e2e_ms=stats([r["e2e_ms"] for r in rows]),
        makespan_ms=stats(spans),
        worker_counts=[sum(r["worker"] == w for r in rows) for w in range(policy.k)],
    )
    if flux:
        result.update(
            C_hat=policy.C_hat,
            decode_ms_per_req=policy.decode_ms_per_req,
            updates=policy.updates,
            shocks=policy.shocks,
            skipped=policy.skipped,
            censored=policy.censored_confounded,
            models=[
                dict(coefs=m.coef.tolist(), sigma=math.sqrt(m.var), samples=m.samples)
                for m in policy.models
            ],
        )
    return result, rows


def evaluate(result, rows, caps):
    """Offline diagnostics only. Capacity never enters a policy callback."""
    for row in rows:
        row["true_kv_capacity_tokens"] = caps[row["worker"]]
    if "C_hat" not in result:
        return
    result["final_error_pct"] = [
        100 * abs(est / cap - 1) for est, cap in zip(result["C_hat"], caps, strict=True)
    ]
    result["capacity_mae_pct"] = 100 * mean(
        abs(est / cap - 1)
        for row in rows
        for est, cap in zip(row["fluxlease_C_hat"], caps, strict=True)
    )
    # Match the binary midpoint hypothesis used by the TTFT classifier.
    returns = [r for r in rows if r["turn"] and r["previous_worker"] == r["worker"]]
    labeled = [r for r in returns if r["fluxlease_posterior_hit"] is not None]
    predicted = {r["id"] for r in labeled if r["fluxlease_posterior_hit"] >= 0.5}
    hits = {r["id"] for r in labeled if 2 * r["cached_tokens"] >= r["reusable"]}
    tp = len(predicted & hits)
    result["detector"] = dict(
        same_worker=len(returns),
        usable=len(labeled),
        true_positive=tp,
        predicted_hits=len(predicted),
        actual_hits=len(hits),
        precision=tp / len(predicted) if predicted else None,
        recall=tp / len(hits) if hits else None,
    )


def report(results, probes):
    lines = [
        "# FluxLease on two Modal L4s",
        "",
        "One seeded trace of 48 sessions and 256 requests per policy. Each latency cell gives mean / p50 / p95 / p99 in ms. Prefix hit rate uses summed Prometheus counter changes across both workers.",
        "",
        "| Policy | TTFT | E2E | Session makespan | Prefix hit | Requests W0 / W1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        values = [
            " / ".join(f"{row[field][q]:.1f}" for q in ("mean", "p50", "p95", "p99"))
            for field in ("ttft_ms", "e2e_ms", "makespan_ms")
        ]
        lines.append(
            f"| {row['policy']} | "
            + " | ".join(values)
            + f" | {row['prefix_hit_pct']:.2f}% | {row['worker_counts'][0]} / {row['worker_counts'][1]} |"
        )
    flux = next(r for r in results if r["policy"] in ("fluxlease", "fluxlease_ttft"))
    lines += [
        "",
        "| GPU | Cold TTFT | Warm TTFT | Pooled SNR | True tokens | Final estimate | Final error | Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, probe in enumerate(probes):
        lines.append(
            f"| {i} | {probe['cold']['mean']:.1f} | {probe['warm']['mean']:.1f} | {probe['pooled_snr']:.2f} | {flux['true_kv_capacity_tokens'][i]} | {flux['C_hat'][i]:.0f} | {flux['final_error_pct'][i]:.2f}% | {flux['updates'][i]} |"
        )
    d = flux["detector"]

    def pct(v):
        return f"{100 * v:.1f}%" if v is not None else "undefined"

    lines += [
        "",
        f"Capacity MAE across all dispatches and workers was {flux['capacity_mae_pct']:.2f}%. The detector labeled {d['usable']} of {d['same_worker']} same-worker returns. On labeled returns, precision was {pct(d['precision'])} and recall was {pct(d['recall'])} for at least half the reusable prefix cached.",
        "",
        f"FluxLease censored {sum(flux['censored'])} confounded observations and skipped {sum(flux['skipped'])} at the prefix length or SNR check. The detector scored {d['true_positive']} true positives, {d['predicted_hits']} predicted hits and {d['actual_hits']} actual hits on labeled returns.",
        "",
        "SNR uses eight isolated cold/warm pairs per worker after warmup. Their mean difference is divided by the pooled sample standard deviation. The pilot uses synthetic token IDs and singleton constrained generation to keep 48-token continuations identical. The fixed policy order and single seed limit causal inference. Session times include tool pauses.",
        "",
    ]
    return "\n".join(lines)


async def reset_worker(client, w):
    # Verify the endpoint actually invalidates a previously hot sentinel. Flush
    # again to remove the verification request before taking counter snapshots.
    import httpx

    async def probe():
        usage = await completion(
            client, w, [31000 + w] * 512, 500, lambda: None, limit=2
        )
        return (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    try:
        await probe()
        if not await probe():
            return False
        url = URL[w] + "/reset_prefix_cache"
        if not (await client.post(url)).is_success or await probe():
            return False
        return (await client.post(url)).is_success
    except httpx.HTTPError:
        return False


async def experiment(directory):
    import httpx
    from fluxlease.policies import (
        JSQWorkPolicy,
        StaticAffinityPolicy,
        WallClockLeasePolicy,
        FluxLeasePolicy,
    )

    def write(name, obj):
        (directory / name).write_text(json.dumps(obj, indent=2, allow_nan=False))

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
        for w in range(2):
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
                "8192",
                "--gpu-memory-utilization",
                "0.80",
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
            probes = await asyncio.gather(*(calibration(w) for w in range(2)))
            write("calibration.json", probes)
            sessions = trace()
            write("trace.json", sessions)
            results = []
            for cls in [
                JSQWorkPolicy,
                StaticAffinityPolicy,
                WallClockLeasePolicy,
                FluxLeasePolicy,
            ]:
                policy = cls(2, SEED)
                name = policy.name
                print("Starting", name, flush=True)
                resets = await asyncio.gather(
                    *(reset_worker(client, w) for w in range(2))
                )
                mode = "reset"
                if not all(resets):
                    stop()
                    caps = await start()
                    mode = "restart"
                await asyncio.sleep(1.5)
                before = await snapshot(name + "_before")
                result, rows = await replay(client, policy, sessions)
                evaluate(result, rows, caps)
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
                    before=before,
                    after=after,
                    cache_init=mode,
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
                    or not (0 < hits <= queries)
                    or any(
                        not all(
                            any(key in metric for metric in snapshot)
                            for key in ("hits", "queries")
                        )
                        for snapshot in before + after
                    )
                ):
                    raise RuntimeError(
                        f"Cold start or metric verification failed: {result}"
                    )
                print(json.dumps(result), flush=True)
                results.append(result)
                write("summary.json", results)
            (directory / "summary.md").write_text(report(results, probes))
        finally:
            stop()


@app.function(
    image=image,
    gpu="L4:2",
    timeout=1800,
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
            asyncio.run(experiment(directory))
        except Exception:
            traceback.print_exc()
            (directory / "error.txt").write_text(traceback.format_exc())
        return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file()}


@app.local_entrypoint()
def main():
    gates = json.loads((ROOT / "results/week1_v2_falsification.json").read_text())[
        "gates"
    ]
    if len(gates) != 4 or any(g[1] != "Pass" for g in gates):
        raise RuntimeError("Week 1 v2 gate failure")
    dest = ROOT / "results/modal_pilot" / time.strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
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
