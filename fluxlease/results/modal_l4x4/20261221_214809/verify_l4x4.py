"""modal run scripts/verify_l4x4.py --run-id YYYYMMDD_HHMMSS"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("fluxlease-offline-verification")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==2.2.6", "pytest==8.4.2")
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
)


def check(directory, partial):
    # Use the source archived with the actual run, including the policy implementation.
    sys.path.insert(0, str(directory))
    import modal_vllm_fluxlease_l4x4 as bench
    from modal_vllm_fluxlease_pilot import capacity
    from verify_calibrated import verify_gateway, verify_metrics
    import pytest

    def load(name):
        return json.loads((directory / name).read_text())

    summary = load("summary.json")
    results = summary["runs"]
    hardware = (directory / "devices.txt").read_text().splitlines()
    assert len(hardware) == len({r.split(",")[1] for r in hardware}) == 4
    assert all("NVIDIA L4" in r for r in hardware)
    caps = [capacity((directory / f"worker_{w}_1.log").read_text()) for w in range(4)]
    assert caps == summary["capacities"] and max(caps[:2]) < min(caps[2:])
    print("Startup capacities", caps)
    calibration = load("calibration.json")
    assert len(calibration) == 4
    for w, p in enumerate(calibration):
        assert len(p["raw"]) == 18
        for row in p["raw"]:
            usage = row["usage"].get("prompt_tokens_details") or {}
            assert usage.get("cached_tokens", 0) == (2496 if row["warm"] else 0)
        print(w, p["cold"]["mean"], p["warm"]["mean"], p["pooled_snr"])
    retry = summary.get("control_retry")
    if retry:
        assert (
            retry["devices"]
            == (directory / "retry_devices.txt").read_text().splitlines()
        )
        assert len({x.split(",")[1] for x in retry["devices"] if "NVIDIA L4" in x}) == 4
        assert retry["capacities"] == [
            capacity((directory / f"retry_worker_{w}_1.log").read_text())
            for w in range(4)
        ]
        assert retry["calibration"] == load("retry_calibration.json")
        for probe in retry["calibration"]:
            assert len(probe["raw"]) == 18
            for row in probe["raw"]:
                details = row["usage"].get("prompt_tokens_details") or {}
                assert details.get("cached_tokens", 0) == (2496 if row["warm"] else 0)
        import retry_modal_vllm_fluxlease_l4x4 as control_bench
    else:
        control_bench = bench
    jobs = [(s, n, "main") for s in bench.SEEDS for n in bench.order(s)] + [
        (1001, n, "control") for n in bench.CONTROL
    ]
    assert len(results) == len(jobs) or partial and 0 < len(results) < len(jobs)
    assert summary["aggregate"] == bench.aggregate(results)
    traces = {}
    count = 0
    for r, (seed, name, workload) in zip(results, jobs):
        assert (r["seed"], r["policy"], r["workload"]) == (seed, name, workload)
        assert r["true_kv_capacity_tokens"] == (
            retry["capacities"] if retry and workload == "control" else caps
        )
        prefix = f"{workload}_{seed}"
        if prefix not in traces:
            trace = load(prefix + "_trace.json")
            expected = (
                control_bench.trace(seed, True)
                if workload == "control"
                else bench.trace(seed)
            )
            assert trace == expected
            assert (
                len(trace) == 96 and len({tuple(s["tokens"][:16]) for s in trace}) == 96
            )
            assert all(
                s["base"] + 256 * len(s["pauses"]) == len(s["tokens"]) <= 6144 - 48
                for s in trace
            )
            traces[prefix] = trace
        assert r["label"] == prefix + "_" + name
        rows = load(r["label"] + "_requests.json")
        assert len(rows) == (512 if workload == "main" else 96)
        verify_metrics(directory, r, rows, traces[prefix])
        policy = bench.policy_for(name, seed)
        verify_gateway(policy, rows, r)
        if "decode_ms_per_req" in r:
            assert policy.decode_ms_per_req == pytest.approx(r["decode_ms_per_req"])
        if workload == "control":
            assert r["usage_hits"] == r["prefix_hits"] == 0
        count += len(rows)
    return {
        "runs": len(results),
        "requests": count,
        "events": 3 * count,
        "complete": len(results) == 21,
        "capacities": caps,
        "status": "passed",
    }


@app.function(image=image, cpu=16, memory=8192, timeout=1800)
def verify(files, partial):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name, b in files.items():
            (directory / name).write_bytes(b)
        source = directory / "fluxlease"
        source.mkdir()
        (source / "__init__.py").touch()
        (directory / "policies.py").rename(source / "policies.py")
        stream = io.StringIO()
        with redirect_stdout(stream):
            report = check(directory, partial)
        return report, stream.getvalue()


@app.local_entrypoint()
def main(run_id: str, partial: bool = False):
    dest = ROOT / "results/modal_l4x4" / run_id
    for name in (
        "verify_calibrated.py",
        "verify_l4x4.py",
        "modal_vllm_fluxlease_calibrated.py",
    ):
        (dest / name).write_bytes((ROOT / "scripts" / name).read_bytes())
    files = {
        p.name: p.read_bytes()
        for p in dest.iterdir()
        if p.suffix in (".py", ".json", ".prom", ".log", ".txt")
    }
    report, log = verify.remote(files, partial)
    print(report)
    prefix = "partial_verification" if partial else "verification"
    (dest / (prefix + ".json")).write_text(json.dumps(report, indent=2))
    (dest / (prefix + ".log")).write_text(log)
    if not partial:
        finalize(dest, report)


def finalize(dest, report):
    path = dest / "summary.json"
    summary = json.loads(path.read_text())
    assert summary["complete"] and report["complete"]
    main = [r for r in summary["runs"] if r["workload"] == "main"]
    by_policy = summary["aggregate"]
    summary["verification"] = report
    summary["calibration"] = json.loads((dest / "calibration.json").read_text())
    summary["devices"] = (dest / "devices.txt").read_text().splitlines()
    lines = [
        "## Verification and interpretation",
        "",
        f"Offline replay checked {report['events']:,} events in {report['requests']:,} requests, "
        "including routing, completion-only API updates, latency summaries and raw Prometheus counters. "
        "All four servers passed a hot-sentinel reset before each run. "
        "The client checked 48 forced token IDs and final usage for every measured completion.",
        "",
        "The same four L4s served all 18 main runs of Qwen/Qwen2.5-7B-Instruct. Main runs used 96 sessions "
        "and 512 requests each. All policies saw the same session starts, tokens and pauses within a seed. "
        "Later turns depended on completion times. Each policy occupied an early, a middle and a late position "
        "once. Three seeds cannot rule out carryover or hardware effects. The single-turn control used "
        "96 unique prompts at 300 ms spacing on seed 1001. One run cannot establish equivalence.",
        "",
        "The headline hit rate divides total cached tokens by prompt tokens reported at completion. "
        "Prometheus counts lookups with a different denominator. The p99 column averages within-run p99s. "
        "Final MAPE averages the four workers’ final absolute percentage errors. Dispatch MAPE includes cold start. "
        "A small final error alone cannot establish accurate learning on every worker.",
        "",
        "|Worker|KV tokens|Cold TTFT|Warm TTFT|Pooled SNR|",
        "|---|---:|---:|---:|---:|",
    ]
    for w, (c, probe) in enumerate(
        zip(summary["capacities"], summary["calibration"], strict=True)
    ):
        lines.append(
            f"|{w}|{c}|{probe['cold']['mean']:.2f}|{probe['warm']['mean']:.2f}|{probe['pooled_snr']:.2f}|"
        )
    lines += [
        "",
        "## Paired latency changes",
        "",
        "Changes compare the three-seed averages. Negative values indicate lower latency.",
        "",
        "|Policy|Reference|Mean TTFT %|p99 TTFT %|E2E %|Session span %|",
        "|---|---|---:|---:|---:|---:|",
    ]
    changes = {}
    for name in ("fluxlease_ttft", "fluxlease_api"):
        changes[name] = {}
        for ref in ("ray_prefix_affinity", "static_affinity", "jsq_work"):
            metrics = {
                k: 100 * (by_policy[name][k]["mean"] / by_policy[ref][k]["mean"] - 1)
                for k in ("ttft_ms", "p99_ttft_ms", "e2e_ms", "makespan_ms")
            }
            changes[name][ref] = metrics
            lines.append(
                f"|{name}|{ref}|"
                + "|".join(f"{v:+.2f}" for v in metrics.values())
                + "|"
            )
    summary["changes_pct"] = changes
    lines += [
        "",
        "## Feedback coverage",
        "",
        "A miss means less than half the reusable prefix survived. The TTFT classifier may censor misses. "
        "The API policy takes labels directly from completed usage, so its agreement with those labels is circular.",
        "",
        "|Seed|Policy|Same-worker returns|Labeled|Same-worker misses|Labeled misses|Final estimates W0 / W1 / W2 / W3|",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in main:
        if "detector" in r:
            d = r["detector"]
            lines.append(
                f"|{r['seed']}|{r['policy']}|{r['same_worker_returns']}|{d['usable']}|"
                f"{r['same_worker_misses']}|{d['usable'] - d['actual_hits']}|"
                + " / ".join(f"{x:.0f}" for x in r["C_hat"])
                + "|"
            )
    lines += [
        "",
        "## Individual runs",
        "",
        "|Seed|Policy|Mean TTFT|p99 TTFT|E2E|Session span|Usage %|Prometheus %|Preemptions|Migrations|Elapsed s|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in main:
        lines.append(
            f"|{r['seed']}|{r['policy']}|{r['ttft_ms']['mean']:.2f}|{r['ttft_ms']['p99']:.2f}|"
            f"{r['e2e_ms']['mean']:.2f}|{r['makespan_ms']['mean']:.2f}|{r['usage_hit_pct']:.2f}|"
            f"{r['prefix_hit_pct']:.2f}|{r['preemptions']}|{r['migrations']}|{r['elapsed_ms'] / 1000:.1f}|"
        )
    if "control_retry" in summary:
        retry = summary["control_retry"]
        lines += [
            "",
            "## Control rerun",
            "",
            retry["reason"],
            "The initial attempt remains in `excluded_control_attempt/`. "
            "The replacement measurements share a fresh set of four warm L4s with startup capacities "
            f"{retry['capacities']}. They support within-control comparisons only. "
            "Their inventory, probes, server logs and harness have the `retry_` prefix.",
        ]
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    md = dest / "summary.md"
    md.write_text(
        md.read_text().split("## Verification and interpretation")[0].rstrip()
        + "\n\n"
        + "\n".join(lines)
        + "\n"
    )
