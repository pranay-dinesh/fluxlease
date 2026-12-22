"""CALIBRATED_RUN=results/modal_calibrated/<timestamp> pytest -qs scripts/verify_calibrated.py"""

from collections import Counter
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal_vllm_fluxlease_calibrated as benchmark  # noqa: E402
from fluxlease.policies import FluxLeasePolicy, RequestMeta  # noqa: E402


def verify_metrics(directory, result, rows, trace):
    name = result.get("label", result["policy"])
    k = len(result["true_kv_capacity_tokens"])
    total = sum(1 + len(s["pauses"]) for s in trace)
    assert result["cache_init"] == "verified_reset"
    assert len(rows) == result["requests"] == total
    assert {row["id"] for row in rows} == {
        s["sid"] * 12 + i for s in trace for i in range(len(s["pauses"]) + 1)
    }
    assert result["worker_counts"] == [sum(x["worker"] == w for x in rows) for w in range(k)]
    spans = []
    prev = {}
    for row in sorted(rows, key=lambda x: x["arrival_ms"]):
        sid, turn = row["sid"], row["turn"]
        s = trace[sid]
        assert row["id"] == 12 * sid + turn
        usage = row["usage"]
        assert 0 < row["ttft_ms"] <= row["e2e_ms"] and usage["completion_tokens"] == 48
        assert usage["prompt_tokens"] == row["prompt_tokens"] == s["base"] + 256 * turn
        assert row["cached_tokens"] == (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert 0 <= row["cached_tokens"] <= row["reusable"]
        if turn:
            prior = prev[sid]
            assert row["previous_worker"] == prior["worker"]
            assert row["reusable"] == prior["prompt_tokens"] + 48
            assert row["arrival_ms"] + 1 >= prior["arrival_ms"] + prior["e2e_ms"] + s["pauses"][turn-1]
        else:
            assert row["reusable"] == 0 and row["previous_worker"] is None
            assert row["arrival_ms"] + 1 >= s["start"]
        prev[sid] = row
        if turn == len(s["pauses"]):
            spans.append(row["session_elapsed_ms"])
    assert len(spans) == len(trace)
    for metric in ("ttft_ms", "e2e_ms", "makespan_ms"):
        a = spans if metric == "makespan_ms" else [x[metric] for x in rows]
        assert [mean(a), *np.percentile(a, [50, 95, 99])] == pytest.approx(
            [result[metric][q] for q in ("mean", "p50", "p95", "p99")]
        )
    assert result["usage_hits"] == sum(x["cached_tokens"] for x in rows)
    assert result["usage_queries"] == sum(x["prompt_tokens"] for x in rows)
    assert result["usage_hit_pct"] == pytest.approx(100 * result["usage_hits"] / result["usage_queries"])
    same = [r for r in rows if r["previous_worker"] == r["worker"]]
    assert result["same_worker_returns"] == len(same)
    assert result["returns"] == total-len(trace) and result["migrations"] == total-len(trace)-len(same)
    assert result["same_worker_misses"] == sum(2*r["cached_tokens"] < r["reusable"] for r in same)
    assert result["misses"] == sum(2*r["cached_tokens"] < r["reusable"] for r in rows)
    delta = Counter()
    for w in range(k):
        for sign, stage in ((-1, "before"), (1, "after")):
            raw = (directory / f"{name}_{stage}_{w}.prom").read_text()
            snapshot = {}
            for line in raw.splitlines():
                if line.startswith(("vllm:prefix_cache_hits_total{", "vllm:prefix_cache_queries_total{",
                                    "vllm:num_preemptions_total{")):
                    key = line.split("{")[0]
                    snapshot[key] = float(line.split()[-1])
                    delta[key] += sign * snapshot[key]
            assert len(snapshot) == 3 and snapshot == result[stage][w]
    assert result["prefix_hits"] == delta["vllm:prefix_cache_hits_total"]
    assert result["prefix_queries"] == delta["vllm:prefix_cache_queries_total"]
    assert result["preemptions"] == delta["vllm:num_preemptions_total"]
    assert result["prefix_hit_pct"] == pytest.approx(100 * result["prefix_hits"] / result["prefix_queries"])
    print(name, "migrations", result["migrations"], "preemptions", result["preemptions"],
          "same-worker misses", result["same_worker_misses_by_worker"],
          "usage minus Prometheus hit tokens", result["usage_hits"] - result["prefix_hits"])


def verify_gateway(policy, rows, result):
    flux = isinstance(policy, FluxLeasePolicy)
    api = flux and policy.feedback_mode == "api_usage"
    events = []
    for r in rows:
        for kind, offset in enumerate((0, r["ttft_ms"], r["e2e_ms"])):
            events.append((r["arrival_ms"] + offset, kind, r["id"], r))
    matrix, reasons = Counter(), Counter()
    for t, kind, rid, r in sorted(events):
        w, sid = r["worker"], r["sid"]
        if kind == 0:
            m = RequestMeta(rid, sid, sid, r["prompt_tokens"], r["reusable"], 48, t)
            assert policy.route(m) == w
            q = policy.pending[rid]
            assert (q.queued_at_arrival, q.active_at_start) == (r["queued"], r["active"])
            if flux:
                assert policy.C_hat == pytest.approx(r["fluxlease_C_hat"])
                assert (q.age is not None) == (r["previous_worker"] == w)
                if q.age is not None:
                    assert q.age == r["stack_dist"]
        elif kind == 1:
            policy.on_first_token(rid, r["ttft_ms"])
            q = policy.pending[rid]
            assert q.censored == r["censored"]
            assert q.prefill_overlapped == r["prefill_overlapped"]
            if api:
                assert not q.censored and q.posterior is None
            if q.censored:
                model = policy.models[w]
                cold = model.predict(q.meta.prompt_tokens, q.active_at_start)
                if q.prefill_overlapped:
                    reasons["overlap"] += 1
                elif model.samples and q.active_at_start > model.max_active:
                    reasons["decode_extrapolation"] += 1
                elif r["ttft_ms"] > cold + 3 * model.var**0.5:
                    reasons["long_ttft"] += 1
                else:
                    assert max(q.reserved_at_arrival, policy.in_flight_kv_tokens[w]) > 0.85 * policy.C_hat[w]
                    reasons["pressure"] += 1
        else:
            q = policy.pending[rid]
            policy.gateway_ms = t
            if api:
                policy.on_request_finish(rid, 48, cached_tokens=r["cached_tokens"])
                assert q.hit == r["cached_tokens"]
            else:
                policy.on_request_finish(rid, 48)
            if q.posterior is None:
                assert r["fluxlease_posterior_hit"] is None
                continue
            assert q.posterior == pytest.approx(r["fluxlease_posterior_hit"])
            actual = r["cached_tokens"] * 2 >= r["reusable"]
            predicted = q.posterior >= 0.5
            matrix[("true_" if actual == predicted else "false_") +
                   ("positive" if predicted else "negative")] += 1
    assert not policy.pending and not any(policy.active_requests + policy.in_flight_kv_tokens)
    assert policy.outstanding == pytest.approx([0] * policy.k, abs=1e-7)
    if not flux:
        return
    assert not any(policy.active_prefills)
    assert policy.C_hat == pytest.approx(result["C_hat"])
    assert policy.updates == result["updates"]
    assert policy.censored_confounded == result["censored"]
    assert sum(reasons.values()) == sum(result["censored"])
    assert sum(matrix.values()) == sum(policy.updates) == result["detector"]["usable"]
    assert result["final_mae_pct"] == pytest.approx(
        mean(100 * abs(a/b-1) for a, b in zip(policy.C_hat, result["true_kv_capacity_tokens"]))
    )
    for field in ("true_positive", "false_positive", "false_negative", "true_negative"):
        assert matrix[field] == result["detector"][field]
    if api:
        assert sum(policy.updates) == result["same_worker_returns"]
        assert not (matrix["false_positive"] or matrix["false_negative"])
    print(policy.name, "censor reasons", dict(reasons), "label counts", dict(matrix))
    for w in range(policy.k):
        same = [r for r in rows if r["worker"] == r["previous_worker"] == w]
        print("W", w, "returns", len(same), "overlaps", sum(r["prefill_overlapped"] for r in same),
              "accepted misses", sum(r["fluxlease_posterior_hit"] is not None and
                                     2*r["cached_tokens"] < r["reusable"] for r in same),
              "max distance", max((r["stack_dist"] for r in same), default=None))


def test_saved_run():
    directory = Path(os.environ["CALIBRATED_RUN"])

    def load(name):
        return json.loads((directory / name).read_text())

    caps = []
    probes = load("calibration.json")
    for w, probe in enumerate(probes):
        log = (directory / f"worker_{w}_1.log").read_text()
        match = re.search(r"GPU KV cache size:\s*([\d,]+) tokens", log)
        caps.append(int(match[1].replace(",", "")))
        assert len(probe["raw"]) == 18
        for sample in probe["raw"]:
            details = sample["usage"].get("prompt_tokens_details") or {}
            assert details.get("cached_tokens", 0) == (2496 if sample["warm"] else 0)
    assert len(caps) == 2 and caps[0] < caps[1]
    print("KV startup", caps, "ratio", caps[1] / caps[0])
    trace = load("trace.json")
    assert trace == benchmark.trace()
    print("Session starts per phase", [sum(int(s["start"]//14000) == i for s in trace) for i in range(6)])
    results = load("summary.json")
    assert len(results) == 6
    for r, policy in zip(results, benchmark.policies(), strict=True):
        assert r["policy"] == policy.name and r["true_kv_capacity_tokens"] == caps
        rows = load(policy.name + "_requests.json")
        verify_metrics(directory, r, rows, trace)
        verify_gateway(policy, rows, r)
    assert (directory / "summary.md").read_text().startswith(benchmark.report(results, probes))


class FixedRoutes(FluxLeasePolicy):
    """Apply each feedback mode to the very same observed events and workers."""

    def choose(self, m, work, best, lease):
        w = self.recorded_worker
        if not lease or lease.worker != w:
            return w, 0, None
        age = self.distance(w, (m.session_id, m.prefix_id))
        return w, m.estimated_reusable_prefix_tokens * self.survival(w, age), age


def test_paired_observability():
    directory = Path(os.environ["CALIBRATED_RUN"])
    results = json.loads((directory / "summary.json").read_text())
    for result in results[-2:]:
        name = result["policy"]
        rows = json.loads((directory / f"{name}_requests.json").read_text())
        events = sorted(
            (r["arrival_ms"] + offset, kind, r["id"], r)
            for r in rows for kind, offset in enumerate((0, r["ttft_ms"], r["e2e_ms"]))
        )
        for mode in ("ttft", "api_usage"):
            policy = FixedRoutes(2, benchmark.SEED, feedback_mode=mode)
            policy.stateless = None
            for t, kind, rid, r in events:
                sid = r["sid"]
                if kind == 0:
                    policy.recorded_worker = r["worker"]
                    policy.route(RequestMeta(rid, sid, sid, r["prompt_tokens"], r["reusable"], 48, t))
                    if policy.name == name:
                        assert policy.C_hat == pytest.approx(r["fluxlease_C_hat"])
                elif kind == 1:
                    policy.on_first_token(rid, r["ttft_ms"])
                else:
                    policy.gateway_ms = t
                    if mode == "api_usage":
                        policy.on_request_finish(rid, 48, r["cached_tokens"])
                    else:
                        policy.on_request_finish(rid, 48)
            assert not policy.pending
            if policy.name == name:
                assert policy.C_hat == pytest.approx(result["C_hat"])
                assert policy.updates == result["updates"]
            if mode == "api_usage":
                assert sum(policy.updates) == result["same_worker_returns"]
            error = mean(100*abs(a/b-1) for a, b in zip(policy.C_hat, result["true_kv_capacity_tokens"]))
            print(f"Fixed {name} events, {mode} feedback, updates {policy.updates}, "
                  f"C_hat {policy.C_hat}, final error {error:.2f}%")
