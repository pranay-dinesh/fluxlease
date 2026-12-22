"""Offline audit. Run ASYMMETRIC_RUN=results/modal_asymmetric/<run> pytest -qs scripts/verify_asymmetric.py."""

import json
import os
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

from fluxlease.policies import FluxLeasePolicy, RequestMeta


def test_saved_run():
    directory = Path(os.environ["ASYMMETRIC_RUN"])

    def load(name):
        return json.loads((directory / name).read_text())

    caps = []
    for w, probe in enumerate(load("calibration.json")):
        log = (directory / f"worker_{w}_1.log").read_text()
        match = re.search(r"GPU KV cache size:\s*([\d,]+) tokens", log)
        caps.append(int(match[1].replace(",", "")))
        assert len(probe["raw"]) == 18
        for sample in probe["raw"]:
            details = sample["usage"].get("prompt_tokens_details") or {}
            assert details.get("cached_tokens", 0) == (2496 if sample["warm"] else 0)
    assert len(caps) == 2 and caps[0] < caps[1]
    results = load("summary.json")
    assert [r["requests"] for r in results] == [336] * 5 + [64] * 2
    for r in results:
        prefix = "control_" if r["workload"] == "control" else ""
        trace = load(prefix + "trace.json")
        name = prefix + r["policy"]
        rows = load(name + "_requests.json")
        assert len(rows) == r["requests"]
        assert r["true_kv_capacity_tokens"] == caps and r["cache_init"] == "verified_reset"
        assert {row["id"] for row in rows} == {
            s["sid"] * 12 + i for s in trace for i in range(len(s["pauses"]) + 1)
        }
        assert r["worker_counts"] == [sum(x["worker"] == w for x in rows) for w in range(2)]
        spans = []
        for row in rows:
            session = trace[row["sid"]]
            usage = row["usage"]
            assert 0 < row["ttft_ms"] <= row["e2e_ms"] and usage["completion_tokens"] == 48
            assert usage["prompt_tokens"] == row["prompt_tokens"] == session["base"] + 256 * row["turn"]
            assert row["cached_tokens"] == (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            assert row["turn"] or not row["cached_tokens"]
            if row["turn"] == len(session["pauses"]):
                spans.append(row["session_elapsed_ms"])
        assert len(spans) == 64
        for metric in ("ttft_ms", "e2e_ms", "makespan_ms"):
            a = spans if metric == "makespan_ms" else [x[metric] for x in rows]
            assert [mean(a), *np.percentile(a, [50, 95, 99])] == pytest.approx(
                [r[metric][q] for q in ("mean", "p50", "p95", "p99")]
            )
        assert r["usage_hit_pct"] == pytest.approx(
            100 * sum(x["cached_tokens"] for x in rows) / sum(x["prompt_tokens"] for x in rows)
        )
        delta = Counter()
        for w in range(2):
            for sign, stage in ((-1, "before"), (1, "after")):
                raw = (directory / f"{name}_{stage}_{w}.prom").read_text()
                for line in raw.splitlines():
                    if line.startswith(("vllm:prefix_cache_hits_total{", "vllm:prefix_cache_queries_total{",
                                        "vllm:num_preemptions_total{")):
                        delta[line.split("{")[0]] += sign * float(line.split()[-1])
        assert r["prefix_hits"] == delta["vllm:prefix_cache_hits_total"]
        assert r["prefix_queries"] == delta["vllm:prefix_cache_queries_total"]
        assert r["prefix_hit_pct"] == pytest.approx(100 * r["prefix_hits"] / r["prefix_queries"])
        print(name, "preemptions", delta["vllm:num_preemptions_total"],
              "misses", r["misses"], "same-worker", r["same_worker_misses_by_worker"])
        if r["policy"] in ("fluxlease", "fluxlease_ttft"):
            verify_gateway(rows, r)


def verify_gateway(rows, result):
    policy = FluxLeasePolicy(2, 1234)
    events = []
    matrix = Counter()
    reasons = Counter()
    excluded = Counter()
    for r in rows:
        for kind, offset in enumerate((0, r["ttft_ms"], r["e2e_ms"])):
            events.append((r["arrival_ms"] + offset, kind, r["id"], r))
    for t, kind, rid, r in sorted(events):
        w, sid = r["worker"], r["sid"]
        if kind == 0:
            m = RequestMeta(rid, sid, sid, r["prompt_tokens"], r["reusable"], 48, t)
            assert policy.route(m) == w
            assert policy.C_hat == pytest.approx(r["fluxlease_C_hat"])
        elif kind == 1:
            policy.on_first_token(rid, r["ttft_ms"])
            q = policy.pending[rid]
            assert q.censored == r["censored"]
            assert q.prefill_overlapped == r["prefill_overlapped"]
            if q.censored:
                model = policy.models[w]
                cold = model.predict(q.meta.prompt_tokens, q.active_at_start)
                if q.prefill_overlapped:
                    reasons["overlap"] += 1
                elif r["ttft_ms"] > cold + 3 * model.var**0.5:
                    reasons["long_ttft"] += 1
                elif max(q.reserved_at_arrival, policy.in_flight_kv_tokens[w]) > 0.85 * policy.C_hat[w]:
                    reasons["pressure"] += 1
                else:
                    assert q.active_at_start > model.max_active
                    reasons["extrapolation_only"] += 1
                    midpoint = cold - q.meta.estimated_reusable_prefix_tokens * model.beta / 2
                    actual = r["cached_tokens"] * 2 >= r["reusable"]
                    predicted = r["ttft_ms"] <= midpoint
                    excluded[("T" if actual == predicted else "F") + ("P" if predicted else "N")] += 1
            if q.posterior is None:
                assert r["fluxlease_posterior_hit"] is None
                continue
            assert q.posterior == pytest.approx(r["fluxlease_posterior_hit"])
            actual = r["cached_tokens"] * 2 >= r["reusable"]
            predicted = q.posterior >= 0.5
            matrix[("true_" if actual == predicted else "false_") +
                   ("positive" if predicted else "negative")] += 1
        else:
            policy.gateway_ms = t
            policy.on_request_finish(rid, 48)
    print("Censor reasons in priority order", reasons)
    print("Frozen-state predictions for extrapolation-only exclusions", excluded)
    assert not policy.pending and not any(policy.active_prefills)
    assert policy.C_hat == pytest.approx(result["C_hat"])
    assert policy.updates == result["updates"]
    assert policy.censored_confounded == result["censored"]
    for field in ("true_positive", "false_positive", "false_negative", "true_negative"):
        assert matrix[field] == result["detector"][field]
