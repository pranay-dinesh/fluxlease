"""Offline checks only. Mocked timings are never persisted as pilot results."""

import asyncio
import json
from pathlib import Path
import sys

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("modal")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import modal_vllm_fluxlease_pilot as pilot  # noqa: E402
from fluxlease.policies import (  # noqa: E402
    FluxLeasePolicy,
    JSQWorkPolicy,
    StaticAffinityPolicy,
    WallClockLeasePolicy,
)


def test_startup_capacity_and_prometheus():
    assert pilot.capacity("GPU KV cache size: 37,120 tokens") == 37120
    assert pilot.capacity("# GPU blocks: 2,320, # CPU blocks: 50") == 37120
    with pytest.raises(ValueError):
        pilot.capacity("Maximum concurrency: 12x")
    assert pilot.counters(
        '# HELP vllm:prefix_cache_hits_total hits\nvllm:prefix_cache_hits_total{engine="0"} 4e3\nvllm:prefix_cache_queries{engine="0"} 8000.0\nother 15'
    ) == {"vllm:prefix_cache_hits_total": 4000, "vllm:prefix_cache_queries": 8000}


def test_seeded_pilot_trace():
    sessions = pilot.trace()
    assert sessions == pilot.trace()
    assert [len(s["pauses"]) + 1 for s in sessions] == [12] * 8 + [4] * 40
    for s in sessions:
        assert (
            len(s["tokens"])
            == s["base"] + 256 * len(s["pauses"])
            <= 8192 - pilot.OUTPUT
        )
        for turn in range(len(s["pauses"])):
            start = s["base"] + turn * 256
            assert (
                s["tokens"][start : start + 48]
                == [pilot.decode_id(s["sid"], turn)] * 48
            )


def test_streaming_replay_and_reset():
    async def run():
        seen = set()

        async def handler(req):
            await asyncio.sleep(0)
            if req.url.path == "/reset_prefix_cache":
                seen.clear()
                return httpx.Response(200)
            assert req.url.path == "/v1/completions"
            body = json.loads(req.content)
            assert body["temperature"] == 0 and body["ignore_eos"] and body["stream"]
            size = len(body["prompt"])
            key = (req.url.port, tuple(body["prompt"][:16]))
            cached = size - 256 if key in seen else 0
            seen.add(key)
            n = body["max_tokens"]
            ids = body["allowed_token_ids"] * n
            events = [dict(choices=[dict(token_ids=[])])]
            for part in (ids[:1], ids[1:]):
                events.append(dict(choices=[dict(token_ids=part)]))
            events.append(
                dict(
                    choices=[],
                    usage=dict(
                        prompt_tokens=size,
                        completion_tokens=n,
                        prompt_tokens_details=dict(cached_tokens=cached),
                    ),
                )
            )
            return httpx.Response(
                200,
                text="".join("data: " + json.dumps(x) + "\n\n" for x in events)
                + "data: [DONE]\n\n",
            )

        sessions = pilot.trace()
        for s in sessions:
            s["start"] = 0
            s["pauses"] = [0] * len(s["pauses"])
        results = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for cls in [
                JSQWorkPolicy,
                StaticAffinityPolicy,
                WallClockLeasePolicy,
                FluxLeasePolicy,
            ]:
                assert await pilot.reset_worker(client, 0)
                assert not seen
                policy = cls(2)
                result, rows = await pilot.replay(client, policy, sessions)
                assert len({r["id"] for r in rows}) == 256
                assert all(r["e2e_ms"] >= r["ttft_ms"] > 0 for r in rows)
                assert not any(policy.active_requests + policy.in_flight_kv_tokens)
                result.update(true_kv_capacity_tokens=[32000] * 2, prefix_hit_pct=50)
                pilot.evaluate(result, rows, [32000] * 2)
                json.dumps([result, rows], allow_nan=False)
                results.append(result)
        probes = [dict(cold=dict(mean=10), warm=dict(mean=5), pooled_snr=4)] * 2
        report = pilot.report(results, probes)
        assert all(r["policy"] in report for r in results)

    asyncio.run(run())


def test_asymmetric_trace_and_detector():
    import modal_vllm_fluxlease_asymmetric as v3

    sessions = v3.trace()
    assert [len(s["pauses"]) + 1 for s in sessions] == [12] * 10 + [4] * 54
    assert all(2300 <= s["base"] <= 3200 and len(s["tokens"]) + 48 <= 6144 for s in sessions)
    control = v3.control_trace()
    assert len(control) == 64 and all(not s["pauses"] for s in control)
    assert len({tuple(s["tokens"][:16]) for s in control}) == 64
    rows = [
        dict(id=i, turn=1, worker=0, previous_worker=0, reusable=1000,
             prompt_tokens=1200, cached_tokens=hits, fluxlease_C_hat=[20000, 50000],
             fluxlease_posterior_hit=pred, prefill_overlapped=True, censored=pred is None)
        for i, (hits, pred) in enumerate([(500, 1), (0, 1), (1000, 0), (0, 0), (0, None)])
    ]
    result = dict(C_hat=[20000, 50000])
    v3.diagnose(result, rows, [20000, 50000])
    d = result["detector"]
    assert d["balanced_accuracy"] == 0.5
    assert d["censored_overlapped"] == d["censored_misses"] == 1
    assert result["same_worker_misses_by_worker"] == [3, 0]
    assert result["final_mae_pct"] == 0


def test_calibrated_trace_and_jobs():
    import modal_vllm_fluxlease_calibrated as v4

    sessions = v4.trace()
    assert [len(s["pauses"]) + 1 for s in sessions] == [12] * 9 + [4] * 45
    assert all(2200 <= s["base"] <= 3000 and len(s["tokens"]) + 48 <= 6144 for s in sessions)
    assert all(0 <= s["start"] < 84000 for s in sessions)
    assert [p.name for p in v4.policies()] == [
        "jsq_work", "static_affinity", "ray_prefix_affinity",
        "wall_clock_lease_1500ms", "fluxlease_ttft", "fluxlease_api",
    ]


def test_l4x4_schedule():
    import modal_vllm_fluxlease_l4x4 as live

    orders = [live.order(s) for s in live.SEEDS]
    for name in live.POLICIES:
        positions = [order.index(name) for order in orders]
        assert sorted(i // 2 for i in positions) == [0, 1, 2]
        assert sum(positions) in (7, 8)
        p = live.policy_for(name, 1001)
        assert p.k == 4 and p.name == name
    sessions = live.trace(1001)
    assert len(sessions) == 96
    assert sum(len(s["pauses"]) + 1 for s in sessions) == 512
    assert all(2200 <= s["base"] <= 3000 and len(s["tokens"]) + 48 <= 6144 for s in sessions)
    control = live.trace(1001, True)
    assert len({tuple(s["tokens"][:16]) for s in control if not s["pauses"]}) == 96


def test_tier1_design():
    import modal_cpu_tier1_campaign as cpu

    jobs = list(cpu.jobs())
    assert len(set(jobs)) == len(jobs) == 307
    assert len(cpu.MAIN) == 13
    for name in cpu.MAIN:
        assert cpu.policy(name, 301).name == name
    for name in cpu.ABLATIONS:
        p = cpu.policy(name, 301)
        assert [k for k, v in vars(p).items() if k.startswith("enable_") and not v] == [
            name.replace("no_", "enable_", 1)
        ]
    assert cpu.sign_test([0, 0]) == 1
    assert cpu.sign_test([-2] * 12) == 2 / 4096
    with pytest.raises(RuntimeError, match="Modal"):
        cpu.batch(jobs[0])
