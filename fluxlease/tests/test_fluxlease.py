from dataclasses import fields
from inspect import getsource

import pytest

from fluxlease import policies
from fluxlease.cache import B, BlockChain, KVCache
from fluxlease.policies import (
    FluxLeasePolicy,
    JSQWorkPolicy,
    RequestMeta,
    RoundRobinPolicy,
    WallClockLeasePolicy,
    WhiteBoxOraclePolicy,
    PrefillModel,
    Lease,
)
from fluxlease.sim import ClusterSimulator, ReplicaConfig
from fluxlease.workloads import NAMES, generate, Session, Turn, Workload

MODES = ("flat_lru", "radix_lru")


def test_block_chain():
    chain = BlockChain()
    a = chain.extend("ABCD")
    b = chain.extend("AXCD")
    assert a[0] == b[0] and not set(a[1:]) & set(b[1:])
    assert chain.extend("CD", a[1]) == a[2:]
    cache = KVCache(B * 4)
    cache.admit_and_pin(a)
    assert cache.match_prefix_tokens(b) == B
    assert cache.hit_tokens == 0


@pytest.mark.parametrize("mode", MODES)
def test_lru_shared_pins_and_exact_counters(mode):
    cache = KVCache(4 * B, mode)
    a = (1, 2, 3)
    b = (1, 2, 4)
    assert cache.admit_and_pin(a) == 0
    assert cache.admit_and_pin(b) == 2 * B
    snapshot = cache.snapshot_cached_blocks()
    with pytest.raises(BufferError):
        cache.admit_and_pin((5,))
    cache.unpin(a)
    cache.admit_and_pin((5,))
    assert cache.snapshot_cached_blocks() == {1, 2, 4, 5}
    assert snapshot == {1, 2, 3, 4}
    assert cache.evictions == 1 and cache.hit_tokens == 32
    cache.resize(B)
    assert cache.snapshot_cached_blocks() == {1, 2, 4, 5}
    cache.unpin(b)
    assert cache.snapshot_cached_blocks() == {5}
    cache.unpin((5,))
    assert cache.evictions == 4


@pytest.mark.parametrize("mode", MODES)
def test_lru_touch_and_branch_eviction(mode):
    cache = KVCache(B * 4, mode)
    for path in [(1, 2), (1, 3), (4,), (1, 2), (5,)]:
        cache.admit_and_pin(path)
        cache.unpin(path)
    assert cache.snapshot_cached_blocks() == {1, 2, 4, 5}
    cache.resize(B * 2)
    assert cache.snapshot_cached_blocks() == {1, 5}


def test_radix_parent_with_newer_leaf():
    # Release segments independently, so the parent is oldest.
    for mode, expected in zip(MODES, ({2}, {1})):
        c = KVCache(B * 2, mode)
        c.admit_and_pin((1, 2))
        c.unpin((1,))
        c.unpin((2,))
        c.resize(B)
        assert c.snapshot_cached_blocks() == expected


def fixture_trace(cfg, pause=10):
    a = Turn((1, 2), (3,), 0, pause, 0.0)
    b = Turn((1, 2, 3, 4), (5,), 48, 0, 0.0)
    return Workload("tiny", (Session(0, (a, b)),), 100, (cfg,))


@pytest.mark.parametrize("mode", MODES)
def test_causal_arrival_and_service(mode):
    cfg = ReplicaConfig(0, 128, 2, 1, 1, 1, 0, 0)
    trace = fixture_trace(cfg)
    sim = ClusterSimulator(trace.replicas, RoundRobinPolicy(1), mode)
    metrics = sim.run(trace)
    a, b = sim.records
    assert (a.first_ms, a.finish_ms) == (34, 50)
    assert b.meta.arrival_ms == a.finish_ms + 10
    assert b.hits == 48 and b.first_ms == 78
    assert metrics["mean_session_makespan_ms"] == 94
    assert metrics["cache_hit_token_rate"] == 0.5
    assert metrics["cold_recompute_tokens"] == 48
    assert not any(sim.workers[0].cache.refs.values())


def test_fcfs_decode_slot_and_interference():
    cfg = ReplicaConfig(0, 256, 2, 0, 1, 1, 0.5, 0)
    sessions = tuple(Session(0, (Turn((i,), (i + 10,), 0, 0, 0),)) for i in range(3))
    sim = ClusterSimulator([cfg], JSQWorkPolicy(1))
    sim.run(Workload("busy", sessions, 10, (cfg,)))
    assert [r.first_ms for r in sim.records] == [2, 5, 8]
    assert [r.decode_ms for r in sim.records] == [2, 18, 34]
    assert [r.finish_ms for r in sim.records] == [18, 34, 50]


def test_decode_overlap_and_clamp():
    cfg = ReplicaConfig(0, 256, 1, 0, 1, 2, 0, 10)
    sessions = tuple(Session(0, (Turn((i,), (i + 10,), 0, 0, -5),)) for i in range(2))
    sim = ClusterSimulator([cfg], JSQWorkPolicy(1))
    sim.run(Workload("busy", sessions, 10, (cfg,)))
    assert sim.records[0].first_ms == 0.5
    assert sim.records[1].finish_ms == 1 + 16 * 1.03


@pytest.mark.parametrize("mode", MODES)
def test_admission_waits_for_reserved_output_and_shock(mode):
    cfg = ReplicaConfig(0, 64, 1, 0, 1, 2, 0, 0, [(0.5, 16), (25, 64)])
    sessions = tuple(Session(0, (Turn((i,), (i + 10,), 0, 0, 0),)) for i in range(2))
    sim = ClusterSimulator([cfg], JSQWorkPolicy(1), mode)
    sim.run(Workload("busy", sessions, 10, (cfg,)))
    assert sim.records[0].finish_ms == 17
    assert sim.records[1].start_ms == 25
    assert sim.workers[0].cache.reserved == 0


@pytest.mark.parametrize("delay,expected", [(0, 48), (20, 32), (200, 0)])
def test_oracle_snapshot_visibility(delay, expected):
    class RecordingOracle(WhiteBoxOraclePolicy):
        def route_whitebox(self, m, hits, costs):
            self.recent = hits
            return super().route_whitebox(m, hits, costs)

    trace = fixture_trace(ReplicaConfig(0, 128, 2, 1, 1, 1, 0, 0))
    p = RecordingOracle(1, delay_ms=delay)
    ClusterSimulator(trace.replicas, p).run(trace)
    assert p.recent == [expected]


def test_lease_errors_are_measured_at_return():
    for ttl, schedule, fe, zombie in [
        (5, None, 1, 0),
        (100, [(52, 16), (58, 128)], 0, 1),
    ]:
        trace = fixture_trace(ReplicaConfig(0, 128, 2, 1, 1, 1, 0, 0, schedule))
        metrics = ClusterSimulator(
            trace.replicas, WallClockLeasePolicy(1, lease_ms=ttl)
        ).run(trace)
        assert metrics["false_expiration_rate"] == fe
        assert metrics["zombie_lease_rate"] == zombie


def test_blackbox_contract():
    class Guard(FluxLeasePolicy):
        def route(self, m):
            assert type(m) is RequestMeta
            assert [f.name for f in fields(m)] == [
                "request_id",
                "session_id",
                "prefix_id",
                "prompt_tokens",
                "estimated_reusable_prefix_tokens",
                "max_output_tokens",
                "arrival_ms",
            ]
            return super().route(m)

        def on_first_token(self, request_id, ttft_ms):
            assert isinstance(ttft_ms, float)
            super().on_first_token(request_id, ttft_ms)

        def on_request_finish(self, request_id, output_tokens):
            assert output_tokens == 64
            super().on_request_finish(request_id, output_tokens)

    trace = generate("heterogeneous_shock", 0, 30)
    p = Guard(4)
    ClusterSimulator(trace.replicas, p).run(trace)
    assert not p.pending
    assert not any(isinstance(v, (KVCache, ReplicaConfig)) for v in vars(p).values())
    for forbidden in (
        "matched_prefix_tokens",
        "kv_capacity_tokens",
        "KVCache",
        "ReplicaConfig",
    ):
        assert forbidden not in getsource(policies)


@pytest.mark.parametrize("name", ["neg_no_reuse", "neg_short_prefix"])
def test_stateless_fallback(name):
    trace = generate(name, 5, 64)
    a, b = (
        ClusterSimulator(trace.replicas, cls(4))
        for cls in (FluxLeasePolicy, JSQWorkPolicy)
    )
    a.run(trace)
    b.run(trace)
    assert a.records == b.records
    assert not any(a.policy.updates)


def test_cold_prefill_fit():
    model = PrefillModel()
    for _ in range(100):
        for x in [1024, 2048, 4096]:
            model.observe(x, 4 + 0.02 * x)
    assert model.alpha == pytest.approx(4, abs=0.01)
    assert model.beta == pytest.approx(0.02, rel=0.001)


def test_snr_gate_and_virtual_clock_correction():
    for var, updates in [(1, 1), (10000, 0)]:
        p = FluxLeasePolicy(1)
        p.models[0].var = var
        p.last[1, 1] = Lease(0, 0, 0)
        p.shadow_lru[0][1, 1] = 2048
        p.V[0] = 31000
        p.route(RequestMeta(0, 1, 1, 3072, 2048, 64, 0))
        before = p.V[0]
        p.on_first_token(0, 5 + 0.01 * 1024)
        assert p.updates[0] == updates
        if updates:
            assert p.V[0] == pytest.approx(31000 + 1024 + 64)
        else:
            assert p.V[0] == before
        p.on_request_finish(0, 32)
        assert p.outstanding[0] == pytest.approx(0)
        assert p.last[1, 1].clock == pytest.approx(p.V[0])


def test_capacity_shock_tracks_direction_and_reduces_error():
    # The 960-session seed-0 routing/exposure regression runs in the Modal
    # campaign ("diagnostic", shock_gate). Here hold exposure fixed and test
    # whether the estimator tracks a step given informative observations.
    p = FluxLeasePolicy(4)
    for step in range(80):
        for w, cap in enumerate((20000, 20000, 56000 if step < 40 else 18000, 56000)):
            hit = step % 2 == 0
            p.update_capacity(w, cap * (0.90 if hit else 1.10), float(hit))
        if step == 39:
            pre = p.C_hat.copy()
    late = p.C_hat
    assert max(pre[:2]) < 32768 < min(pre[2:])
    assert abs(late[2] - 18000) < 0.15 * 18000
    assert abs(late[2] - 18000) < abs(pre[2] - 18000)
    assert min(late[3], pre[3]) > 40000
    assert all(p.updates)


@pytest.mark.parametrize("name", NAMES)
def test_seeded_trace(name):
    a = generate(name, 7, 10)
    assert a == generate(name, 7, 10)
    assert a != generate(name, 8, 10)
    for s in a.sessions:
        for old, new in zip(s.turns, s.turns[1:]):
            h = new.reusable // B
            assert (old.prompt + old.output)[:h] == new.prompt[:h]
            assert old.pause_ms > 0


def test_radix_shrink_preserves_pinned_leaf_and_its_ancestors():
    c = KVCache(2 * B, "radix_lru")
    c.admit_and_pin((1, 2))
    c.unpin((1,))
    c.resize(0)
    assert c.snapshot_cached_blocks() == {1, 2}
    c.unpin((2,))
    assert not c.snapshot_cached_blocks()


def test_shadow_promotion_and_truncation():
    p = FluxLeasePolicy(1)

    def touch(s, n):
        p.touch(0, RequestMeta(s, s, s, n, 0, 64, 0), 32)

    touch(1, 1000)
    touch(2, 2000)
    touch(3, 3000)
    touch(2, 2222)
    assert p.distance(0, (1, 1)) == 1000 + 2222 + 3000 + 96
    assert p.distance(0, (3, 3)) == 2222 + 3000 + 64
    for i in range(4, 514):
        touch(i, 1)
    assert len(p.shadow_lru[0]) == 512
    assert p.distance(0, (1, 1)) == float("inf")


@pytest.mark.parametrize("service,censored", [(40, True), (8, False)])
def test_one_sided_queue_filter(service, censored):
    p = FluxLeasePolicy(1)
    p.last[1, 1] = Lease(0, 0, 0)
    p.shadow_lru[0][1, 1] = 3000
    p.route(RequestMeta(0, 0, 0, 3000, 0, 64, 0))
    p.route(RequestMeta(1, 1, 1, 3200, 3000, 64, 1))
    assert p.active_requests == [2]
    assert p.in_flight_kv_tokens == [6328]
    p.on_first_token(0, 35)
    p.on_first_token(1, service)
    assert p.censored_confounded == [int(censored)]
    assert p.updates == [int(not censored)]
    for i in (0, 1):
        p.on_request_finish(i, 32)
    assert p.active_requests == p.in_flight_kv_tokens == [0]
    assert p.distance(0, (1, 1)) == 3232


def test_shock_window_and_forgetting():
    p = FluxLeasePolicy(2)
    for _ in range(90):
        p.update_capacity(0, 50000, 1)
    assert len(p.windows[0]) == 80 and p.C_hat[0] >= 50000
    p.update_capacity(0, 21000, 0)
    assert p.shocks == [0, 0]
    assert p.windows[0][-2][2] == pytest.approx(0.95)
    p.update_capacity(0, 21000, 0)
    assert p.shocks == [1, 0]
    assert p.windows[0][-2][2] == pytest.approx(0.95 * 0.30)
    assert p.C_hat[1] == p.prior and not p.windows[1]


@pytest.mark.parametrize("distance,label", [(8848, 0), (49696, 1)])
def test_single_corrupted_label(distance, label):
    p = FluxLeasePolicy(1)
    for _ in range(10):
        p.update_capacity(0, 30000, 1)
        p.update_capacity(0, 36000, 0)
    before = p.C_hat[0]
    p.update_capacity(0, distance, label)
    assert abs(p.C_hat[0] / before - 1) <= 0.15
    assert p.shocks == [0]


def test_outlier_and_headroom():
    p = FluxLeasePolicy(2)
    model = p.models[0]
    for _ in range(10):
        model.observe(3000, 35)
    model.observe(3000, 1000)
    assert model.samples == 10
    p.in_flight_kv_tokens[0] = 28000
    p.last[1, 1] = Lease(0, 0, 0)
    p.shadow_lru[0][1, 1] = 3000
    p.free[0] = 1
    assert p.route(RequestMeta(0, 1, 1, 3200, 3000, 64, 0)) == 1
    assert p.predicted_alive
    assert p.pending[0].age is None


def test_continuous_pauses_cover_gap_and_tail():
    pauses = [
        t.pause_ms
        for s in generate("continuous_wave", 11, 320).sessions
        for t in s.turns
    ]
    assert any(250 < t < 2000 for t in pauses)
    assert any(t > 12000 for t in pauses)


@pytest.mark.parametrize("stall", [False, True])
def test_memory_or_service_censoring(stall):
    p = FluxLeasePolicy(1)
    p.last[1, 1] = Lease(0, 0, 0)
    p.shadow_lru[0][1, 1] = 3000
    if not stall:
        p.in_flight_kv_tokens[0] = 25000
    p.route(RequestMeta(1, 1, 1, 3200, 3000, 64, 0))
    p.on_first_token(1, 100 if stall else 37)
    assert p.censored_confounded == [1]
    assert not p.windows[0]


def test_no_cold_updates_for_queued_arrivals():
    p = FluxLeasePolicy(1)
    for i in range(2):
        p.route(RequestMeta(i, i, i, 3000, 0, 64, 0))
    p.on_first_token(0, 35)
    p.on_first_token(1, 70)
    assert p.models[0].samples == 0


@pytest.mark.parametrize("slope", [0.05, 0.20])
def test_cold_prefill_fit_after_three_lengths(slope):
    model = PrefillModel()
    for tokens in (2048, 2944, 2496):
        model.observe(tokens, 5 + slope * tokens)
    assert model.beta == pytest.approx(slope, rel=0.05)


def test_learned_backlog_and_decode_interference():
    policy = FluxLeasePolicy(2)
    policy.models[0].coef[:] = [7, 250, 12]
    policy.route(RequestMeta(0, 0, 0, 2048, 0, 48, 0))
    assert policy.work(100) == [431, 0]
    policy.on_first_token(0, 519)
    assert policy.work(520) == [12.5, 0]
    policy.last[1, 1] = Lease(0, 0, 0)
    policy.shadow_lru[0][1, 1] = 2200
    assert policy.route(RequestMeta(1, 1, 1, 2408, 2200, 48, 520)) == 0
    policy.on_first_token(1, 72)
    policy.on_request_finish(0, 48)
    policy.on_request_finish(1, 48)
    assert policy.work(600) == [0, 0]


@pytest.mark.parametrize("rid,ttft,earlier", [(134, 1768.68, True), (99, 948.66, False)])
def test_overlapped_returns_are_censored(rid, ttft, earlier):
    p = FluxLeasePolicy(1)
    p.models[0].coef[:] = [30, 250, 0]
    p.last[1, 1] = Lease(0, 0, 0)
    p.shadow_lru[0][1, 1] = 3104
    other = RequestMeta(0, 0, 0, 3000, 0, 48, 0 if earlier else 20)
    target = RequestMeta(rid, 1, 1, 3312, 3104, 48, 10)
    for m in sorted([target, other], key=lambda m: m.arrival_ms):
        p.route(m)
    if earlier:
        p.on_first_token(0, 10 + ttft - 1)
    p.on_first_token(rid, ttft)
    if not earlier:
        p.on_first_token(0, ttft)
    assert p.pending[rid].prefill_overlapped and p.pending[rid].censored
    assert p.pending[rid].posterior is None
    assert p.C_hat == [p.prior] and p.updates == [0]
    assert not p.active_prefills[0] and p.models[0].samples == 0


def test_archived_pilot_detector():
    """Replay measured intervals on the recorded routes, without rerouting."""
    import json
    from pathlib import Path

    archive = Path(__file__).parents[1] / "results/modal_pilot/20261221_200129"
    rows = json.loads((archive / "fluxlease_requests.json").read_text())
    events = []
    for r in rows:
        for kind, offset in enumerate((0, r["ttft_ms"], r["e2e_ms"])):
            events.append((r["arrival_ms"] + offset, kind, r["id"], r))

    class RecordedRoutes(FluxLeasePolicy):
        def choose(self, m, work, best, lease):
            w = self.recorded_worker
            if not lease or lease.worker != w:
                return w, 0, None
            age = self.distance(w, (m.session_id, m.prefix_id))
            return w, m.estimated_reusable_prefix_tokens * self.survival(w, age), age

    p = RecordedRoutes(2, feedback_mode="ttft")
    p.stateless = None
    checked = set()
    for t, kind, rid, r in sorted(events):
        w, sid = r["worker"], r["sid"]
        if kind == 0:
            p.recorded_worker = w
            p.route(RequestMeta(rid, sid, sid, r["prompt_tokens"], r["reusable"], 48, t))
        elif kind == 1:
            before = p.C_hat[w]
            p.on_first_token(rid, r["ttft_ms"])
            if rid in (99, 134):
                q = p.pending[rid]
                assert q.prefill_overlapped == (rid == 134)
                assert q.censored and q.posterior is None
                assert p.C_hat[w] == before
                checked.add(rid)
        else:
            p.gateway_ms = t
            p.on_request_finish(rid, 48)
    assert checked == {99, 134} and not p.pending


def test_posterior_on_isolated_in_range_return():
    from math import exp

    p = FluxLeasePolicy(1)
    p.last[7, 7] = Lease(0, 0, 0)
    p.shadow_lru[0][7, 7] = 3000
    p.route(RequestMeta(1, 7, 7, 3200, 3000, 48, 0))
    p.on_first_token(1, 22.3)
    assert p.pending[1].posterior == pytest.approx(1 / (1 + exp(1)))
    assert p.last_prefill_finish == [22.3]
    assert p.updates == [1]


def test_intervening_hit_resets_surprising_miss_streak():
    p = FluxLeasePolicy(1)
    for label in (0, 1, 0):
        p.update_capacity(0, 5000, label)
    assert p.shocks == [0]
    assert p.windows[0][0][2] == pytest.approx(0.95**2)


def test_isolated_decode_extrapolation_censors_only_slow_returns():
    p = FluxLeasePolicy(1, feedback_mode="ttft")
    p.route(RequestMeta(0, 0, 0, 3000, 0, 48, 0))
    p.on_first_token(0, 35)
    for i, ttft in [(1, 37), (2, 7)]:
        p.last[i, i] = Lease(0, 0, 0)
        p.shadow_lru[0][i, i] = 3000
        p.route(RequestMeta(i, i, i, 3200, 3000, 48, i * 100))
        p.on_first_token(i, ttft)
        assert not p.pending[i].prefill_overlapped
    assert p.pending[1].censored and p.pending[1].posterior is None
    assert p.pending[2].posterior == 1 and not p.pending[2].censored


def test_api_overlap_converges_on_asymmetric_thresholds():
    p = FluxLeasePolicy(2, feedback_mode="api_usage", gamma=0)
    assert p.name == "fluxlease_api"
    caps = [23040, 72000]
    # Keep a prefill open on each worker. Give the shadow stack observations
    # on both sides of each boundary, without passing capacities to the policy.
    for w in range(2):
        assert p.route(RequestMeta(w, w, w, 2500, 0, 48, 0)) == w
    for i in range(24):
        for w, cap in enumerate(caps):
            rid = 2 + 2 * i + w
            distance = cap + (-1 if i % 2 == 0 else 1) * (cap // 10)
            p.last[rid, rid] = Lease(w, 0, 0)
            table = p.shadow_lru[w]
            table[rid, rid] = 3000
            table[-rid, -rid] = distance - 1500
            p.free[1-w] = 1e7
            p.free[w] = 0
            assert p.route(RequestMeta(rid, rid, rid, 3208, 3000, 48, i * 5000)) == w
            q = p.pending[rid]
            p.on_first_token(rid, 4000)
            assert q.prefill_overlapped and q.posterior is None and not q.censored
            cached = 2800 if distance < cap else 0
            before = p.V[w]
            predicted = q.hit
            p.on_request_finish(rid, 48, cached_tokens=cached)
            assert q.hit == cached and q.posterior == (distance < cap)
            assert p.V[w] == pytest.approx(before + predicted - cached)
    assert p.C_hat == pytest.approx(caps, rel=0.08)
    assert p.censored_confounded == [0, 0] and p.updates == [24, 24]
    for w in range(2):
        p.on_first_token(w, 120000)
        p.on_request_finish(w, 48)
    assert p.outstanding == pytest.approx([0, 0], abs=1e-8)


def test_api_missing_feedback_and_cold_learning():
    p = FluxLeasePolicy(1, feedback_mode="api_usage")
    p.route(RequestMeta(0, 0, 0, 3000, 0, 48, 0))
    p.on_first_token(0, 600)
    p.on_request_finish(0, 48, 0)
    assert p.models[0].samples == 1
    p.route(RequestMeta(1, 0, 0, 3256, 3048, 48, 1000))
    p.on_first_token(1, 1)
    p.on_request_finish(1, 48)
    assert p.skipped == [1] and p.updates == [0]


def test_headroom_prefers_larger_worker_when_balanced():
    p = FluxLeasePolicy(2)
    p.C_hat = [23000, 72000]
    assert p.route(RequestMeta(0, 0, 0, 2600, 0, 48, 0)) == 1
    assert p.route(RequestMeta(1, 1, 1, 2600, 0, 48, 0)) == 0


@pytest.mark.parametrize("depth,expected", [(1, 0), (2, 1)])
def test_request_depth_affinity(depth, expected):
    p = policies.RayPrefixAffinityPolicy(2, imbalance_threshold_reqs=2)
    p.last[3, 3] = Lease(0, 0, 0)
    p.active_requests[0] = depth
    assert p.route(RequestMeta(2, 3, 3, 3208, 3000, 48, 0)) == expected


def test_decode_ewma_uses_completed_intervals_and_only_active_decodes():
    p = FluxLeasePolicy(1)
    for i, duration in enumerate((100, 200)):
        start = i * 300
        p.route(RequestMeta(i, i, i, 3000, 0, 48, start))
        assert p.work(start + 90) == [0]
        p.on_first_token(i, 40)
        if i:
            assert p.work(start + 40) == [3.5]
        p.gateway_ms = start + 40 + duration
        p.on_request_finish(i, 48)
    assert p.decode_ms_per_req == [110] and p.work(600) == [0]


def test_sim_api_post_completion_only():
    seen = []

    class Guard(FluxLeasePolicy):
        def on_first_token(self, request_id, ttft_ms):
            super().on_first_token(request_id, ttft_ms)
            assert self.pending[request_id].posterior is None and self.updates == [0]

        def on_request_finish(self, request_id, output_tokens, cached_tokens=None):
            seen.append((self.gateway_ms, cached_tokens))
            super().on_request_finish(request_id, output_tokens, cached_tokens)

    p = Guard(1, feedback_mode="api_usage", h_min=1)
    trace = fixture_trace(ReplicaConfig(0, 128, 2, 1, 1, 1, 0, 0))
    ClusterSimulator(trace.replicas, p).run(trace)
    assert seen == [(50, 0), (94, 48)] and p.updates == [1]


def test_scalar_clock_and_hard_bounds():
    p = FluxLeasePolicy(1, enable_shadow_lru=False, enable_robust_mle=False)
    for i in range(2):
        p.route(RequestMeta(i, i, i, 2000, 0, 48, 100 * i))
        p.on_first_token(i, 10)
        p.on_request_finish(i, 48)
    assert not p.shadow_lru[0] and p.distance(0, (0, 0)) == 4096
    p.update_capacity(0, 20000, 1)
    p.update_capacity(0, 28000, 0)
    assert p.C_hat == [24000] and not p.windows[0]


def test_survival_only_and_naive_fcfs():
    p = FluxLeasePolicy(2, enable_queue_gate=False, enable_overlap_censoring=False)
    p.last[1, 1] = Lease(0, 0, 0)
    p.shadow_lru[0][1, 1] = 3000
    p.route(RequestMeta(0, 0, 0, 5000, 0, 48, 0))
    assert p.route(RequestMeta(1, 1, 1, 3208, 3000, 48, 1)) == 0
    p.on_first_token(1, 61)
    q = p.pending[1]
    assert q.prefill_overlapped and not q.censored and q.posterior > 0.99
