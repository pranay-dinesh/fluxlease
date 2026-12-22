"""Event-driven replica simulation. Times in milliseconds, sizes in tokens."""

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
import numpy as np

from .cache import B, KVCache, prefix_tokens
from .policies import FluxLeasePolicy, RequestMeta, WhiteBoxOraclePolicy


@dataclass(frozen=True)
class ReplicaConfig:
    replica_id: int
    kv_capacity_tokens: int
    alpha_ms: float = 3.0
    beta_ms_per_tok: float = 0.012
    delta_ms_per_tok: float = 1.5
    max_batch_size: int = 8
    decode_interference: float = 0.035
    ttft_noise_std_ms: float = 2.0
    capacity_schedule: list[tuple[float, int]] | None = None


@dataclass
class _Worker:
    cfg: ReplicaConfig
    cache: KVCache
    waiting: deque = field(default_factory=deque)
    decoding: deque = field(default_factory=deque)
    active: int = 0
    busy: bool = False
    work: float = 0.0
    published: set = field(default_factory=set)
    changes: deque = field(default_factory=deque)
    visible: set = field(default_factory=set)

    def publish(self, now, blocks):
        new = set(blocks) - self.published
        if new:
            self.published.update(new)
            self.changes.append((now, True, new))

    def evict(self, now, b):
        if b in self.published:
            self.published.remove(b)
            self.changes.append((now, False, (b,)))

    def snapshot(self, cutoff):
        while self.changes and self.changes[0][0] <= cutoff:
            _, added, blocks = self.changes.popleft()
            if added:
                self.visible.update(blocks)
            else:
                self.visible.difference_update(blocks)
        return self.visible


@dataclass(slots=True)
class Record:
    meta: RequestMeta
    index: int
    worker: int
    start_ms: float = 0.0
    first_ms: float = 0.0
    decode_ms: float = 0.0
    finish_ms: float = 0.0
    hits: int = 0


class ClusterSimulator:
    def __init__(self, replicas, policy, mode="flat_lru"):
        if [c.replica_id for c in replicas] != list(range(policy.k)) or not replicas:
            raise ValueError("policy and contiguous replica indices must agree")
        self.policy = policy
        self.oracle = isinstance(policy, WhiteBoxOraclePolicy)
        self.workers = []
        self.costs = []
        self.events = []
        self.serial = count()
        self.records = []
        self.time = 0.0
        self.errors = []
        self.recovery = {}
        self.returns = self.fe = self.zombie = self.moves = 0
        self.previous = {}
        for cfg in replicas:
            if cfg.max_batch_size < 1:
                raise ValueError("invalid batch size")
            worker = _Worker(cfg, KVCache(cfg.kv_capacity_tokens, mode))
            self.workers.append(worker)
            if self.oracle:
                worker.cache.on_evict = lambda b, r=worker: r.evict(self.time, b)
                self.costs.append((cfg.alpha_ms, cfg.beta_ms_per_tok))
            for t, capacity in cfg.capacity_schedule or []:
                self.push(t, 0, (worker, capacity))

    def push(self, t, kind, data):
        heappush(self.events, (t, kind, next(self.serial), data))

    def run(self, workload):
        if self.records:
            raise RuntimeError("construct a fresh simulator and policy per run")
        self.sessions = workload.sessions
        self.horizon = workload.horizon_ms
        self.ends = []
        for sid, s in enumerate(self.sessions):
            self.push(s.start_ms, 3, (sid, 0))
        # Ties: resize, completion, prefill done, arrival.
        while self.events:
            self.time, kind, _, data = heappop(self.events)
            if kind == 0:
                worker, cap = data
                worker.cache.resize(cap)
                if isinstance(self.policy, FluxLeasePolicy):
                    w = worker.cfg.replica_id
                    self.recovery[w] = dict(
                        start=self.time,
                        updates=self.policy.updates[w],
                        turns=0,
                        recovery_ms=None,
                        recovery_updates=None,
                        recovery_turns=None,
                    )
                self.start(worker)
            elif kind == 1:
                self.finish(data)
            elif kind == 2:
                self.first(data)
            else:
                self.arrive(*data)
        if len(self.ends) != len(self.sessions):
            raise ValueError("prompt plus decode exceeds final KV capacity")
        return self.metrics()

    def turn(self, r):
        return self.sessions[r.meta.session_id].turns[r.index]

    def arrive(self, sid, index):
        turn = self.sessions[sid].turns[index]
        h = turn.reusable
        m = RequestMeta(
            len(self.records),
            sid,
            sid,
            len(turn.prompt) * B,
            h,
            len(turn.output) * B,
            self.time,
        )
        p = self.policy
        if self.oracle:
            hits = [
                prefix_tokens(turn.prompt, w.snapshot(self.time - p.delay_ms))
                for w in self.workers
            ]
            choice = p.route_whitebox(m, hits, self.costs)
        else:
            choice = p.route(m)
        if index:
            prior = self.previous[sid]
            self.moves += int(choice != prior)
            if p.is_lease and h:
                alive = self.workers[prior].cache.match_prefix_tokens(turn.prompt) >= h
                self.returns += 1
                self.fe += int(alive and not p.predicted_alive)
                self.zombie += int(not alive and p.predicted_alive)
        if isinstance(p, FluxLeasePolicy):
            true = [w.cache.capacity_tokens for w in self.workers]
            self.errors.append(
                (
                    self.time,
                    [
                        100 * abs(c - t) / t if t else float("nan")
                        for c, t in zip(p.C_hat, true)
                    ],
                    p.C_hat.copy(),
                )
            )
        self.previous[sid] = choice
        r = Record(m, index, choice)
        self.records.append(r)
        worker = self.workers[choice]
        worker.waiting.append(r)
        self.start(worker)

    def start(self, w):
        if w.busy or not w.waiting:
            return
        r = w.waiting[0]
        turn = self.turn(r)
        try:
            r.hits = w.cache.admit_and_pin(turn.prompt, len(turn.output))
        except BufferError:
            return
        w.waiting.popleft()
        w.busy = True
        r.start_ms = self.time
        cfg = w.cfg
        base = cfg.alpha_ms + cfg.beta_ms_per_tok * (r.meta.prompt_tokens - r.hits)
        service = max(
            0.5,
            base * (1 + cfg.decode_interference * w.active)
            + cfg.ttft_noise_std_ms * turn.noise_z,
        )
        w.work += service
        self.push(self.time + service, 2, r)

    def first(self, r):
        w = self.workers[r.worker]
        w.busy = False
        r.first_ms = self.time
        if self.oracle:
            w.publish(self.time, self.turn(r).prompt)
        self.policy.on_first_token(r.meta.request_id, self.time - r.meta.arrival_ms)
        # Evaluation only. Count local first-token callbacks through the first
        # estimate within 15% of the resized capacity, including censored turns.
        rec = self.recovery.get(r.worker)
        if rec and rec["recovery_ms"] is None:
            rec["turns"] += 1
            if abs(self.policy.C_hat[r.worker] / w.cache.capacity_tokens - 1) <= 0.15:
                rec.update(
                    recovery_ms=self.time - rec["start"],
                    recovery_updates=self.policy.updates[r.worker] - rec["updates"],
                    recovery_turns=rec["turns"],
                )
        w.decoding.append(r)
        self.decode(w)
        self.start(w)

    def decode(self, w):
        if not w.decoding or w.active >= w.cfg.max_batch_size:
            return
        r = w.decoding.popleft()
        r.decode_ms = self.time
        duration = (
            w.cfg.delta_ms_per_tok
            * len(self.turn(r).output)
            * B
            * (1 + 0.03 * w.active)
        )
        w.work += duration
        w.active += 1
        self.push(self.time + duration, 1, r)

    def finish(self, r):
        w = self.workers[r.worker]
        turn = self.turn(r)
        w.active -= 1
        r.finish_ms = self.time
        w.cache.finish(turn.prompt, turn.output, len(turn.output))
        if self.oracle:
            w.publish(self.time, (b for b in turn.output if b in w.cache.refs))
        # Gateway local clock at the visible completion, never a backend event.
        self.policy.gateway_ms = self.time
        if isinstance(self.policy, FluxLeasePolicy) and self.policy.feedback_mode == "api_usage":
            self.policy.on_request_finish(r.meta.request_id, len(turn.output) * B, cached_tokens=r.hits)
        else:
            self.policy.on_request_finish(r.meta.request_id, len(turn.output) * B)
        sid = r.meta.session_id
        session = self.sessions[sid]
        if r.index + 1 < len(session.turns):
            self.push(self.time + turn.pause_ms, 3, (sid, r.index + 1))
        else:
            self.ends.append(self.time - session.start_ms)
        self.decode(w)
        self.start(w)

    def metrics(self):
        out = {"requests": len(self.records), "migration_count": self.moves}
        for label, values in [
            ("ttft", [r.first_ms - r.meta.arrival_ms for r in self.records]),
            ("e2e", [r.finish_ms - r.meta.arrival_ms for r in self.records]),
            ("session_makespan", self.ends),
        ]:
            for q, val in zip((50, 95, 99), np.percentile(values, [50, 95, 99])):
                out[f"p{q}_{label}_ms"] = float(val)
            out[f"mean_{label}_ms"] = float(np.mean(values))
        work = [w.work for w in self.workers]
        prompt = sum(r.meta.prompt_tokens for r in self.records)
        hit = sum(w.cache.hit_tokens for w in self.workers)
        out.update(
            worker_imbalance_cv=float(np.std(work) / np.mean(work)),
            cache_hit_token_rate=hit / prompt,
            cold_recompute_tokens=prompt - hit,
            evicted_blocks=sum(w.cache.evictions for w in self.workers),
            lease_returns=self.returns,
            false_expirations=self.fe,
            zombie_leases=self.zombie,
            false_expiration_rate=self.fe / self.returns if self.returns else None,
            zombie_lease_rate=self.zombie / self.returns if self.returns else None,
            capacity_mae_pct=None,
        )
        if self.errors:
            times, errors, estimates = map(np.asarray, zip(*self.errors))
            out.update(
                capacity_mae_pct=float(np.mean(errors)),
                capacity_by_replica_mae_pct=errors.mean(axis=0).tolist(),
                capacity_final=self.policy.C_hat,
                updates=self.policy.updates,
                skipped=self.policy.skipped,
                censored_confounded=self.policy.censored_confounded,
                shocks=self.policy.shocks,
                recovery=self.recovery,
                prefill_models=[
                    [m.alpha, m.beta, m.var**0.5] for m in self.policy.models
                ],
            )
            for label, lo, hi in [
                ("pre", 0.25, 0.5),
                ("early_post", 0.5, 0.75),
                ("late_post", 0.75, 1.0),
            ]:
                mask = (times >= lo * self.horizon) & (times < hi * self.horizon)
                if mask.any():
                    out[label + "_mae_pct"] = errors[mask].mean(axis=0).tolist()
                    out[label + "_estimate"] = estimates[mask].mean(axis=0).tolist()
        return out
