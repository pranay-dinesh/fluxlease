"""Gateway-only policies. Delay, true slopes and block observations are oracle-only."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from math import exp, sqrt, inf, isfinite
from typing import Literal
import numpy as np


@dataclass(frozen=True, slots=True)
class RequestMeta:
    request_id: int
    session_id: int
    prefix_id: int
    prompt_tokens: int
    estimated_reusable_prefix_tokens: int
    max_output_tokens: int
    arrival_ms: float


@dataclass(slots=True)
class Pending:
    meta: RequestMeta
    worker: int
    wait: float
    hit: float
    age: float | None
    active_at_start: int
    queued_at_arrival: int
    reserved_at_arrival: int
    decode_ms: float
    first_ms: float | None = None
    posterior: float | None = None
    censored: bool = False
    prefill_overlapped: bool = False


@dataclass(slots=True)
class Lease:
    worker: int
    issued: float
    clock: float
    size: int = 0


class RoutingPolicy:
    name = "jsq_work"
    is_lease = False

    def __init__(self, k, seed=0):
        self.k = k
        self.gateway_ms = 0.0
        self.rng = np.random.default_rng(seed)
        self.free = [0.0] * k
        self.decode = [0.0] * k
        self.queued = [0] * k
        self.pending = {}
        self.last = {}
        self.active_requests = [0] * k
        self.in_flight_kv_tokens = [0] * k
        self.V = [0.0] * k
        self.outstanding = [0] * k

    def work(self, t):
        return [max(0, f - t) + d for f, d in zip(self.free, self.decode)]

    def choose(self, m, work, best, lease):
        return best, 0.0, None

    def prefill_ms(self, w, tokens):
        return 3.0 + 0.012 * tokens

    def decode_ms(self, w, tokens):
        return 0.1875 * tokens

    def route(self, m):
        work = self.work(m.arrival_ms)
        best = min(range(self.k), key=work.__getitem__)
        lease = self.last.get((m.session_id, m.prefix_id))
        # Scored by the simulator independently of the load-balancing decision.
        self.predicted_alive = None
        w, hit, age = self.choose(m, work, best, lease)
        wait = max(self.free[w] - m.arrival_ms, 0.0)
        self.in_flight_kv_tokens[w] += m.prompt_tokens + m.max_output_tokens
        self.pending[m.request_id] = Pending(
            m,
            w,
            wait,
            hit,
            age,
            self.active_requests[w] - self.queued[w],
            self.queued[w],
            self.in_flight_kv_tokens[w],
            self.decode_ms(w, m.max_output_tokens),
        )
        self.active_requests[w] += 1
        self.queued[w] += 1
        self.outstanding[w] += m.prompt_tokens - hit + m.max_output_tokens
        # Release the exact reservation even if the slope changes in flight.
        self.free[w] = m.arrival_ms + wait + self.prefill_ms(w, m.prompt_tokens - hit)
        self.decode[w] += self.pending[m.request_id].decode_ms
        self.V[w] += m.prompt_tokens - hit + m.max_output_tokens
        return w

    def on_first_token(self, request_id, ttft_ms):
        p = self.pending[request_id]
        w = p.worker
        self.queued[w] -= 1
        if not self.queued[w]:
            self.free[w] = p.meta.arrival_ms + ttft_ms

    def on_request_finish(self, request_id, output_tokens):
        p = self.pending.pop(request_id)
        m, w = p.meta, p.worker
        self.active_requests[w] -= 1
        self.in_flight_kv_tokens[w] -= m.prompt_tokens + m.max_output_tokens
        self.decode[w] = (
            max(0.0, self.decode[w] - p.decode_ms) if self.active_requests[w] else 0.0
        )
        self.V[w] += output_tokens - m.max_output_tokens
        # Other requests already routed here will still compete for
        # cache space even though their flux predates this release.
        self.outstanding[w] -= m.prompt_tokens - p.hit + m.max_output_tokens
        self.last[m.session_id, m.prefix_id] = Lease(
            w, self.gateway_ms, self.V[w] - self.outstanding[w], m.prompt_tokens + output_tokens
        )


class JSQWorkPolicy(RoutingPolicy):
    pass


class RoundRobinPolicy(RoutingPolicy):
    name = "rr"

    def __init__(self, k, seed=0):
        super().__init__(k, seed)
        self.index = 0

    def choose(self, m, work, best, lease):
        w = self.index % self.k
        self.index += 1
        return w, 0.0, None


class PowerOfTwoPolicy(RoutingPolicy):
    name = "p2c"

    def choose(self, m, work, best, lease):
        if self.k == 1:
            return super().choose(m, work, best, lease)
        a, b = self.rng.choice(self.k, 2, replace=False)
        return int(a if work[a] <= work[b] else b), 0.0, None


class RayPrefixAffinityPolicy(RoutingPolicy):
    name = "ray_prefix_affinity"

    def __init__(self, k, seed=0, imbalance_threshold_ms=48.0,
                 imbalance_threshold_reqs: int | None = None):
        super().__init__(k, seed)
        self.threshold = imbalance_threshold_ms
        self.imbalance_threshold_reqs = imbalance_threshold_reqs

    def choose(self, m, work, best, lease):
        if self.imbalance_threshold_reqs is not None:
            depth = self.active_requests
            best = min(range(self.k), key=lambda i: (depth[i], work[i]))
            balanced = max(depth) - min(depth) < self.imbalance_threshold_reqs
        else:
            balanced = lease and work[lease.worker] - work[best] <= self.threshold
        if lease and (balanced or lease.worker == best):
            return lease.worker, m.estimated_reusable_prefix_tokens, None
        return super().choose(m, work, best, lease)


class StaticAffinityPolicy(RayPrefixAffinityPolicy):
    name = "static_affinity"

    def __init__(self, k, seed=0):
        super().__init__(k, seed, float("inf"))


class WallClockLeasePolicy(RoutingPolicy):
    is_lease = True

    def __init__(self, k, seed=0, lease_ms=1500):
        super().__init__(k, seed)
        self.lease_ms = lease_ms
        self.name = f"wall_clock_lease_{lease_ms:g}ms"

    def choose(self, m, work, best, lease):
        if lease:
            self.predicted_alive = m.arrival_ms - lease.issued <= self.lease_ms
            if self.predicted_alive:
                return lease.worker, m.estimated_reusable_prefix_tokens, None
        return super().choose(m, work, best, lease)


class PrefillModel:
    """EW-RLS on intercept, thousands of prompt tokens and concurrency."""

    def __init__(self):
        self.coef = np.array([5.0, 10.0, 0.0])
        self.var = 9.0
        self.cov = np.diag([50.0, 50.0, 5.0])
        self.samples = 0
        self.max_active = 0

    @property
    def alpha(self):
        return max(0.0, float(self.coef[0]))

    @property
    def beta(self):
        return max(0.0001, float(self.coef[1]) / 1000)

    def predict(self, tokens, active):
        return self.alpha + self.beta * tokens + max(0.0, float(self.coef[2])) * active

    def observe(self, tokens, service, active=0):
        x = np.array([1.0, tokens / 1000, active])
        err = float(service - self.coef @ x)
        if self.samples >= 8 and err > 3.5 * sqrt(self.var):
            return
        self.samples += 1
        self.max_active = max(self.max_active, active)

        u = self.cov @ x
        # Normalize the innovation by prediction uncertainty. A diffuse
        # initial slope is not evidence of high irreducible TTFT noise.
        innovation = 0.97 + x @ u
        self.var = max(1.0, 0.9 * self.var + 0.1 * err**2 * 0.97 / innovation)
        gain = u / innovation
        self.coef += gain * err
        self.cov = (self.cov - np.outer(gain, u)) / 0.97


def sigmoid(z):
    return 1 / (1 + exp(-max(-40.0, min(40.0, z))))


class FluxLeasePolicy(RoutingPolicy):
    name = "fluxlease_ttft"
    is_lease = True

    def __init__(
        self,
        k,
        seed=0,
        gamma=1.0,
        probe=0.08,
        h_min=256,
        snr_floor=3.0,
        initial_capacity=32768.0,
        feedback_mode: Literal["ttft", "api_usage"] = "ttft",
        *,
        enable_overlap_censoring=True,
        enable_shadow_lru=True,
        enable_robust_mle=True,
        enable_queue_gate=True,
    ):
        super().__init__(k, seed)
        if feedback_mode not in ("ttft", "api_usage"):
            raise ValueError(f"Unknown feedback mode {feedback_mode!r}")
        self.feedback_mode = feedback_mode
        self.enable_overlap_censoring = enable_overlap_censoring
        self.enable_shadow_lru = enable_shadow_lru
        self.enable_robust_mle = enable_robust_mle
        self.enable_queue_gate = enable_queue_gate
        self.bounds = [(4096.0, 256000.0)] * k
        self.decode_ms_per_req = [0.0] * k
        self.name = "fluxlease_api" if feedback_mode == "api_usage" else "fluxlease_ttft"
        self.gamma = gamma
        self.probe = probe
        self.h_min = h_min
        self.snr_floor = snr_floor
        self.models = [PrefillModel() for _ in range(k)]
        self.C_hat = [initial_capacity] * k
        self.prior = initial_capacity
        self.k_hat = [max(512.0, 0.08 * initial_capacity)] * k
        self.shadow_lru = [OrderedDict() for _ in range(k)]
        self.windows = [deque(maxlen=80) for _ in range(k)]
        self.censored_confounded = [0] * k
        self.active_prefills = [{} for _ in range(k)]
        self.last_prefill_finish = [0.0] * k
        self.miss_streak = [0] * k
        self.shocks = [0] * k
        self.updates = [0] * k
        self.skipped = [0] * k
        # Keep exact JSQ choices for stateless streams while training the
        # learned backlog, then retire this fallback on the first long prefix.
        self.stateless = JSQWorkPolicy(k, seed)

    def prefill_ms(self, w, tokens):
        model = self.models[w]
        return model.alpha + model.beta * tokens

    def decode_ms(self, w, tokens):
        # Decodes share bandwidth. No serial decode reservation.
        return 0.0

    def work(self, t):
        return [
            max(0.0, self.free[w] - t)
            + (max(0.0, float(model.coef[2])) + (0 if self.queued[w] else 0.5))
            * self.active_requests[w]
            + 0.03 * self.decode_ms_per_req[w] * (self.active_requests[w] - self.queued[w])
            for w, model in enumerate(self.models)
        ]

    def survival(self, w, age):
        return sigmoid((self.C_hat[w] - age) / self.k_hat[w])

    def touch(self, w, m, output):
        if not self.enable_shadow_lru:
            return
        table = self.shadow_lru[w]
        key = m.session_id, m.prefix_id
        table[key] = m.prompt_tokens + output
        table.move_to_end(key)
        if len(table) > 512:
            table.popitem(last=False)

    def distance(self, w, key):
        if not self.enable_shadow_lru:
            lease = self.last[key]
            # Include the prefix itself, as in the stack distance.
            return self.V[w] - lease.clock + lease.size
        table = self.shadow_lru[w]
        if key not in table:
            return inf
        total = 0
        for session in reversed(table):
            total += table[session]
            if session == key:
                return total
        return inf

    def route(self, m):
        w = super().route(m)
        active = self.active_prefills[w]
        pending = self.pending[m.request_id]
        pending.prefill_overlapped = bool(active)
        for other in active.values():
            other.prefill_overlapped = True
        active[m.request_id] = pending
        self.touch(w, m, m.max_output_tokens)
        return w

    def on_request_finish(self, request_id, output_tokens, cached_tokens=None):
        p = self.pending[request_id]
        if p.first_ms is not None and self.gateway_ms > p.first_ms:
            duration = self.gateway_ms - p.first_ms
            old = self.decode_ms_per_req[p.worker]
            self.decode_ms_per_req[p.worker] = 0.9 * old + 0.1 * duration if old else duration
        h = p.meta.estimated_reusable_prefix_tokens
        if self.feedback_mode == "api_usage" and h:
            if cached_tokens is not None:
                realized = min(h, max(0, cached_tokens))
                self.correct_hit(p, realized)
                if p.age is not None and h >= self.h_min:
                    self.observe_return(p, float(2 * realized >= h))
            elif p.age is not None:
                self.skipped[p.worker] += 1
        if self.stateless is not None:
            self.stateless.on_request_finish(request_id, output_tokens)
        self.touch(p.worker, p.meta, output_tokens)
        super().on_request_finish(request_id, output_tokens)

    def correct_hit(self, p, realized):
        self.V[p.worker] += p.hit - realized
        self.outstanding[p.worker] += p.hit - realized
        p.hit = realized

    def observe_return(self, p, posterior):
        p.posterior = posterior
        if isfinite(p.age):
            # Both tiers fit the half-prefix survival boundary.
            h = p.meta.estimated_reusable_prefix_tokens
            self.update_capacity(p.worker, p.age - h / 2, posterior)

    def choose(self, m, work, best, lease):
        h = m.estimated_reusable_prefix_tokens
        if h >= self.h_min or any(c != self.prior for c in self.C_hat):
            self.stateless = None
        if self.stateless is not None:
            best = self.stateless.route(m)
            if lease and h:
                age = self.distance(lease.worker, (m.session_id, m.prefix_id))
                self.predicted_alive = self.survival(lease.worker, age) >= 0.5
            return best, 0.0, None
        size = m.prompt_tokens + m.max_output_tokens
        fitting = [
            i for i in range(self.k)
            if self.in_flight_kv_tokens[i] + size <= 0.90 * self.C_hat[i]
        ]
        candidates = fitting or range(self.k)
        fastest = min(candidates, key=work.__getitem__)
        # Prefer headroom only when predicted queues are tied.
        best = max(
            (i for i in candidates if work[i] == work[fastest]),
            key=lambda i: (self.C_hat[i] - self.in_flight_kv_tokens[i], -work[i]),
        )
        if not lease or not h:
            return best, 0.0, None
        w = lease.worker
        age = self.distance(w, (m.session_id, m.prefix_id))
        s = self.survival(w, age)
        self.predicted_alive = s >= 0.5
        if h < self.h_min:
            return super().choose(m, work, best, lease)
        if not self.enable_queue_gate:
            if self.predicted_alive or best == w:
                return w, h * s, age
            return super().choose(m, work, best, lease)
        if fitting and w not in fitting:
            return best, 0.0, None
        benefit = self.models[w].beta * h
        penalty = self.gamma * (work[w] - work[best])
        if self.queued[best]:
            penalty *= 0.5
        explore = self.updates[w] < 30 or 0.05 < s < 0.95
        if (
            s > 0.05
            and s * benefit > penalty
            or (benefit > penalty and explore and self.rng.random() < self.probe)
        ):
            return w, h * s, age
        if best == w:
            return w, h * s, age
        return super().choose(m, work, best, lease)

    def update_capacity(self, w, distance, posterior):
        if not self.enable_robust_mle:
            lo, hi = self.bounds[w]
            # On a contradiction discard the stale opposite bound.
            d = min(256000.0, max(4096.0, distance))
            if posterior >= 0.5:
                lo, hi = max(lo, d), hi if d <= hi else 256000.0
            else:
                lo, hi = lo if d >= lo else 4096.0, min(hi, d)
            self.bounds[w] = lo, hi
            self.C_hat[w] = (lo + hi) / 2
            self.k_hat[w] = max(512.0, 0.08 * self.C_hat[w])
            self.updates[w] += 1
            return
        window = self.windows[w]
        old = self.C_hat[w]
        surprising = posterior < 0.15 and distance < 0.75 * old
        self.miss_streak[w] = self.miss_streak[w] + 1 if surprising else 0
        shock = self.miss_streak[w] == 2
        if shock:
            self.shocks[w] += 1
            self.miss_streak[w] = 0
        decay = 0.95 * (0.30 if shock else 1.0)
        for sample in window:
            sample[2] *= decay
        window.append([distance, posterior, 1.0])
        self.updates[w] += 1

        # Contamination can make the objective multimodal. Locate candidate
        # peaks across the whole range, then refine each with a shrinking grid.
        scale = self.k_hat[w]
        d, y, weights = np.asarray(window).T

        def likelihood(c):
            z = np.clip((c[..., None] - d) / scale, -40, 40)
            p = 0.03 + 0.94 / (1 + np.exp(-z))
            ll = weights * (y * np.log(p) + (1 - y) * np.log1p(-p))
            return ll.sum(axis=-1) - 0.5 * ((c - self.prior) / (2 * self.prior)) ** 2

        lo, hi = 4096.0, 256000.0
        grid = np.linspace(lo, hi, 1 + int(np.ceil((hi - lo) / scale)))
        scores = np.r_[-inf, likelihood(grid), -inf]
        peaks = grid[(scores[1:-1] >= scores[:-2]) & (scores[1:-1] > scores[2:])]
        step = grid[1] - grid[0]
        offsets = np.arange(-5, 6)
        while step > 0.5:
            step /= 5
            candidates = np.clip(peaks[:, None] + step * offsets, lo, hi)
            winners = likelihood(candidates).argmax(axis=1)
            peaks = candidates[np.arange(len(peaks)), winners]
        c = float(peaks[likelihood(peaks).argmax()])
        # Bounded log loss alone cannot bound the movement of a weakly
        # identified optimum. Limit ordinary steps, allowing confirmed shocks.
        if not shock:
            c = min(1.15 * old, max(0.85 * old, c))
        self.C_hat[w] = max(lo, min(hi, c))
        self.k_hat[w] = max(512.0, 0.08 * self.C_hat[w])

    def on_first_token(self, request_id, ttft_ms):
        if self.stateless is not None:
            self.stateless.on_first_token(request_id, ttft_ms)
        super().on_first_token(request_id, ttft_ms)
        p = self.pending[request_id]
        m, w = p.meta, p.worker
        active = self.active_prefills[w]
        del active[request_id]
        finish = m.arrival_ms + ttft_ms
        p.first_ms = finish
        self.last_prefill_finish[w] = finish
        self.touch(w, m, m.max_output_tokens)
        model = self.models[w]
        h = m.estimated_reusable_prefix_tokens
        if not h and not p.prefill_overlapped:
            model.observe(m.prompt_tokens, ttft_ms, p.active_at_start)
        # Remove completed prefills even when first tokens arrive out of
        # dispatch order. Elapsed work on the survivors is an estimate.
        remaining = sum(
            self.prefill_ms(w, q.meta.prompt_tokens - q.hit) for q in active.values()
        )
        self.free[w] = finish + min(remaining, max(0.0, self.free[w] - finish))
        if self.feedback_mode == "api_usage" or not h or p.age is None:
            return
        gap = h * model.beta
        sigma = sqrt(model.var)
        if h < self.h_min or gap < self.snr_floor * sigma:
            self.skipped[w] += 1
            return
        cold = model.predict(m.prompt_tokens, p.active_at_start)
        warm = cold - gap
        # Apply the extrapolation veto only on the slow side of this test.
        if not self.enable_overlap_censoring:
            service = max(0.0, ttft_ms - p.wait)
            posterior = sigmoid(gap * (cold - gap / 2 - service) / model.var)
        elif ttft_ms <= warm + 2.5 * sigma:
            posterior = 1.0
        elif (
            p.prefill_overlapped
            # An unseen decode load can stretch an otherwise isolated hit.
            or (model.samples and p.active_at_start > model.max_active)
            or ttft_ms > cold + 3 * sigma
            or max(p.reserved_at_arrival, self.in_flight_kv_tokens[w])
            > 0.85 * self.C_hat[w]
        ):
            p.censored = True
            self.censored_confounded[w] += 1
            return
        else:
            midpoint = cold - gap / 2
            posterior = sigmoid(gap * (midpoint - ttft_ms) / model.var)
        self.correct_hit(p, h * posterior)
        self.observe_return(p, posterior)


class WhiteBoxOraclePolicy(RoutingPolicy):
    def __init__(self, k, seed=0, delay_ms=0):
        super().__init__(k, seed)
        self.delay_ms = delay_ms
        self.name = f"whitebox_oracle_{delay_ms}ms"

    def route_whitebox(self, m, hits, costs):
        self.hits = hits
        self.costs = costs
        return self.route(m)

    def choose(self, m, work, best, lease):
        def cost(w):
            alpha, beta = self.costs[w]
            return work[w] + alpha + beta * (m.prompt_tokens - self.hits[w])

        w = min(range(self.k), key=cost)
        return w, self.hits[w], None
