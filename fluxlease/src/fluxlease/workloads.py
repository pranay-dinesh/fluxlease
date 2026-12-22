"""Seeded, immutable traces. Only first arrivals are exogenous."""

from dataclasses import dataclass
import numpy as np
from .cache import B, BlockChain


@dataclass(frozen=True, slots=True)
class Turn:
    prompt: tuple[int, ...]
    output: tuple[int, ...]
    reusable: int
    pause_ms: float
    noise_z: float


@dataclass(frozen=True, slots=True)
class Session:
    start_ms: float
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class Workload:
    name: str
    sessions: tuple[Session, ...]
    horizon_ms: float
    replicas: tuple


NAMES = (
    "skewed_agent",
    "nonstationary_wave",
    "heterogeneous_shock",
    "continuous_wave",
    "neg_no_reuse",
    "neg_short_prefix",
)
CONTROLS = ("neg_uniform", "neg_infinite")


def generate(name, seed=0, n_sessions=320, *, burst_ratio=6, pause_median_ms=800):
    from .sim import ReplicaConfig

    if name not in NAMES + CONTROLS or n_sessions < 1:
        raise ValueError("invalid workload")
    rng = np.random.default_rng(seed)
    horizon = n_sessions * 100.0
    if name in ("nonstationary_wave", "continuous_wave"):
        # Six equal-duration phases with a configurable density ratio.
        phases = rng.choice(6, n_sessions, p=np.array([1, burst_ratio] * 3) / (3 * (1 + burst_ratio)))
        starts = (phases + rng.random(n_sessions)) * horizon / 6
    else:
        starts = rng.uniform(0, horizon, n_sessions)
    sessions = []
    for start in sorted(starts):
        chain = BlockChain()
        # Offset local IDs below to give sessions disjoint, private prefixes.
        count = int(rng.integers(18, 31) if rng.random() < 0.15 else rng.integers(3, 7))
        if name == "neg_no_reuse":
            count = 1
        if name in ("neg_uniform", "neg_short_prefix"):
            count = 4
        base = chain.extend(range(int(rng.integers(128, 193))))
        history = base
        turns = []
        offset = len(sessions) << 20
        for t in range(count):
            if name == "neg_short_prefix":
                prompt = base[:8] + chain.extend(
                    ((t, i) for i in range(len(base) - 8)), base[7]
                )
                reusable = 128
            else:
                prompt = history
                reusable = len(history) * B - 192
            output = chain.extend(((t, "out", i) for i in range(4)), prompt[-1])
            pause = float(
                rng.lognormal(np.log(pause_median_ms), 1.5)
                if name == "continuous_wave"
                else rng.uniform(80, 250)
                if rng.random() < 0.65
                else rng.uniform(2000, 12000)
            )
            turns.append(
                Turn(
                    tuple(offset + b for b in prompt),
                    tuple(offset + b for b in output),
                    reusable if t else 0,
                    pause,
                    float(rng.normal()),
                )
            )
            history = (
                prompt
                + output
                + chain.extend(((t, "input", i) for i in range(12)), output[-1])
            )
        sessions.append(Session(float(start), tuple(turns)))
    caps = [32000] * 4
    if name == "heterogeneous_shock":
        caps = [20000, 20000, 56000, 56000]
    if name == "neg_infinite":
        caps = [10**9] * 4
    configs = tuple(
        ReplicaConfig(
            i,
            c,
            3.0,
            0.012,
            1.5,
            8,
            0.035,
            8.0 if name == "neg_short_prefix" else 2.0,
            [(horizon / 2, 18000)]
            if name == "heterogeneous_shock" and i == 2
            else None,
        )
        for i, c in enumerate(caps)
    )
    return Workload(name, tuple(sessions), horizon, configs)


def skewed_agent(seed=0, n_sessions=320):
    return generate("skewed_agent", seed, n_sessions)


def nonstationary_wave(seed=0, n_sessions=320):
    return generate("nonstationary_wave", seed, n_sessions)


def heterogeneous_shock(seed=0, n_sessions=320):
    return generate("heterogeneous_shock", seed, n_sessions)


def neg_no_reuse(seed=0, n_sessions=320):
    return generate("neg_no_reuse", seed, n_sessions)


def neg_short_prefix(seed=0, n_sessions=320):
    return generate("neg_short_prefix", seed, n_sessions)
