"""Regenerate all empirical exhibits from the archived runs. No simulations."""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    MPLBACKEND="Agg",
)
import json
import sys
from collections import Counter, defaultdict
from statistics import mean, stdev
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter

P = Path(__file__).resolve().parents[1]
R = P.parent / "fluxlease/results"
FOUR = R / "modal_l4x4/20261221_214809"
TWO = R / "modal_calibrated/20261221_210157"
PILOT = R / "modal_pilot/20261221_200129"
G = P / "generated"
F = P / "figures"
for directory in G, F:
    directory.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(0, str(TWO))
from policies import FluxLeasePolicy, RequestMeta  # noqa: E402  (archived calibrated implementation)


def read(path):
    return json.loads(path.read_bytes())


a = read(FOUR / "summary.json")
b = read(TWO / "summary.json")
c = read(R / "tier1_campaign/tier1_results.json")
d = read(P.parent / "fluxlease-rs/results/bench_summary.json")
agg = a["aggregate"]
js, static, ray, ttl, t, u = [r["policy"] for r in b]
assert (
    list(agg) == [js, static, ray, ttl, t, u]
    and a["verification"]["status"] == "passed"
)
ss = c["summaries"]
main = {k: v for k, v in ss.items() if k.startswith("main/")}
grid = {
    tuple(map(int, k.split("/")[-2:])): v
    for k, v in ss.items()
    if k.startswith("phase/")
}
small, large = sorted({int(k.split("/")[-1]) for k in main})
pols = list(next(iter(main.values()))["stats"])
oracles = [p for p in pols if p.startswith("whitebox")]


def delay(p):
    return int(p.split("_")[-1].removesuffix("ms"))


def num(x):
    return f"{x:,}"


def runs(p):
    return [r for r in a["runs"] if r["workload"] == "main" and r["policy"] == p]


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8)


for p in agg:
    for key, q in (("ttft_ms", "mean"), ("p99_ttft_ms", "p99")):
        vals = [r["ttft_ms"][q] for r in runs(p)]
        check([mean(vals), stdev(vals)], [agg[p][key][s] for s in ("mean", "std")])
    for r in runs(p):
        assert r["cache_init"] == "verified_reset"
        if p in (t, u):
            check(
                r["final_mae_pct"],
                100 * np.mean(abs(np.array(r["C_hat"]) / a["capacities"] - 1)),
            )
stats = "mean_ttft_ms"
tail = next(key for key in agg[js] if key.startswith("p") and key.endswith("_ttft_ms"))
quantile = tail.split("_")[0]
end_label = (
    next(key for key in agg[js] if key.endswith("e_ms") and key.startswith("e"))
    .split("_")[0]
    .upper()
)
choice_label = next(p for p in pols if p.startswith("p") and p.endswith("c")).upper()
le = "lease_error_pct"
ce = "capacity_mae_pct"


def val(case, p, key=stats):
    return case["stats"][p][key]["mean"]


def validate_campaign():
    """Reproduce all means and displayed intervals with the archived paired draws."""
    groups = defaultdict(list)
    for row in c["rows"]:
        key = f"{row['group']}/{row['workload']}/{row['sessions']}"
        if row["group"] == "phase":
            key += f"/{row['kappa']}/{row['pause_median_ms']}"
        groups[key].append(row)
    assert groups.keys() == ss.keys()
    rng = np.random.default_rng(c["bootstrap_seed"])
    for key, group in groups.items():
        case = ss[key]
        n = len(group)
        assert case["n"] == n
        if not key.startswith("diagnostic"):
            assert [r["seed"] for r in group] == c["seeds"][:n]
        ix = rng.integers(n, size=(c["resamples"], n))

        def interval(x):
            return np.percentile(x, [2.5, 97.5])

        def values(policy, metric):
            return np.array([r["policies"][policy][metric] for r in group])

        for policy, metrics in case["stats"].items():
            for metric, rec in metrics.items():
                if metric == "shock_gate_passes":
                    assert rec == sum(values(policy, "shock_gate"))
                    continue
                x = values(policy, metric)
                check(x.mean(), rec["mean"])
                if metric in (stats, tail):
                    check(interval(x[ix].mean(axis=1)), rec["ci95"])
        if key.startswith("phase"):
            assert case["gateway_winner"] == min(
                (p for p in case["stats"] if p not in oracles),
                key=lambda p: val(case, p),
            )
        if key in main:
            baseline = values(js, stats)
            den = (baseline - values(oracles[0], stats))[ix].mean(axis=1)
            assert (den > 0).all()
            for p in (t, u):
                gain = (baseline - values(p, stats))[ix].mean(axis=1)
                check(interval(100 * gain / den), case["recovery"][p][stats]["ci95"])
                for metric in (stats, tail, "mean_e2e_ms"):
                    delta = values(ray, metric) - values(p, metric)
                    check(
                        interval(delta[ix].mean(axis=1)),
                        case["paired"][ray + " minus " + p][metric]["ci95"],
                    )


validate_campaign()


def ci(rec, key="mean", sign=1):
    lo, hi = sorted(sign * x for x in rec["ci95"])
    return rf"{sign * rec[key]:.1f}\,{{\footnotesize [{lo:.1f},\,{hi:.1f}]}}"


def diff(case, p, base, key=stats):
    pairs = case["paired"]
    for x, y, s in ((p, base, 1), (base, p, -1)):
        if f"{x} minus {y}" in pairs:
            r = pairs[f"{x} minus {y}"][key]
            check(r["mean"] * s, val(case, p, key) - val(case, base, key))
            return ci(r, sign=s)
    raise KeyError((p, base))


def tabular(cols, rows):
    txt = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + cols + r"@{}}",
        r"\toprule",
    ]
    for row in rows:
        if isinstance(row, str):
            txt.append(row)
        else:
            assert len(row) == len(cols)
            txt.append(" & ".join(map(str, row)) + r" \\")
    return "\n".join(txt + [r"\bottomrule", r"\end{tabular*}", ""])


def table(name, cols, rows):
    (G / f"table_{name}.tex").write_text(tabular(cols, rows))


mid = r"\midrule"
dash = "---"
names = dict(
    zip(
        agg,
        [
            "JSQ-work",
            "Static",
            "Ray-style",
            f"TTL {delay(ttl) / 1000:g} s",
            "FluxLease-TTFT",
            "FluxLease-API",
        ],
    )
)


def sd(r, f):
    return f"{r['mean']:.{f}f}" + r"$\pm$" + f"{r['std']:.{f}f}"


rows = [["Policy", "TTFT", quantile, end_label, "Span", "Hit", "Final", "Online"], mid]
for p, v in agg.items():
    rows.append(
        [names[p]]
        + [
            sd(v[k], i) if k in v else dash
            for k, i in zip(
                (
                    "ttft_ms",
                    tail,
                    "e2e_ms",
                    "makespan_ms",
                    "usage_hit_pct",
                    "final_mae_pct",
                    ce,
                ),
                (0, 0, 0, 0, 1, 1, 1),
            )
        ]
    )
rows.append(mid)
for r in a["runs"]:
    if r["workload"] == "control":
        rows.append(
            [names[r["policy"]]]
            + [
                f"{x:.1f}"
                for x in (
                    r["ttft_ms"]["mean"],
                    r["ttft_ms"]["p99"],
                    r["e2e_ms"]["mean"],
                    r["makespan_ms"]["mean"],
                    r["usage_hit_pct"],
                )
            ]
            + [dash, dash]
        )
table("l4x4", "lrrrrrrr", rows)


class Fixed(FluxLeasePolicy):
    def choose(self, m, work, best, lease):
        w = self.recorded
        if lease is None or lease.worker != w:
            return w, 0, None
        age = self.distance(w, (m.session_id, m.prefix_id))
        return w, m.estimated_reusable_prefix_tokens * self.survival(w, age), age


def replay(result, mode):
    history = read(TWO / (result["policy"] + "_requests.json"))
    events = sorted(
        (r["arrival_ms"] + v, k, r["id"], r)
        for r in history
        for k, v in enumerate((0, r["ttft_ms"], r["e2e_ms"]))
    )
    caps = result["true_kv_capacity_tokens"]
    policy = Fixed(len(caps), feedback_mode=mode)
    policy.stateless = None  # no probing or RNG when routes are fixed
    for now, k, rid, r in events:
        out = r["usage"]["completion_tokens"]
        if k == 0:
            policy.recorded = r["worker"]
            policy.route(
                RequestMeta(
                    rid, r["sid"], r["sid"], r["prompt_tokens"], r["reusable"], out, now
                )
            )
        elif k == 1:
            policy.on_first_token(rid, r["ttft_ms"])
        else:
            policy.gateway_ms = now
            policy.on_request_finish(
                rid, out, r["cached_tokens"] if mode == "api_usage" else None
            )
    if policy.name == result["policy"]:
        check(policy.C_hat, result["C_hat"])
        assert policy.updates == result["updates"]
    err = abs(np.array(policy.C_hat) - caps)
    return f"{err.mean():,.0f} / {100 * np.mean(err / caps):.2f}"


def coverage(rs):
    return f"{sum(x['detector']['usable'] for x in rs)}/{sum(x['same_worker_returns'] for x in rs)}"


def misses(rs):
    return f"{sum(x['detector']['true_negative'] + x['detector']['false_positive'] for x in rs)}/{sum(x['same_worker_misses'] for x in rs)}"


rows = [
    [
        "History",
        "TTFT",
        quantile,
        end_label,
        "Labels",
        "Misses",
        "Online",
        "Replay TTFT",
        "Replay API",
    ],
    mid,
]
for r in b:
    p = r["policy"]
    rows.append(
        [names[p]]
        + [
            f"{x:.0f}"
            for x in (r["ttft_ms"]["mean"], r["ttft_ms"]["p99"], r["e2e_ms"]["mean"])
        ]
        + (
            [
                coverage([r]),
                misses([r]),
                f"{r[ce]:.2f}",
                replay(r, "ttft"),
                replay(r, "api_usage"),
            ]
            if p in (t, u)
            else [dash] * 5
        )
    )
table("l4x2_observability", "lrrrrrrrr", rows)

labels = dict(
    skewed_agent="Skew",
    nonstationary_wave="Wave",
    continuous_wave="Continuous",
    heterogeneous_shock="Shock",
)


def case_name(key):
    _, w, n = key.split("/")
    return labels[w] + " " + n


rows = [
    [
        "Workload",
        "Mode",
        "Mean",
        "Recovery (\\%)",
        r"$\Delta$ mean",
        r"$\Delta$ " + quantile,
        r"$\Delta$ " + end_label,
    ],
    mid,
]
for index, (k, v) in enumerate(main.items()):
    workload, sessions = case_name(k).rsplit(" ", 1)
    if index:
        rows.append(r"\addlinespace[3pt]")
    for p, mode in ((t, "TTFT"), (u, "API")):
        rec = v["recovery"][p][stats]
        check(
            rec["pct"],
            100 * (val(v, js) - val(v, p)) / (val(v, js) - val(v, oracles[0])),
        )
        rows.append(
            [
                workload if p == t else f"({sessions})",
                mode,
                f"{val(v, p):.1f}",
                ci(rec, "pct"),
            ]
            + [diff(v, p, ray, key) for key in (stats, tail, "mean_e2e_ms")]
        )
table("tier1_main", "llrrrrr", rows)
ab = {
    "no_shadow_lru": "Scalar",
    "no_queue_gate": "Survival",
    "no_robust_mle": "Bracket",
    "no_overlap_censoring": "Subtract",
}
cases = [(k, v) for k, v in main.items() if set(ab) <= v["stats"].keys()]
rows = [
    " & "
    + " & ".join(rf"\multicolumn{{3}}{{c}}{{{case_name(k)}}}" for k, _ in cases)
    + r" \\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
    ["Variant"] + ["Mean", "Err", "MAPE"] * len(cases),
    mid,
]
for p, name in {t: "TTFT", u: "API", **ab}.items():
    rows.append(
        [name]
        + sum(
            (
                [f"{val(v, p):.2f}", f"{val(v, p, le):.1f}", f"{val(v, p, ce):.1f}"]
                for _, v in cases
            ),
            [],
        )
    )
variants = tabular("l" + "rrr" * len(cases), rows)
rows = [
    r" & \multicolumn{4}{c}{Mean TTFT} & \multicolumn{4}{c}{p99 TTFT} & \\",
    r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
    ["Control"] + ["JSQ", "TTFT [CI]", "API", choice_label] * 2 + ["Seeds"],
    mid,
]
for k, v in ss.items():
    if k.startswith("control/"):
        rows.append(
            [k.split("/")[1].replace("neg_", "").replace("_", " ").capitalize()]
            + [
                ci(v["stats"][p][q]) if p == t else f"{val(v, p, q):.1f}"
                for q in (stats, tail)
                for p in (js, t, u, "p2c")
            ]
            + [v["n"]]
        )
controls = tabular("l" + "r" * 9, rows)
(G / "table_ablations.tex").write_text(variants + "\\par\\medskip\n" + controls)
rust = {
    (r["sessions"], r["replicas"]): r for r in d["results"] if r["mode"] == "api_usage"
}
rt = {(r["sessions"], r["replicas"]): r for r in d["results"] if r["mode"] == "ttft"}


def common(i):
    return Counter(k[i] for k in rust).most_common(1)[0][0]


ns = sorted(n for n, k in rust if k == common(1))
ks = sorted(k for n, k in rust if n == common(0))
qs = [q for q in d["empty_timer_ns"] if q.startswith("p") and q != "p95"]
qn = [q.replace("_", ".") for q in qs]
rows = [
    ["Sessions", "K", *qn, "TTFT " + qn[1], "B/key", "MB", "API pair", "TTFT pair"],
    mid,
]
for key, r in rust.items():
    rows.append(
        [num(key[0]), key[1]]
        + [num(r["route_ns"][q]) for q in qs]
        + [
            num(rt[key]["route_ns"][qs[1]]),
            f"{r['bytes_per_active_session']:.1f}",
            f"{r['router_bytes'] / 1e6:.2f}",
        ]
        + [
            " / ".join(f"{obj['callback_pair_ns'][q] / 1000:.1f}" for q in qs[:2])
            for obj in (r, rt[key])
        ]
    )
table("rust", "rrrrrrrrrr", rows)

# TeX names centralize measured quantities used in prose and captions.
facts = {}


def put(**kwargs):
    facts.update(kwargs)


def changed(p, base, q):
    x = a["changes_pct"][p][base][q]
    check(x, 100 * (agg[p][q]["mean"] / agg[base][q]["mean"] - 1))
    if base == static and q == "e2e_ms":
        assert x > 0
    else:
        assert x < 0
    return abs(x)


pilot = read(PILOT / "fluxlease_requests.json")
# Identify the unique high-confidence zero-cache phantom hit from telemetry.
(event,) = [
    r
    for r in pilot
    if r["cached_tokens"] == 0 and (r["fluxlease_posterior_hit"] or 0) > 0.5
]
log = next(
    line.split()
    for line in (PILOT / "replay.log").read_text().splitlines()
    if line.startswith(f"request {event['id']} ")
)
for name, key in (
    ("TTFT", "ttft_ms"),
    ("wait", "residual_wait_ms"),
    ("posterior", "fluxlease_posterior_hit"),
    ("cached", "cached_tokens"),
):
    check(float(log[log.index(name) + 1]), event[key])
put(
    req=event["id"],
    reuse=num(event["reusable"]),
    raw=f"{event['ttft_ms']:,.2f}",
    wait=f"{event['residual_wait_ms']:,.2f}",
    resid=f"{event['ttft_ms'] - event['residual_wait_ms']:.2f}",
    before=f"{float(log[log.index('capacity') + 1]):,.0f}",
    after=f"{float(log[log.index('->') + 1]):,.0f}",
)
live = runs(u)[0]
put(
    retry=a["control_retry"]["spacing_ms"],
    seeds=len(runs(u)),
    workers=len(a["capacities"]),
    liveN=live["requests"] - live["returns"],
    liveR=live["requests"],
    pairs=b[0]["requests"] - b[0]["returns"],
    pairR=b[0]["requests"],
    events=num(a["verification"]["events"]),
    output=event["usage"]["completion_tokens"],
    low=num(min(a["capacities"])),
    high=num(max(a["capacities"])),
    apiMean=f"{changed(u, ray, 'ttft_ms'):.1f}",
    apiTail=f"{changed(u, ray, tail):.1f}",
    staticTail=f"{changed(u, static, tail):.1f}",
    staticEnd=f"{changed(u, static, 'e2e_ms'):.2f}",
    tMean=f"{agg[t]['ttft_ms']['mean']:.0f}",
    uMean=f"{agg[u]['ttft_ms']['mean']:.0f}",
    tFit=f"{agg[t]['final_mae_pct']['mean']:.2f}",
    uFit=f"{agg[u]['final_mae_pct']['mean']:.2f}",
    tMiss=misses(runs(t)),
    uMiss=misses(runs(u)),
    tCover=coverage(runs(t)),
    uCover=coverage(runs(u)),
    wins=sum(
        i["ttft_ms"]["p99"] < j["ttft_ms"]["p99"] for i, j in zip(runs(u), runs(static))
    ),
)
wins = Counter(v["gateway_winner"] for v in grid.values())
loss = next(k for k, v in grid.items() if v["gateway_winner"] == ttl)
shock = main[f"main/heterogeneous_shock/{large}"]
put(
    simAlpha=c["rows"][0]["replicas"][0]["alpha_ms"],
    simBeta=c["rows"][0]["replicas"][0]["beta_ms_per_tok"],
    simInterference=c["rows"][0]["replicas"][0]["decode_interference"],
    simNoise=c["rows"][0]["replicas"][0]["ttft_noise_std_ms"],
    simDecode=c["rows"][0]["replicas"][0]["delta_ms_per_tok"],
    simCap=num(c["rows"][0]["replicas"][0]["kv_capacity_tokens"]),
    simPeriod=int(c["rows"][0]["horizon_ms"] / c["rows"][0]["sessions"]),
    simPause=next(
        r["pause_median_ms"]
        for r in c["rows"]
        if r["group"] == "main" and r["workload"] == "continuous_wave"
    ),
    simN=num(sum(len(r["policies"]) for r in c["rows"])),
    simSeeds=len(c["seeds"]),
    boot=num(c["resamples"]),
    simRuns=len(c["rows"]),
    simPol=len(pols),
    gridSeeds=next(iter(grid.values()))["n"],
    small=small,
    large=large,
    gridWins=wins[t] + wins[u],
    gridN=len(grid),
    apiWins=wins[u],
    ttftWins=wins[t],
    lossK=loss[0],
    lossP=loss[1],
    apiLosses=sum(val(v, u) > val(v, ttl) for v in grid.values()),
    baseDelay=delay(ttl) / 1000,
    ttls=", ".join(str(delay(p)) for p in pols if p.startswith("wall")),
    delays=", ".join(str(delay(p)) for p in oracles),
    recT=f"{shock['recovery'][t][stats]['pct']:.1f}",
    recU=f"{shock['recovery'][u][stats]['pct']:.1f}",
    passT=shock["stats"][t]["shock_gate_passes"],
    passU=shock["stats"][u]["shock_gate_passes"],
    shockTTL=f"{val(shock, ttl):.1f}",
    shockJSQ=f"{val(shock, js, tail):.1f}",
    bottom=f"{min(v['recovery'][p][stats]['pct'] for k, v in main.items() if k.endswith(str(small)) for p in (t, u)):.1f}",
    top=f"{max(v['recovery'][p][stats]['pct'] for k, v in main.items() if k.endswith(str(small)) for p in (t, u)):.1f}",
)
for row in c["rows"]:
    if row["group"] == "radix":
        orig = next(
            x
            for x in c["rows"]
            if x["group"] == "main"
            and all(row[q] == x[q] for q in ("seed", "workload", "sessions"))
        )
        for p, v in row["policies"].items():
            check(
                [v[q] for q in (stats, tail, "hit_pct")],
                [orig["policies"][p][q] for q in (stats, tail, "hit_pct")],
            )
    if row["group"] == "main" and row["workload"] == "heterogeneous_shock":
        w = next(x for x in row["replicas"] if x["capacity_schedule"])
        put(
            shockFrom=num(w["kv_capacity_tokens"]),
            shockTo=num(w["capacity_schedule"][0][1]),
            shockW=w["replica_id"],
        )


def route(n):
    return rust[n, common(1)]["route_ns"]


put(
    cpu=d["hardware"]["cpu"],
    routes=num(d["route_samples"]),
    callbacks=num(d["callback_pairs"]),
    timer=d["empty_timer_ns"]["p50"],
    window=d["window"],
    scaleK=common(1),
    scaleN=num(common(0)),
    maxN=num(ns[-1]),
    subN=num(ns[-2]),
    subTail=route(ns[-2])["p99_9"],
    maxTail=route(ns[-1])["p99"] / 1000,
    maxExtreme=route(ns[-1])["p99_9"] / 1000,
    maxMedian=route(ns[-1])["p50"] / 1000,
    mem=f"{rust[ns[-1], common(1)]['router_bytes'] / 1e6:.1f}",
)
(G / "facts.tex").write_text(
    "".join(r"\newcommand{\fl" + k + "}{" + str(v) + "}\n" for k, v in facts.items())
)

# Stable policy colors across all exhibits. Shape and dash encode series in print.
navy, slate, teal = "#1B4965", "#6C7A89", "#1B8A6B"
api, timing, ink = "#D1493B", "#D9822B", "#222222"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 9.5,
        "axes.titlepad": 7,
        "axes.labelsize": 9,
        "axes.labelcolor": ink,
        "axes.labelpad": 4,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.45,
        "grid.color": "#B8C2CC",
        "lines.linewidth": 1.45,
        "lines.markersize": 4.6,
        "hatch.linewidth": 0.45,
        "legend.fontsize": 8.5,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.shadow": False,
        "legend.edgecolor": "#CCCCCC",
        "legend.facecolor": "white",
        "legend.framealpha": 1,
        "legend.columnspacing": 0.9,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.35,
        "pdf.fonttype": 42,
    }
)


def panels(height=2.85):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, height), layout="constrained")
    fig.get_layout_engine().set(wspace=0.065, w_pad=0.04, h_pad=0.04)
    return fig, axes


def legend(ax, columns, **kwargs):
    key = ax.legend(ncol=columns, **kwargs)
    key.get_frame().set_linewidth(0.7)


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def capacity_by_dispatch(policy):
    # The archive stores requests in completion order. Reproduce the verifier's
    # dispatch ordering before aligning histories across the paired trace seeds.
    traces = []
    for run in sorted(runs(policy), key=lambda r: r["seed"]):
        rows = read(FOUR / f"{run['label']}_requests.json")
        rows.sort(key=lambda r: (r["arrival_ms"], r["id"]))
        assert len(rows) == run["requests"] == live["requests"]
        assert all(
            r["true_kv_capacity_tokens"] == a["capacities"][r["worker"]] for r in rows
        )
        traces.append([r["fluxlease_C_hat"] for r in rows])
    return np.mean(traces, axis=0) / 1000


fig, axes = panels()
for ax, policy in zip(axes, (t, u)):
    capacities = capacity_by_dispatch(policy)
    # Each snapshot precedes a dispatch, hence the first has zero prior requests.
    sample = np.r_[np.arange(0, len(capacities) - 1, 32), len(capacities) - 1]
    for cap in sorted(set(a["capacities"])):
        ax.axhline(cap / 1000, color=ink, ls="--", lw=1, zorder=1)
    workers = [(navy, "o"), (teal, "s"), (timing, "^"), (api, "D")]
    for i, (color, marker) in enumerate(workers):
        ax.plot(
            sample,
            capacities[sample, i],
            color=color,
            marker=marker,
            label=f"W{i}",
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
    ax.set(
        title=names[policy],
        xlabel="Dispatched requests",
        ylabel="Estimated KV capacity (k tokens)",
        xticks=np.arange(0, len(capacities) + 1, 128),
        ylim=(25, 101),
        yticks=np.arange(30, 91, 10),
    )
    ax.margins(x=0.035)
    legend(ax, 4, loc="upper center", handlelength=1.1)
save(fig, "fig1_capacity_trajectory")


def bars(ax, labels, values, colors, decimals=0, errors=None):
    x = np.arange(len(values))
    ax.grid(False, axis="x")
    rects = ax.bar(
        x,
        values,
        width=0.72,
        color=colors,
        edgecolor=ink,
        linewidth=0.75,
        yerr=errors,
        error_kw=dict(ecolor=ink, lw=1, capsize=2.5),
    )
    for rect, color in zip(rects, colors):
        if color == timing:
            rect.set_hatch("///")
    ax.bar_label(
        rects, labels=[f"{y:,.{decimals}f}" for y in values],
        padding=3, weight="bold", fontsize=8.5,
    )
    ax.set_xticks(x, labels)
    ax.margins(x=0.025)
    ax.set_ylim(0, 1.16 * np.max(np.asarray(values) + (0 if errors is None else errors)))


fig, axes = panels(2.75)
policies = (js, ray, ttl, static, t, u)
ttl_label = f"TTL {delay(ttl) / 1000:g}s"
for ax, key, title in zip(axes, ("ttft_ms", tail), ("Mean TTFT", f"{quantile} TTFT")):
    results = [agg[p][key] for p in policies]
    bars(
        ax,
        ["JSQ", "Ray", ttl_label.replace(" ", "\n"), "Static", "TTFT", "API"],
        [r["mean"] for r in results],
        [navy, slate, teal, slate, timing, api],
        errors=[r["std"] for r in results],
    )
    ax.set(title=title, ylabel="Time to first token (ms)")
    ax.yaxis.set_major_formatter("{x:,.0f}")
save(fig, "fig2_l4x4_live")


fig, (ax, bx) = panels(2.95)
pauses = sorted({pause for _, pause in grid})
for panel in (ax, bx):
    panel.set_xscale("log")
    panel.set_xticks(pauses, pauses)
    panel.xaxis.set_minor_locator(NullLocator())
    panel.set_xlabel("Median pause (ms)")
    panel.margins(x=0.055)

ax.set_yscale("log")
ax.set(
    ylabel="Mean TTFT (ms)",
    ylim=(27, 150),
    yticks=[30, 40, 50, 60, 80, 100, 140],
)
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())
for p, label, color, marker in (
    (js, "JSQ", navy, "o"),
    (static, "Static", slate, "s"),
    (ttl, ttl_label, teal, "^"),
    (oracles[0], "Oracle", ink, "P"),
    (t, "TTFT", timing, "D"),
    (u, "API", api, "v"),
):
    ax.plot(
        pauses,
        [val(grid[6, pause], p) for pause in pauses],
        label=label,
        color=color,
        marker=marker,
        ls={u: "--", oracles[0]: ":"}.get(p, "-"),
        markerfacecolor="none" if p in (t, u) else color,
        markersize=6 if p == t else 4.5,
    )
bx.set(ylabel="Lease error (%)", ylim=(0, 28))
for kappa, style, markers in ((1, ":", "os"), (6, "-", "^D"), (10, "--", "vP")):
    for (p, label, color), marker in zip(((ttl, "TTL", teal), (u, "API", api)), markers):
        bx.plot(
            pauses,
            [val(grid[kappa, pause], p, le) for pause in pauses],
            label=f"{label} κ={kappa}",
            marker=marker,
            color=color,
            ls=style,
            markerfacecolor="white" if kappa == 10 else color,
        )
for panel, title in ((ax, "Mean TTFT (κ = 6)"), (bx, f"Lease error ({ttl_label} vs. API)")):
    panel.set_title(title, pad=37)
    legend(panel, 3, loc="lower center", bbox_to_anchor=(0.5, 1.02),
           borderaxespad=0, handlelength=1.25, columnspacing=0.65)
save(fig, "fig3_phase_diagram")


fig, (ax, bx) = panels(2.95)
main_small = [main[f"main/{key}/{small}"] for key in labels]
comparisons = [
    (js, "JSQ", navy, "o"),
    (u, "API", api, "D"),
    (ray, "Ray", slate, "s"),
    (oracles[0], f"Oracle {delay(oracles[0])} ms", ink, "^"),
    (ttl, ttl_label, teal, "P"),
    (oracles[-1], f"Oracle {delay(oracles[-1])} ms", ink, "v"),
]
# Offset the intervals within each workload so nearly equal means remain visible.
for offset, (p, label, color, marker) in zip(
    (-0.35, 0.07, -0.21, 0.21, -0.07, 0.35), comparisons
):
    recs = [case["stats"][p][stats] for case in main_small]
    means = np.array([r["mean"] for r in recs])
    intervals = np.array([r["ci95"] for r in recs]).T
    ax.errorbar(
        means,
        np.arange(len(main_small)) + offset,
        xerr=abs(intervals - means),
        fmt=marker,
        ms=3.6,
        color=color,
        mfc="white" if p == oracles[-1] else color,
        capsize=1.5,
        lw=1,
        label=label,
    )
ax.set(
    title=f"Policy comparison ({small} sessions)",
    xlabel="Mean TTFT (ms)",
    ylim=(len(main_small) - 0.45, -1.55),
    xlim=(24, 54),
)
ax.set_yticks(np.arange(len(labels)), list(labels.values()))
ax.grid(False, axis="y")
legend(ax, 3, loc="upper center", handlelength=1, columnspacing=0.65)
wave = main[f"main/continuous_wave/{small}"]
variants = [u, t, "no_shadow_lru", "no_queue_gate", "no_robust_mle"]
bars(
    bx,
    ["Full\nAPI", "Full\nTTFT", "Scalar\nclock", "No\ngate", "Hard\nbracket"],
    [val(wave, p, ce) for p in variants],
    [api, timing, navy, slate, teal],
    decimals=1,
)
bx.set(title=f"Continuous wave ({small} sessions)", ylabel="Capacity MAPE (%)")
save(fig, "fig4_oracle_and_ablations")


fig, (ax, bx) = panels(2.75)
for q, label, color, marker in zip(qs, qn, (navy, teal, api), "os^"):
    ax.loglog(ns, [route(n)[q] for n in ns], marker=marker, color=color, label=label)
    bx.semilogx(
        ks,
        [rust[common(0), k]["route_ns"][q] for k in ks],
        marker=marker,
        color=color,
        label=label,
    )
ax.set(
    title=f"Session scaling (K = {common(1)})",
    xlabel="Active sessions",
    xticks=ns,
    yticks=[100, 250, 500, 1000, 2500],
    ylim=(95, 2850),
)
ax.yaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_minor_locator(NullLocator())
bx.set(
    title=f"Replica scaling (N = {num(common(0))})",
    xlabel="Replicas",
    ylim=(220, 520),
    yticks=np.arange(250, 501, 50),
)
bx.set_xticks(ks, ks)
for panel in (ax, bx):
    panel.set_ylabel("Route latency (ns)")
    panel.xaxis.set_minor_locator(NullLocator())
    legend(panel, 3, loc="upper left", handlelength=1.2)
save(fig, "fig5_rust_scaling")
