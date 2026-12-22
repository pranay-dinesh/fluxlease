"""Regenerate the Markdown report from the completed remote campaign only."""

from collections import Counter
import json
from pathlib import Path

from modal_cpu_tier1_campaign import (
    ABLATIONS,
    ABL_CASES,
    API,
    CONTROLS,
    CW,
    JSQ,
    KAPPAS,
    MAIN,
    MAIN_CASES,
    METRICS,
    PAUSES,
    PHASE,
    RADIX,
    RAY,
    SHOCK,
    TTFT,
    jobs,
)

ROOT = Path(__file__).resolve().parents[1]


def check(data):
    assert len(data["rows"]) == len(list(jobs()))
    for job, row in zip(jobs(), data["rows"], strict=True):
        group, w, n, seed, k, pause = job
        assert (row["group"], row["workload"], row["sessions"], row["seed"]) == job[:4]
        assert row["mode"] == ("radix_lru" if group == "radix" else "flat_lru")
        if group == "phase":
            assert (row["kappa"], row["pause_median_ms"]) == (k, pause)
        assert (
            list(row["policies"])
            == {
                "main": MAIN + (ABLATIONS if (w, n) in ABL_CASES else []),
                "control": ["p2c", JSQ, TTFT, API],
                "phase": PHASE,
                "radix": RADIX,
                "diagnostic": ["before_decode", TTFT, API],
            }[group]
        )
        values = row["policies"]
        assert len({v["requests"] for v in values.values()}) == 1
        for m in values.values():
            assert m["mean_ttft_ms"] <= m["mean_e2e_ms"] and 0 <= m["hit_pct"] <= 100
        if w in ("neg_no_reuse", "neg_short_prefix"):
            for p in (TTFT, API):
                for metric in METRICS[:5]:
                    assert values[p][metric] == values[JSQ][metric]
        if w != "neg_no_reuse" and w != "neg_short_prefix":
            assert sum(values[API]["updates"]) > 0


def cell(value, ci=False, field="mean"):
    if not value or value[field] is None:
        return "—"
    result = f"{value[field]:.2f}"
    if ci and value["ci95"] is not None:
        lo, hi = value["ci95"]
        result += f" [{lo:.2f}, {hi:.2f}]"
    return result


def report(data):
    check(data)
    summaries = data["summaries"]
    rows = data["rows"]
    lines = [
        "# FluxLease simulation campaign",
        "",
        f"{sum(len(r['policies']) for r in rows):,} policy runs across {len(rows)} traces or cache configurations. "
        "The main benchmark includes all 13 named policies on four replicas. "
        "Timings are in ms. Seeds 301–312 are paired within a workload, with 301–306 in the grid. "
        "First arrivals and random inputs are paired. Later arrivals depend on completion times.",
        "",
        "Brackets give 95% percentile intervals from 1,000 paired seed resamples. "
        "Two-sided exact sign tests drop ties. All p-values are exploratory and unadjusted for multiplicity. "
        "The JSON includes raw seed metrics, intervals and pairwise contrasts. "
        "Lease error counts false expirations plus zombie leases over reusable returns at dispatch. "
        "Capacity MAPE averages absolute percentage errors over workers and dispatches. "
        "A dash means undefined or inapplicable.",
        "",
        "## Fraction of the oracle gain recovered",
        "",
        "Each percentage divides the mean improvement over JSQ by the mean improvement of the zero-delay oracle over JSQ. "
        "Values above 100% are possible because the oracle is a greedy router. "
        "No ratio is shown for a nonpositive denominator. Intervals require positive denominators in every resample.",
        "",
        "|Workload|Sessions|Policy|Mean TTFT %|p99 TTFT %|Mean E2E %|Mean session span %|",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for w, n in MAIN_CASES:
        for p, x in summaries[f"main/{w}/{n}"]["recovery"].items():
            lines.append(
                f"|{w}|{n}|{p}|"
                + "|".join(cell(x[m], True, "pct") for m in METRICS[:4])
                + "|"
            )
    lines += [
        "",
        "## Paired changes from Ray-style affinity",
        "",
        "Positive deltas mean higher latency for FluxLease. Ray uses a two-request imbalance threshold.",
        "",
        "|Workload|Sessions|Policy|Δ TTFT|p|Δ p99 TTFT|p|Δ E2E|p|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    def reverse(x):
        return dict(mean=-x["mean"], ci95=[-v for v in x["ci95"][::-1]])

    for w, n in MAIN_CASES:
        for p in (TTFT, API):
            x = summaries[f"main/{w}/{n}"]["paired"][f"{RAY} minus {p}"]
            lines.append(
                f"|{w}|{n}|{p}|"
                + "|".join(
                    f"{cell(reverse(x[m]), True)}|{x[m]['p']:.4f}" for m in METRICS[:3]
                )
                + "|"
            )
    lines += [
        "",
        "## Component ablations",
        "",
        "All removals start from the TTFT policy. The API row changes the feedback channel. "
        "The timing ablation subtracts the FCFS wait and bypasses the slow-side veto. "
        "The scalar clock counts net intervening token flux plus the original prefix. "
        "The hard bracket uses the midpoint and resets the contradicted endpoint. "
        "Survival-only keeps a lease at probability ≥0.5 independent of queue and headroom.",
        "",
        "|Workload|Sessions|Policy|TTFT|Δ TTFT vs TTFT policy|p|p99 TTFT|E2E|Lease error %|Capacity MAPE %|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w, n in ABL_CASES:
        group = summaries[f"main/{w}/{n}"]
        for p in (TTFT, API, *ABLATIONS):
            x = group["stats"][p]
            delta = group["paired"].get(f"{TTFT} minus {p}", {}).get("mean_ttft_ms")
            contrast = (
                f"{cell(reverse(delta), True)}|{delta['p']:.4f}" if delta else "—|—"
            )
            lines.append(
                f"|{w}|{n}|{p}|{cell(x['mean_ttft_ms'])}|{contrast}|"
                + "|".join(cell(x[m]) for m in (METRICS[1], METRICS[2], *METRICS[-2:]))
                + "|"
            )
    lines += [
        "",
        "## Shock diagnostic",
        "",
        "W2 drops from 56,000 to 18,000 tokens halfway through the horizon. "
        "The legacy test requires the late average estimate within 15% and closer than before the shock, "
        "correct initial tier ordering, W3 above 40,000 in both windows and updates on every worker. "
        "Seed 0 is a separate regression check excluded from the campaign averages.",
        "",
        "|Sessions|Seeds|Policy|Legacy test passes|W2 late mean estimate|W2 late MAPE %|",
        "|---:|---|---|---:|---:|---:|",
    ]
    for group, n, policies in (
        ("diagnostic", 960, ["before_decode", TTFT, API]),
        ("main", 320, [TTFT, API]),
        ("main", 960, [TTFT, API]),
    ):
        for p in policies:
            r = [
                x["policies"][p]
                for x in rows
                if x["group"] == group and x["sessions"] == n and x["workload"] == SHOCK
            ]

            def avg(key):
                return sum(x[key][2] for x in r) / len(r)

            lines.append(
                f"|{n}|{'0' if group == 'diagnostic' else '301–312'}|{p}|"
                f"{sum(x['shock_gate'] for x in r)}/{len(r)}|{avg('late_post_estimate'):.0f}|{avg('late_post_mae_pct'):.2f}|"
            )
    lines += [
        "",
        "## Radix versus flat LRU",
        "",
        "Paired differences use identical traces. Private, growing chains and suffix-first release can yield identical eviction orders.",
        "",
        "|Workload|Policy|Flat TTFT|Radix TTFT|Δ p99 TTFT|Δ hit pp|Seeds with different TTFT|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for w in (CW, SHOCK):
        for p in RADIX:
            a, b = [summaries[f"{g}/{w}/320"]["stats"][p] for g in ("main", "radix")]
            raw = [
                [
                    r["policies"][p]["mean_ttft_ms"]
                    for r in rows
                    if r["workload"] == w and r["sessions"] == 320 and r["group"] == g
                ]
                for g in ("main", "radix")
            ]
            lines.append(
                f"|{w}|{p}|{cell(a['mean_ttft_ms'])}|{cell(b['mean_ttft_ms'])}|"
                f"{b['p99_ttft_ms']['mean'] - a['p99_ttft_ms']['mean']:.3f}|{b['hit_pct']['mean'] - a['hit_pct']['mean']:.3f}|"
                f"{sum(x != y for x, y in zip(*raw, strict=True))}|"
            )
    phases = [s for k, s in summaries.items() if k.startswith("phase/")]
    lines += [
        "",
        "## Phase diagram",
        "",
        "Each cell uses 320 sessions starting over 32 s and log-normal pauses with σ = 1.5. "
        "Winners minimize seed-averaged mean TTFT. Gateway winners exclude the oracle. "
        "Six-seed rankings are descriptive. Policy cells show mean TTFT / p99 TTFT / lease error %.",
        "",
        "Gateway wins by policy are "
        + ", ".join(
            f"{p} ({n})"
            for p, n in Counter(x["gateway_winner"] for x in phases).items()
        )
        + ".",
        "",
        "|κ|Median ms|Winner|Gateway winner|" + "|".join(PHASE) + "|",
        "|---:|---:|---|---|" + "---:|" * 6,
    ]
    for k in KAPPAS:
        for pause in PAUSES:
            s = summaries[f"phase/{CW}/320/{k}/{pause}"]
            lines.append(
                f"|{k}|{pause}|{s['winner']}|{s['gateway_winner']}|"
                + "|".join(
                    " / ".join(
                        cell(s["stats"][p].get(m))
                        for m in (METRICS[0], METRICS[1], METRICS[5])
                    )
                    for p in PHASE
                )
                + "|"
            )
    lines += [
        "",
        "## Controls and full results",
        "",
        "No reuse and 128-token prefixes invoke the stateless JSQ fallback. Uniform session lengths still allow reuse. "
        "The infinite-cache control uses a billion tokens per worker, far beyond the estimator’s search range.",
        "",
    ]
    for key, names in [
        (f"control/{w}/320", ["p2c", JSQ, TTFT, API]) for w in CONTROLS
    ] + [(f"main/{w}/{n}", MAIN) for w, n in MAIN_CASES]:
        lines += [
            f"### {key}",
            "",
            "|Policy|Mean TTFT|p99 TTFT|E2E|Session span|Hit %|Lease error %|Capacity MAPE %|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in names:
            stats = summaries[key]["stats"][p]
            lines.append(
                f"|{p}|"
                + "|".join(cell(stats.get(m), i < 3) for i, m in enumerate(METRICS))
                + "|"
            )
        lines.append("")
    return "\n".join(lines)


def write_report(dest):
    data = json.loads((dest / "tier1_results.json").read_text())
    text = report(data)
    supplement = dest / "decode_diagnostic.json"
    if supplement.exists():
        rows = [
            "",
            "## Exploratory decode-weight diagnostic",
            "",
            "After the seed-0 failure, the 960-session shock was rerun on the same 12 seeds "
            "without the extra 3% load term. Deltas subtract that earlier rule from the campaign rule. "
            "Shock pass rates are fractions. This comparison is post hoc.",
            "",
            "|Policy|Metric|Earlier|Campaign|Δ [95% CI]|p|",
            "|---|---|---:|---:|---:|---:|",
        ]
        for name, metrics in json.loads(supplement.read_text())["paired"].items():
            for key, x in metrics.items():
                rows.append(
                    f"|{name}|{key}|{x['before']:.3f}|{x['after']:.3f}|"
                    f"{cell(x, True, 'delta')}|{x['p']:.4f}|"
                )
        text += "\n".join(rows) + "\n"
    (dest / "tier1_summary.md").write_text(text)
    (dest / "report_tier1.py").write_bytes(Path(__file__).read_bytes())


if __name__ == "__main__":
    write_report(ROOT / "results/tier1_campaign")
