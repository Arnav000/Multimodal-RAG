"""Rebuild every table and chart from results/*.json.

    python -m eval.report                    # best config = highest mean correctness on dev
    python -m eval.report --best hybrid_rerank

Writes results/report.md and results/accuracy_by_type.png. Only full dev runs
feed the ablation table (no --limit or --retrieval-only runs). Test results
appear only if they exist, and are never used to pick the best config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.config import load_config
from eval.metrics import Rate
from eval.schema import TYPES

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CONFIGS_DIR = REPO_ROOT / "configs"
K = 5

# Categorical slots 1 and 2 of the dataviz reference palette, validated for CVD
# separation. Orange is 2.88:1 on white, so every bar carries a visible label.
COLORS = {"baseline": "#257de0", "best": "#f47230"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_runs(split: str) -> dict[str, dict]:
    runs = {}
    for path in sorted(RESULTS_DIR.glob(f"*__{split}.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if not result["retrieval_only"] and not result["limit"]:
            runs[result["config"]["name"]] = result
    return runs


def config_order() -> list[str]:
    """Parents before children, then by name: baseline first, the ablation chain after."""
    configs = {p.stem: load_config(p) for p in CONFIGS_DIR.glob("*.yaml")}
    order: list[str] = []

    def visit(name: str) -> None:
        if name in order or name not in configs:
            return
        if configs[name].parent:
            visit(configs[name].parent)
        order.append(name)

    for name in sorted(configs, key=lambda n: (configs[n].parent is not None, n)):
        visit(name)
    return order


def rate(d: dict) -> str:
    return d["display"]


def ablation_table(runs: dict[str, dict], order: list[str]) -> str:
    rows = [
        "| config | change | hit@5 | MRR | correct | faithful | refusal (unanswerable) | false refusal | p95 latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in [n for n in order if n in runs] + sorted(set(runs) - set(order)):
        agg = runs[name]["aggregates"]
        a, r = agg["answer"], agg["retrieval"]
        change = runs[name]["config"].get("change", "")
        mrr = f"{r['mrr']:.3f}" if r["mrr"] is not None else "n/a"
        p95 = agg["latency"]["end_to_end"]["p95_s"]
        rows.append(
            f"| {name} | {change} | {rate(r['hit@5'])} | {mrr} | {rate(a['correct'])} "
            f"(score {a['mean_score']:.3f}) | {rate(a['faithful'])} | {rate(a['refusal_on_unanswerable'])} "
            f"| {rate(a['false_refusal_on_answerable'])} | {p95:.2f}s |"
        )
    return "\n".join(rows)


def pick_best(runs: dict[str, dict], order: list[str]) -> str:
    rank = {name: i for i, name in enumerate(order)}
    return max(runs, key=lambda n: (runs[n]["aggregates"]["answer"]["mean_score"], -rank.get(n, 99)))


def by_type(result: dict) -> dict[str, dict]:
    out = {}
    for t in TYPES:
        qs = [q for q in result["questions"] if q["type"] == t]
        if not qs:
            continue
        answerable = [q for q in qs if q["retrieval"] is not None]
        out[t] = {
            "n": len(qs),
            "correct": Rate(sum(q["judge"]["correctness"] == "correct" for q in qs), len(qs)),
            "mean_score": sum(q["judge"]["score"] for q in qs) / len(qs),
            "hit": Rate(sum(q["retrieval"][f"hit@{K}"] for q in answerable), len(answerable)),
        }
    return out


def type_table(baseline: dict, best: dict, best_name: str) -> str:
    base, top = by_type(baseline), by_type(best)
    rows = [
        f"| type | n | baseline correct | {best_name} correct | baseline hit@5 | {best_name} hit@5 |",
        "|---|---|---|---|---|---|",
    ]
    for t in [t for t in TYPES if t in base or t in top]:
        b, s = base.get(t), top.get(t)
        n = (b or s)["n"]
        rows.append(
            f"| {t} | {n} | {b['correct'] if b else 'n/a'} | {s['correct'] if s else 'n/a'} "
            f"| {b['hit'] if b else 'n/a'} | {s['hit'] if s else 'n/a'} |"
        )
    return "\n".join(rows)


def chart(baseline: dict, best: dict, best_name: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base, top = by_type(baseline), by_type(best)
    types = [t for t in TYPES if t in base and t in top]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    width, gap = 0.36, 0.02
    for i, (label, data, color) in enumerate(
        [("baseline", base, COLORS["baseline"]), (best_name, top, COLORS["best"])]
    ):
        xs = [j + (i - 0.5) * (width + gap) for j in range(len(types))]
        values = [100 * data[t]["correct"].value for t in types]
        bars = ax.bar(xs, values, width, color=color, label=label, zorder=2)
        for bar, t in zip(bars, types):
            c = data[t]["correct"]
            ax.annotate(f"{c.hits}/{c.total}", (bar.get_x() + width / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, color=INK)
    ax.set_xticks(range(len(types)), [t.replace("_", " ") for t in types], color=INK_2, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)], color=INK_2, fontsize=8)
    ax.set_ylabel("answers judged correct", color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", ncols=2, bbox_to_anchor=(0, 1.08))
    ax.set_title(f"Correct answers by question type (dev): baseline vs {best_name}",
                 color=INK, fontsize=10, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def test_table(test_runs: dict[str, dict], names: list[str]) -> str:
    rows = ["| config | hit@5 | MRR | correct | faithful | refusal (unanswerable) |", "|---|---|---|---|---|---|"]
    for name in names:
        if name not in test_runs:
            continue
        a, r = test_runs[name]["aggregates"]["answer"], test_runs[name]["aggregates"]["retrieval"]
        rows.append(f"| {name} | {rate(r['hit@5'])} | {r['mrr']:.3f} | {rate(a['correct'])} "
                    f"| {rate(a['faithful'])} | {rate(a['refusal_on_unanswerable'])} |")
    return "\n".join(rows)


def build(best_name: str | None) -> str:
    dev = load_runs("dev")
    if "baseline" not in dev:
        raise FileNotFoundError("results/baseline__dev.json (a full judged run) is needed first.")
    order = config_order()
    best_name = best_name or pick_best(dev, order)
    if best_name not in dev:
        raise FileNotFoundError(f"no full dev run for {best_name}")

    n_dev = dev["baseline"]["aggregates"]["questions"]
    best_score = dev[best_name]["aggregates"]["answer"]["mean_score"]
    tied = [n for n in order if n in dev and n != best_name
            and dev[n]["aggregates"]["answer"]["mean_score"] == best_score]
    # Compare the baseline with the best change; if the baseline itself is best, with the runner-up.
    others = {n: r for n, r in dev.items() if n != "baseline"}
    compare = best_name if best_name != "baseline" else (pick_best(others, order) if others else None)

    parts = [
        "# Evaluation report",
        "_Generated by `python -m eval.report`. Do not edit by hand._",
        f"## Ablation (dev, {n_dev} questions)",
        ablation_table(dev, order),
        f"Best on dev: **{best_name}** (highest mean correctness score"
        + (f"; tied with {', '.join(tied)}, listed first in config order wins" if tied else "") + ").",
    ]
    if compare:
        label = "best change" if best_name == "baseline" else "best"
        parts += [f"## By question type (dev): baseline vs {compare} ({label})",
                  type_table(dev["baseline"], dev[compare], compare)]
        chart(dev["baseline"], dev[compare], compare, RESULTS_DIR / "accuracy_by_type.png")
        parts.append("![Correct answers by question type](accuracy_by_type.png)")

    test = load_runs("test")
    if test:
        n_test = next(iter(test.values()))["aggregates"]["questions"]
        parts += [f"## Test (run once, {n_test} questions)",
                  test_table(test, ["baseline"] + ([compare] if compare else [])),
                  f"With {n_test} test questions, one question is {100 / n_test:.1f} points; "
                  "differences of a few points are not meaningful."]

    for path in sorted(RESULTS_DIR.glob("judge_calibration__*.json")):
        cal = json.loads(path.read_text(encoding="utf-8"))
        kappa = f"{cal['cohen_kappa']:.2f}" if cal["cohen_kappa"] is not None else "n/a"
        parts += ["## Judge calibration",
                  f"{cal['judge_model']} vs hand labels on {cal['n']} dev answers ({cal['config']}): "
                  f"exact agreement {cal['exact_agreement']['display']}, "
                  f"correct-vs-not {cal['correct_vs_not_agreement']['display']}, Cohen's kappa {kappa}."]

    for path in sorted(RESULTS_DIR.glob("error_analysis__*.json")):
        ea = json.loads(path.read_text(encoding="utf-8"))
        rows = ["| category | count |", "|---|---|"] + [f"| {c} | {n} |" for c, n in ea["by_category"].items()]
        parts += [f"## Error analysis ({ea['config']}, dev, {ea['failures']} failure{'s' if ea['failures'] != 1 else ''})", "\n".join(rows)]

    report = "\n\n".join(parts) + "\n"
    (RESULTS_DIR / "report.md").write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--best", help="override the best config (default: highest mean dev score)")
    args = parser.parse_args(argv)
    try:
        print(build(args.best))
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"Wrote {RESULTS_DIR / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
