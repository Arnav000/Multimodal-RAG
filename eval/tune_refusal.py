"""Tune the refusal threshold for hybrid_rerank_refuse on the dev split.

    python -m eval.tune_refusal                 # show the sweep
    python -m eval.tune_refusal --write         # also write the best value into the config

It replays the hybrid_rerank dev run instead of calling any API. Refusing
changes only questions whose top reranker score is below the threshold; every
other answer is identical, because the prompt and the cache are identical.
Scoring per question:
  refused and unanswerable -> 1 (correct refusal)
  refused and answerable   -> 0 (lost answer)
  answered                 -> the judge's score from the hybrid_rerank run
The best threshold maximises mean score. Ties go to the lowest threshold,
which refuses least. Only dev results are read, never test.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from eval.metrics import Rate

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CONFIGS_DIR = REPO_ROOT / "configs"
TARGET = "hybrid_rerank_refuse"


def candidate_thresholds(scores: list[float]) -> list[float]:
    """0 (never refuse) plus midpoints between neighbouring observed top scores."""
    ordered = sorted(set(scores))
    return [0.0] + [round((a + b) / 2, 4) for a, b in zip(ordered, ordered[1:])]


def simulate(records: list[dict], threshold: float) -> dict:
    scores, correct_refusals, false_refusals = [], 0, 0
    unanswerable = sum(r["retrieval"] is None for r in records)
    for r in records:
        if r["top_rerank_score"] is not None and r["top_rerank_score"] >= threshold:
            scores.append(r["judge"]["score"])
            continue
        if r["retrieval"] is None:
            scores.append(1.0)
            correct_refusals += 1
        else:
            scores.append(0.0)
            false_refusals += 1
    return {
        "threshold": threshold,
        "mean_score": sum(scores) / len(scores),
        "threshold_refusals_on_unanswerable": Rate(correct_refusals, unanswerable),
        "threshold_refusals_on_answerable": Rate(false_refusals, len(records) - unanswerable),
    }


def best(sweep: list[dict]) -> dict:
    return max(sweep, key=lambda s: (s["mean_score"], -s["threshold"]))


def write_threshold(config_path: Path, threshold: float, source: str) -> None:
    text = config_path.read_text(encoding="utf-8")
    new, n = re.subn(
        r"min_rerank_score:.*",
        f"min_rerank_score: {threshold}   # tuned on dev by eval.tune_refusal from {source}",
        text,
    )
    if n != 1:
        raise ValueError(f"expected one min_rerank_score line in {config_path.name}")
    config_path.write_text(new, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-config", default="hybrid_rerank", help="dev run to replay")
    parser.add_argument("--write", action="store_true", help=f"write the best threshold into configs/{TARGET}.yaml")
    args = parser.parse_args(argv)

    source = RESULTS_DIR / f"{args.from_config}__dev.json"
    if not source.exists():
        print(f"ERROR: {source.name} not found; run eval.run --config configs/{args.from_config}.yaml --split dev first.")
        return 1
    result = json.loads(source.read_text(encoding="utf-8"))
    if result["retrieval_only"] or result["limit"]:
        print(f"ERROR: {source.name} is not a full judged run.")
        return 1
    records = result["questions"]
    if any("top_rerank_score" not in r for r in records):
        print(f"ERROR: {source.name} has no reranker scores; is {args.from_config} a rerank config?")
        return 1

    sweep = [simulate(records, t) for t in candidate_thresholds([r["top_rerank_score"] or 0.0 for r in records])]
    chosen = best(sweep)
    print(f"Replaying {source.name} ({len(records)} dev questions)\n")
    print(f"{'threshold':>9}  {'mean score':>10}  {'refused unanswerable':>22}  {'refused answerable':>20}")
    for s in sweep:
        mark = "  <- best" if s is chosen else ""
        print(f"{s['threshold']:>9.4f}  {s['mean_score']:>10.3f}  "
              f"{str(s['threshold_refusals_on_unanswerable']):>22}  {str(s['threshold_refusals_on_answerable']):>20}{mark}")
    print(f"\nBest threshold {chosen['threshold']} (mean score {chosen['mean_score']:.3f}, "
          f"no refusal {sweep[0]['mean_score']:.3f}).")
    print(f"With ~{len(records)} dev questions this is easy to overfit; prefer a threshold whose neighbours score about as well.")
    if args.write:
        write_threshold(CONFIGS_DIR / f"{TARGET}.yaml", chosen["threshold"], source.name)
        print(f"Wrote it to configs/{TARGET}.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
