"""Check the LLM judge against your own labels.

    python -m eval.judge_calibration export --config baseline   # writes a CSV for you to label
    python -m eval.judge_calibration score  --config baseline   # agreement, kappa, disagreements

The export leaves the judge's labels out of the CSV, so your labels are blind
and can't be anchored by the judge's. Fill human_label with correct, partial
or wrong. The score step writes results/judge_calibration__<config>.json,
which the report and README use.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from eval.metrics import CORRECTNESS_SCORE, Rate

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
LABELS = tuple(CORRECTNESS_SCORE)
COLUMNS = ["id", "type", "question", "gold_answer", "system_answer", "human_label", "human_notes"]
SAMPLE_SEED = 0


def paths(config: str) -> tuple[Path, Path, Path]:
    return (
        RESULTS_DIR / f"{config}__dev.json",
        RESULTS_DIR / f"judge_calibration__{config}.csv",
        RESULTS_DIR / f"judge_calibration__{config}.json",
    )


def load_records(results_path: Path) -> list[dict]:
    if not results_path.exists():
        raise FileNotFoundError(f"{results_path.name} not found; run eval.run on dev first.")
    result = json.loads(results_path.read_text(encoding="utf-8"))
    if result["retrieval_only"] or result["limit"]:
        raise ValueError(f"{results_path.name} is not a full judged run.")
    return result["questions"]


def read_csv(path: Path) -> list[dict]:
    # Excel may re-save as UTF-8 with a BOM or as Windows-1252; accept both.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(newline="", encoding=encoding) as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}; save it as CSV UTF-8")


def export(config: str, n: int) -> int:
    results_path, csv_path, _ = paths(config)
    if csv_path.exists() and any(r.get("human_label", "").strip() for r in read_csv(csv_path)):
        print(f"REFUSED: {csv_path.name} already has your labels. Delete it yourself to re-export.")
        return 1
    records = load_records(results_path)
    sample = random.Random(SAMPLE_SEED).sample(records, min(n, len(records)))
    sample.sort(key=lambda r: r["id"])
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in sample:
            writer.writerow({
                "id": r["id"], "type": r["type"], "question": r["question"],
                "gold_answer": r["gold_answer"], "system_answer": r["answer"],
                "human_label": "", "human_notes": "",
            })
    print(f"Wrote {len(sample)} answers to {csv_path}")
    print(f"Fill human_label with one of {', '.join(LABELS)} (use the same rubric as eval/judge.py).")
    return 0


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    human, judge = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(human[label] * judge[label] for label in LABELS) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score(config: str) -> int:
    results_path, csv_path, out_path = paths(config)
    judged = {r["id"]: r for r in load_records(results_path)}
    rows = read_csv(csv_path)
    errors, pairs, disagreements = [], [], []
    for row in rows:
        label = row["human_label"].strip().lower()
        if label not in LABELS:
            errors.append(f"{row['id']}: human_label {row['human_label']!r} not in {LABELS}")
            continue
        if row["id"] not in judged:
            errors.append(f"{row['id']}: not in {results_path.name}")
            continue
        judge_label = judged[row["id"]]["judge"]["correctness"]
        pairs.append((label, judge_label))
        if label != judge_label:
            disagreements.append({
                "id": row["id"], "human": label, "judge": judge_label,
                "judge_reason": judged[row["id"]]["judge"]["reason"], "human_notes": row["human_notes"],
            })
    if errors:
        print("\n".join(f"ERROR: {e}" for e in errors))
        return 1

    exact = Rate(sum(h == j for h, j in pairs), len(pairs))
    binary = Rate(sum((h == "correct") == (j == "correct") for h, j in pairs), len(pairs))
    kappa = cohen_kappa(pairs)
    confusion = {h: {j: sum(p == (h, j) for p in pairs) for j in LABELS} for h in LABELS}
    out = {
        "config": config,
        "judge_model": json.loads(results_path.read_text(encoding="utf-8"))["config"]["judge"]["model"],
        "n": len(pairs),
        "exact_agreement": exact.to_json(),
        "correct_vs_not_agreement": binary.to_json(),
        "cohen_kappa": kappa,
        "confusion_human_rows_judge_cols": confusion,
        "disagreements": disagreements,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Judge vs human on {len(pairs)} dev answers ({config})")
    print(f"  exact agreement        {exact}")
    print(f"  correct-vs-not         {binary}")
    print(f"  Cohen's kappa          {kappa:.3f}" if kappa is not None else "  Cohen's kappa          n/a")
    print("\n  human \\ judge   " + "  ".join(f"{j:>8}" for j in LABELS))
    for h in LABELS:
        print(f"  {h:<15} " + "  ".join(f"{confusion[h][j]:>8}" for j in LABELS))
    for d in disagreements:
        print(f"\n  {d['id']}: you said {d['human']}, judge said {d['judge']}")
        print(f"    judge's reason: {d['judge_reason']}")
    print(f"\nWrote {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["export", "score"])
    parser.add_argument("--config", default="baseline", help="config name, e.g. baseline")
    parser.add_argument("--n", type=int, default=30, help="answers to export")
    args = parser.parse_args(argv)
    try:
        return export(args.config, args.n) if args.command == "export" else score(args.config)
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
