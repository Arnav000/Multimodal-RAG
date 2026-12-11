"""List every dev failure of one config with a suggested cause, for you to confirm.

    python -m eval.error_analysis export    --config hybrid_rerank
    python -m eval.error_analysis summarize --config hybrid_rerank

A failure is any answer the judge did not grade "correct". Suggestions:
  retrieval_miss    answerable, and no retrieved chunk is on a gold page
  generation_error  the gold page was retrieved (or there was nothing to
                    retrieve, for unanswerable) and the answer is still wrong
  bad_question      never suggested; set it when the eval item itself is wrong,
                    and describe the fix in fix_note so the change is logged
Fill confirmed_category for every row, then summarize.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from eval.judge_calibration import read_csv
from eval.schema import TYPES

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
CATEGORIES = ("retrieval_miss", "generation_error", "bad_question")
COLUMNS = [
    "id", "type", "question", "gold_answer", "answer", "judge_correctness", "judge_reason",
    "gold_pages", "retrieved_pages", "first_gold_rank", "suggested_category", "suggestion_reason",
    "confirmed_category", "fix_note",
]


def pages(items: list[dict]) -> str:
    return "; ".join(f"{i['doc']} p{i['page']}" for i in items)


def suggest(q: dict) -> tuple[str, str]:
    if q["retrieval"] is None:
        return "generation_error", "unanswerable question was answered instead of refused"
    if q["retrieval"]["first_gold_rank"] is None:
        return "retrieval_miss", "no retrieved chunk is on a gold page"
    if q.get("refused_by_threshold"):
        return "generation_error", (f"gold page retrieved at rank {q['retrieval']['first_gold_rank']} "
                                    "but the reranker threshold refused")
    return "generation_error", f"gold page retrieved at rank {q['retrieval']['first_gold_rank']}"


def paths(config: str) -> tuple[Path, Path, Path]:
    return (RESULTS_DIR / f"{config}__dev.json", RESULTS_DIR / f"error_analysis__{config}.csv",
            RESULTS_DIR / f"error_analysis__{config}.json")


def export(config: str) -> int:
    results_path, csv_path, _ = paths(config)
    if csv_path.exists() and any(r.get("confirmed_category", "").strip() for r in read_csv(csv_path)):
        print(f"REFUSED: {csv_path.name} already has confirmed categories. Delete it yourself to re-export.")
        return 1
    result = json.loads(results_path.read_text(encoding="utf-8"))
    failures = [q for q in result["questions"] if q["judge"]["correctness"] != "correct"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for q in failures:
            category, why = suggest(q)
            writer.writerow({
                "id": q["id"], "type": q["type"], "question": q["question"], "gold_answer": q["gold_answer"],
                "answer": q["answer"], "judge_correctness": q["judge"]["correctness"],
                "judge_reason": q["judge"]["reason"], "gold_pages": pages(q["gold_pages"]),
                "retrieved_pages": pages(q["retrieved"]),
                "first_gold_rank": (q["retrieval"] or {}).get("first_gold_rank") or "",
                "suggested_category": category, "suggestion_reason": why,
                "confirmed_category": "", "fix_note": "",
            })
    counts = Counter(suggest(q)[0] for q in failures)
    print(f"{len(failures)} failures of {len(result['questions'])} dev questions written to {csv_path}")
    print("Suggested: " + ", ".join(f"{c} {counts[c]}" for c in CATEGORIES if counts[c]))
    print("Fill confirmed_category (retrieval_miss, generation_error or bad_question) for every row.")
    return 0


def summarize(config: str) -> int:
    _, csv_path, out_path = paths(config)
    rows = read_csv(csv_path)
    bad = [r["id"] for r in rows if r["confirmed_category"].strip() not in CATEGORIES]
    if bad:
        print(f"ERROR: confirmed_category missing or invalid for {len(bad)} row(s): {', '.join(bad)}")
        return 1
    missing_fix = [r["id"] for r in rows if r["confirmed_category"].strip() == "bad_question" and not r["fix_note"].strip()]
    if missing_fix:
        print(f"ERROR: bad_question rows need a fix_note: {', '.join(missing_fix)}")
        return 1

    by_category = Counter(r["confirmed_category"].strip() for r in rows)
    by_type = {t: {c: sum(r["type"] == t and r["confirmed_category"].strip() == c for r in rows)
                   for c in CATEGORIES} for t in TYPES if any(r["type"] == t for r in rows)}
    agreed = sum(r["confirmed_category"].strip() == r["suggested_category"] for r in rows)
    out = {
        "config": config,
        "failures": len(rows),
        "by_category": {c: by_category[c] for c in CATEGORIES},
        "by_type": by_type,
        "suggestion_agreement": {"agreed": agreed, "total": len(rows)},
        "question_fixes": [{"id": r["id"], "fix": r["fix_note"]} for r in rows
                           if r["confirmed_category"].strip() == "bad_question"],
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{len(rows)} failures ({config}, dev)")
    for c in CATEGORIES:
        print(f"  {c:<17} {by_category[c]}")
    print(f"\n  {'type':<15}" + "".join(f"{c:>18}" for c in CATEGORIES))
    for t, counts in by_type.items():
        print(f"  {t:<15}" + "".join(f"{counts[c]:>18}" for c in CATEGORIES))
    for fix in out["question_fixes"]:
        print(f"\n  fix logged for {fix['id']}: {fix['fix']}")
    print(f"\nWrote {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["export", "summarize"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    try:
        return export(args.config) if args.command == "export" else summarize(args.config)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
