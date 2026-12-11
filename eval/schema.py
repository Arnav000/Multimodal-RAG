"""Eval question schema and validator.

    python -m eval.schema                  # validate eval/questions.jsonl against eval/corpus/
    python -m eval.schema --no-corpus      # schema checks only (no PDFs needed)

Gold evidence is a list of (doc, page) pairs, not chunk ids. Chunk ids change
whenever chunking changes, so a page-level label is the only one that stays
valid across every ablation config. A retrieved chunk is a hit if its
(doc, page) is in the question's gold_pages.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from eval.corpus import DEFAULT_PDF_DIR, Corpus, load_corpus

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.jsonl"

TYPES = ("single_fact", "paraphrased", "multi_chunk", "numeric_table", "unanswerable")
SPLITS = ("dev", "test")
SOURCES = ("handwritten", "llm_assisted")
NOT_IN_DOCS = "NOT_IN_DOCS"
EXAMPLE_PREFIX = "EXAMPLE_"
SPLIT_TARGETS = {"dev": 50, "test": 30}

FIELDS = {
    "id": str,
    "question": str,
    "gold_answer": str,
    "gold_pages": list,
    "type": str,
    "split": str,
    "source": str,
}
OPTIONAL_FIELDS = {"notes": str}


@dataclass(frozen=True)
class GoldPage:
    doc: str
    page: int  # 1-based


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    gold_answer: str
    gold_pages: tuple[GoldPage, ...]
    type: str
    split: str
    source: str
    notes: str = ""

    @property
    def is_example(self) -> bool:
        return self.id.startswith(EXAMPLE_PREFIX)

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


@dataclass
class Report:
    errors: list[str]
    warnings: list[str]
    questions: list[Question]

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_row(row: object, where: str) -> list[str]:
    if not isinstance(row, dict):
        return [f"{where}: each line must be a JSON object"]
    errs = []
    for name, kind in FIELDS.items():
        if name not in row:
            errs.append(f"{where}: missing field '{name}'")
        elif not isinstance(row[name], kind):
            errs.append(f"{where}: '{name}' must be {kind.__name__}")
    for name, kind in OPTIONAL_FIELDS.items():
        if name in row and not isinstance(row[name], kind):
            errs.append(f"{where}: '{name}' must be {kind.__name__}")
    unknown = set(row) - set(FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        errs.append(f"{where}: unknown field(s) {sorted(unknown)} (typo?)")
    if errs:
        return errs

    for name, allowed in (("type", TYPES), ("split", SPLITS), ("source", SOURCES)):
        if row[name] not in allowed:
            errs.append(f"{where}: {name} '{row[name]}' not in {allowed}")
    if not row["id"].strip():
        errs.append(f"{where}: id is empty")
    if not row["question"].strip():
        errs.append(f"{where}: question is empty")

    for j, ref in enumerate(row["gold_pages"]):
        ok = (
            isinstance(ref, dict)
            and set(ref) == {"doc", "page"}
            and isinstance(ref["doc"], str)
            and type(ref["page"]) is int
            and ref["page"] >= 1
        )
        if not ok:
            errs.append(
                f'{where}: gold_pages[{j}] must be {{"doc": "<file>.pdf", "page": <int >= 1>}}'
            )

    if row["type"] == "unanswerable":
        if row["gold_answer"] != NOT_IN_DOCS:
            errs.append(f"{where}: unanswerable needs gold_answer \"{NOT_IN_DOCS}\"")
        if row["gold_pages"]:
            errs.append(f"{where}: unanswerable needs gold_pages []")
    else:
        if row["gold_answer"] == NOT_IN_DOCS:
            errs.append(f"{where}: \"{NOT_IN_DOCS}\" is only for type unanswerable")
        if not row["gold_answer"].strip():
            errs.append(f"{where}: gold_answer is empty")
        if not row["gold_pages"]:
            errs.append(f"{where}: answerable question needs at least one gold page")
    return errs


def _to_question(row: dict) -> Question:
    return Question(
        id=row["id"],
        question=row["question"],
        gold_answer=row["gold_answer"],
        gold_pages=tuple(GoldPage(r["doc"], r["page"]) for r in row["gold_pages"]),
        type=row["type"],
        split=row["split"],
        source=row["source"],
        notes=row.get("notes", ""),
    )


def _check_against_corpus(q: Question, corpus: Corpus) -> list[str]:
    errs = []
    with_text = corpus.pages_with_text()
    for g in q.gold_pages:
        n_pages = corpus.page_counts.get(g.doc)
        if n_pages is None:
            errs.append(f"{q.id}: doc '{g.doc}' is not in {corpus.pdf_dir}")
        elif g.page > n_pages:
            errs.append(f"{q.id}: {g.doc} has {n_pages} pages, gold page is {g.page}")
        elif (g.doc, g.page) not in with_text:
            # Production only indexes text; an image-only page can never be retrieved.
            errs.append(f"{q.id}: {g.doc} page {g.page} has no extractable text")
    return errs


def validate(path: Path = QUESTIONS_PATH, corpus: Corpus | None = None) -> Report:
    errors, warnings, questions = [], [], []
    seen_ids: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"line {lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"{where}: invalid JSON ({e.msg})")
            continue
        row_errors = _check_row(row, where)
        if row_errors:
            errors.extend(row_errors)
            continue
        q = _to_question(row)
        if q.id in seen_ids:
            errors.append(f"{where}: duplicate id '{q.id}' (first at {seen_ids[q.id]})")
        seen_ids.setdefault(q.id, where)
        if q.is_example:
            continue
        key = " ".join(q.question.lower().split())
        if key in seen_text:
            warnings.append(f"{q.id}: same question text as {seen_text[key]}")
        seen_text.setdefault(key, q.id)
        if corpus is not None:
            errors.extend(_check_against_corpus(q, corpus))
        questions.append(q)
    return Report(errors, warnings, questions)


def load_questions(split: str, path: Path = QUESTIONS_PATH, corpus: Corpus | None = None) -> list[Question]:
    """Questions for one split, EXAMPLE_* rows excluded. Refuses an invalid file."""
    report = validate(path, corpus)
    if not report.ok:
        raise ValueError(f"{path} is invalid: {report.errors[0]} (run `python -m eval.schema` for all errors)")
    return [q for q in report.questions if q.split == split]


def count_table(questions: list[Question]) -> str:
    counts = Counter((q.type, q.split) for q in questions)
    totals = Counter(q.split for q in questions)
    width = max(len(t) for t in TYPES)
    lines = [f"{'type':<{width}}  " + "  ".join(f"{s:>5}" for s in SPLITS)]
    for t in TYPES:
        lines.append(f"{t:<{width}}  " + "  ".join(f"{counts[t, s]:>5}" for s in SPLITS))
    lines.append(f"{'total':<{width}}  " + "  ".join(f"{totals[s]:>5}" for s in SPLITS))
    lines.append(f"{'target':<{width}}  " + "  ".join(f"{SPLIT_TARGETS[s]:>5}" for s in SPLITS))
    sources = Counter(q.source for q in questions)
    lines.append("source: " + ", ".join(f"{s} {sources[s]}" for s in SOURCES))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument(
        "--no-corpus", action="store_true", help="skip checking gold pages against the PDFs"
    )
    args = parser.parse_args(argv)

    corpus = None
    if not args.no_corpus:
        try:
            corpus = load_corpus(args.pdf_dir)
        except FileNotFoundError as e:
            print(f"ERROR: {e}\n(use --no-corpus to check the schema only)")
            return 1

    report = validate(args.questions, corpus)
    for w in report.warnings:
        print(f"WARNING: {w}")
    for e in report.errors:
        print(f"ERROR: {e}")
    print()
    print(count_table(report.questions))
    print()
    if report.ok:
        scope = "schema only" if corpus is None else f"checked against {len(corpus.page_counts)} PDFs"
        print(f"OK: {len(report.questions)} questions valid ({scope}).")
        return 0
    print(f"FAILED: {len(report.errors)} error(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
