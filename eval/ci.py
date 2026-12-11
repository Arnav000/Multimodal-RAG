"""CI regression gate: retrieval-only hit@5 on a fixed dev subset, no API calls.

    python -m eval.ci snapshot   # locally, with GEMINI_API_KEY: freeze subset, embeddings, baseline
    python -m eval.ci check      # in CI: offline replay, fail if hit@5 drops more than the margin

The snapshot copies only the embeddings the gate needs (baseline chunks and the
subset's queries) into eval/ci_snapshot/embeddings.sqlite, which is committed. CI then
needs no key and costs nothing. If a PR changes chunking or the subset's
questions, an embedding is missing and the check fails with instructions to
re-run the snapshot, rather than silently calling the API.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from eval import metrics
from eval.config import load_config
from eval.corpus import DEFAULT_PDF_DIR, load_corpus, make_chunker
from eval.llm import CacheMiss, Gemini, cache_key
from eval.retrieval import Retriever
from eval.run import evaluate, git_state
from eval.schema import QUESTIONS_PATH, load_questions

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_DIR = Path(__file__).resolve().parent / "ci_snapshot"
CONFIG_PATH = REPO_ROOT / "configs" / "baseline.yaml"
SUBSET_SIZE = 20
MARGIN_POINTS = 5.0  # fail if hit@5 falls more than this many percentage points
SEED = 0


def snapshot_paths(ci_dir: Path) -> tuple[Path, Path]:
    return ci_dir / "baseline.json", ci_dir / "embeddings.sqlite"


def retrieval_hits(llm: Gemini, questions, pdf_dir: Path) -> tuple[metrics.Rate, float, list[str]]:
    config = load_config(CONFIG_PATH)
    c = config.chunking
    corpus = load_corpus(pdf_dir, make_chunker(c.unit, c.size, c.overlap))
    vectors = llm.embed_documents(config.embedding.model, [ch.text for ch in corpus.chunks])
    retriever = Retriever(config, corpus.chunks, vectors)
    records = [evaluate(q, config, retriever, llm, retrieval_only=True) for q in questions]
    hits = metrics.Rate(sum(r["retrieval"]["hit@5"] for r in records), len(records))
    mrr = metrics.mean(r["retrieval"]["reciprocal_rank"] for r in records)
    return hits, mrr, [ch.text for ch in corpus.chunks]


def snapshot(questions_path: Path, pdf_dir: Path, ci_dir: Path, llm: Gemini | None = None) -> int:
    config = load_config(CONFIG_PATH)
    answerable = sorted((q for q in load_questions("dev", questions_path) if q.answerable), key=lambda q: q.id)
    if not answerable:
        print("ERROR: no answerable dev questions yet.")
        return 1
    subset = sorted(random.Random(SEED).sample(answerable, min(SUBSET_SIZE, len(answerable))), key=lambda q: q.id)

    llm = llm or Gemini()
    hits, mrr, chunk_texts = retrieval_hits(llm, subset, pdf_dir)

    ci_dir.mkdir(parents=True, exist_ok=True)
    baseline_path, cache_path = snapshot_paths(ci_dir)
    cache_path.unlink(missing_ok=True)
    frozen = Gemini(cache_path=cache_path, offline=True)
    model = config.embedding.model
    keys = [cache_key("embed", model, t) for t in dict.fromkeys(chunk_texts)]
    keys += [cache_key("embed_query", model, q.question) for q in subset]
    llm.copy_to(frozen, keys)
    frozen.close()

    baseline_path.write_text(json.dumps({
        "config": config.name,
        "ids": [q.id for q in subset],
        "hit@5": hits.to_json(),
        "mrr": mrr,
        "margin_points": MARGIN_POINTS,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
    }, indent=2), encoding="utf-8")
    print(f"CI snapshot: {len(subset)} dev questions, hit@5 {hits}, MRR {mrr:.3f}")
    print(f"Commit {baseline_path} and {cache_path}.")
    return 0


def check(questions_path: Path, pdf_dir: Path, ci_dir: Path) -> int:
    baseline_path, cache_path = snapshot_paths(ci_dir)
    if not baseline_path.exists():
        print("::warning::No CI snapshot yet; the retrieval gate is skipped. Run `python -m eval.ci snapshot`.")
        return 0
    stored = json.loads(baseline_path.read_text(encoding="utf-8"))
    by_id = {q.id: q for q in load_questions("dev", questions_path)}
    missing = [i for i in stored["ids"] if i not in by_id]
    if missing:
        print(f"::error::Subset questions removed or renamed: {missing}. Re-run `python -m eval.ci snapshot`.")
        return 1

    llm = Gemini(cache_path=cache_path, offline=True)
    try:
        hits, mrr, _ = retrieval_hits(llm, [by_id[i] for i in stored["ids"]], pdf_dir)
    except CacheMiss:
        print("::error::An embedding the gate needs is not in eval/ci_snapshot/embeddings.sqlite, so chunking or the "
              "subset's question text changed. If intended, run `python -m eval.ci snapshot` with your "
              "API key and commit eval/ci_snapshot/.")
        return 1
    finally:
        llm.close()

    base = stored["hit@5"]
    drop = 100 * (base["value"] - hits.value)
    ok = drop <= stored["margin_points"]
    summary = (f"Retrieval gate ({stored['config']}, {hits.total} dev questions): hit@5 {hits} vs stored "
               f"{base['display']} (drop {drop:+.1f} points, margin {stored['margin_points']}); "
               f"MRR {mrr:.3f} vs {stored['mrr']:.3f}. {'PASS' if ok else 'FAIL'}")
    print(summary if ok else f"::error::{summary}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(summary + "\n")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["snapshot", "check"])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--ci-dir", type=Path, default=CI_DIR)
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        return snapshot(args.questions, args.pdf_dir, args.ci_dir)
    return check(args.questions, args.pdf_dir, args.ci_dir)


if __name__ == "__main__":
    sys.exit(main())
