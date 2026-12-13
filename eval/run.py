"""Run one config on one split and write results/<config>__<split>.json.

    python -m eval.run --config configs/baseline.yaml --split dev
    python -m eval.run --config configs/baseline.yaml --split dev --retrieval-only
    python -m eval.run --config configs/baseline.yaml --split dev --limit 5

The test split is for the final run only: it must be a full run (no --limit,
no --retrieval-only), and once any results/<config>__test*.json exists,
running test again for that config is refused.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import rag
from eval import metrics
from eval.config import Config, load_config
from eval.corpus import DEFAULT_PDF_DIR, Corpus, load_corpus, make_chunker
from eval.judge import judge
from eval.llm import DailyQuotaExceeded, Gemini, Generated
from eval.retrieval import Retriever
from eval.schema import QUESTIONS_PATH, Question, load_questions

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = [line for line in git("status", "--porcelain").splitlines() if " results/" not in line]
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(dirty)}


def results_path(config: Config, split: str, limit: int | None, retrieval_only: bool) -> Path:
    suffix = (f"__limit{limit}" if limit else "") + ("__retrieval" if retrieval_only else "")
    return RESULTS_DIR / f"{config.name}__{split}{suffix}.json"


def test_split_refusal(config: Config, args: argparse.Namespace) -> str | None:
    if args.split != "test":
        return None
    if args.limit or args.retrieval_only:
        return "the test split only runs in full (no --limit, no --retrieval-only)."
    existing = sorted(RESULTS_DIR.glob(f"{config.name}__test*.json"))
    if existing:
        return f"{existing[0].name} exists. The test split is run once per config."
    return None


def build_retriever(config: Config, llm: Gemini, corpus: Corpus) -> Retriever:
    vectors = llm.embed_documents(config.embedding.model, [ch.text for ch in corpus.chunks])
    return Retriever(config, corpus.chunks, vectors)


def threshold_refusal(config: Config, hits) -> bool:
    if config.refusal is None:
        return False
    return not hits or hits[0].score < config.refusal.min_rerank_score


def evaluate(q: Question, config: Config, retriever: Retriever, llm: Gemini, retrieval_only: bool) -> dict:
    query_vector, embed_s = llm.embed_query(config.embedding.model, q.question)
    start = time.perf_counter()
    hits = retriever.retrieve(q.question, query_vector)
    # Embedding API time + local search (+ BM25, fusion and reranking when configured).
    retrieval_s = embed_s + (time.perf_counter() - start)

    k = config.retrieval.k
    pages = [(h.chunk.doc, h.chunk.page) for h in hits]
    record = {
        "id": q.id,
        "type": q.type,
        "question": q.question,
        "gold_answer": q.gold_answer,
        "gold_pages": [{"doc": g.doc, "page": g.page} for g in q.gold_pages],
        "retrieved": [
            {"chunk_id": h.chunk.chunk_id, "doc": h.chunk.doc, "page": h.chunk.page, "score": round(h.score, 6)}
            for h in hits
        ],
        "retrieval": None,
        "latency": {"retrieval_s": retrieval_s},
    }
    if config.rerank:
        record["top_rerank_score"] = hits[0].score if hits else None
    if q.answerable:
        gold = {(g.doc, g.page) for g in q.gold_pages}
        record["retrieval"] = {
            "first_gold_rank": metrics.first_relevant_rank(pages, gold),
            f"hit@{k}": metrics.hit_at_k(pages, gold, k),
            f"recall@{k}": metrics.recall_at_k(pages, gold, k),
            "reciprocal_rank": metrics.reciprocal_rank(pages, gold),
        }
    if retrieval_only:
        return record

    context = rag.build_context([(h.chunk.doc, h.chunk.text) for h in hits])
    gen_settings = None if config.generation.temperature is None else {"temperature": config.generation.temperature}
    refused_by_threshold = threshold_refusal(config, hits)
    if refused_by_threshold:  # answer without calling the LLM
        answer = Generated(rag.REFUSAL_TEXT, model_version="", input_tokens=0, output_tokens=0, latency_s=0.0)
    else:
        answer = llm.generate(config.generation.model, rag.build_prompt(context, q.question), gen_settings)
    verdict, judge_out = judge(llm, config.judge, q.question, q.gold_answer, context, answer.text)
    record.update(
        answer=answer.text,
        refusal_phrase_present=rag.REFUSAL_TEXT.lower() in answer.text.lower(),
        refused_by_threshold=refused_by_threshold,
        judge={**verdict.__dict__, "score": verdict.score},
        models={"generation": answer.model_version, "judge": judge_out.model_version},
        tokens={"input": answer.input_tokens, "output": answer.output_tokens},
        cost_usd={
            "generation": 0.0 if refused_by_threshold else answer.cost_usd(config.generation.model),
            "judge": judge_out.cost_usd(config.judge.model),
        },
    )
    record["latency"].update(generation_s=answer.latency_s, end_to_end_s=retrieval_s + answer.latency_s)
    return record


def aggregate(records: list[dict], k: int, retrieval_only: bool) -> dict:
    answerable = [r for r in records if r["retrieval"] is not None]
    unanswerable = [r for r in records if r["retrieval"] is None]
    out = {
        "questions": len(records),
        "retrieval": {
            "n": len(answerable),
            f"hit@{k}": metrics.Rate(sum(r["retrieval"][f"hit@{k}"] for r in answerable), len(answerable)).to_json(),
            f"recall@{k}": metrics.mean(r["retrieval"][f"recall@{k}"] for r in answerable),
            "mrr": metrics.mean(r["retrieval"]["reciprocal_rank"] for r in answerable),
        },
        "latency": {"retrieval": metrics.percentiles(r["latency"]["retrieval_s"] for r in records)},
    }
    if retrieval_only:
        return out

    counts = {label: sum(r["judge"]["correctness"] == label for r in records) for label in metrics.CORRECTNESS_SCORE}
    out["answer"] = {
        "correctness_counts": counts,
        "correct": metrics.Rate(counts["correct"], len(records)).to_json(),
        "mean_score": metrics.mean(r["judge"]["score"] for r in records),
        "faithful": metrics.Rate(sum(r["judge"]["faithful"] for r in records), len(records)).to_json(),
        "refusal_on_unanswerable": metrics.Rate(sum(r["judge"]["refused"] for r in unanswerable), len(unanswerable)).to_json(),
        "false_refusal_on_answerable": metrics.Rate(sum(r["judge"]["refused"] for r in answerable), len(answerable)).to_json(),
    }
    out["latency"]["end_to_end"] = metrics.percentiles(r["latency"]["end_to_end_s"] for r in records)
    gen_costs = [r["cost_usd"]["generation"] for r in records]
    judge_costs = [r["cost_usd"]["judge"] for r in records]
    out["cost_usd"] = {
        "per_query_generation": metrics.mean(gen_costs) if None not in gen_costs else None,
        "judge_total": sum(judge_costs) if None not in judge_costs else None,
        "note": "Estimated at paid-tier list prices; query embedding cost (tiny) not included.",
    }
    return out


def print_summary(result: dict) -> None:
    agg, k = result["aggregates"], result["config"]["retrieval"]["k"]
    r = agg["retrieval"]
    print(f"\n{result['config']['name']} on {result['split']}: {agg['questions']} questions")
    print(f"  hit@{k}      {r[f'hit@{k}']['display']}")
    if r["n"]:
        print(f"  recall@{k}   {r[f'recall@{k}']:.3f}")
        print(f"  MRR        {r['mrr']:.3f}")
    if "answer" in agg:
        a = agg["answer"]
        print(f"  correct    {a['correct']['display']}  (mean score {a['mean_score']:.3f})")
        print(f"  faithful   {a['faithful']['display']}")
        print(f"  refusal    {a['refusal_on_unanswerable']['display']} on unanswerable, "
              f"{a['false_refusal_on_answerable']['display']} false refusals")
        e2e = agg["latency"]["end_to_end"]
        print(f"  latency    p50 {e2e['p50_s']:.2f}s, p95 {e2e['p95_s']:.2f}s end to end")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    parser.add_argument("--retrieval-only", action="store_true", help="skip generation and judge")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    out_path = results_path(config, args.split, args.limit, args.retrieval_only)
    if refusal := test_split_refusal(config, args):
        print(f"REFUSED: {refusal}")
        return 1

    if config.refusal and config.refusal.min_rerank_score is None:
        print(f"REFUSED: {config.name} has no refusal threshold yet; run `python -m eval.tune_refusal`.")
        return 1

    c = config.chunking
    corpus = load_corpus(args.pdf_dir, make_chunker(c.unit, c.size, c.overlap))
    print(f"Corpus: {len(corpus.page_counts)} PDFs, {len(corpus.chunks)} chunks")
    # Checked against the corpus before any paid call, so a typo'd gold page fails here.
    questions = load_questions(args.split, args.questions, corpus)[: args.limit]
    if not questions:
        print(f"No {args.split} questions in {args.questions}.")
        return 1

    llm = Gemini()
    try:
        retriever = build_retriever(config, llm, corpus)
        records = []
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q.id}")
            records.append(evaluate(q, config, retriever, llm, args.retrieval_only))
    except DailyQuotaExceeded as e:
        print(f"STOPPED: {e}")
        return 1

    result = {
        "config": json.loads(json.dumps(config, default=lambda o: o.__dict__)),
        "split": args.split,
        "retrieval_only": args.retrieval_only,
        "limit": args.limit,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "models": sorted({v for r in records for v in r.get("models", {}).values() if v}),
        "corpus_chunks": len(retriever.chunks),
        "aggregates": aggregate(records, config.retrieval.k, args.retrieval_only),
        "questions": records,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(result)
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
