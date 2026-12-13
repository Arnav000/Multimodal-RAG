"""Builders for fake results files, shaped like eval.run's output."""

import json


def record(qid, qtype="single_fact", correctness="correct", gold_rank=1, refused=False, faithful=True, latency=1.0):
    answerable = qtype != "unanswerable"
    score = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}[correctness]
    return {
        "id": qid, "type": qtype, "question": f"Question {qid}?",
        "gold_answer": "answer" if answerable else "NOT_IN_DOCS",
        "gold_pages": [{"doc": "a.pdf", "page": 1}] if answerable else [],
        "retrieved": [{"chunk_id": "a.pdf::p1::c0", "doc": "a.pdf", "page": 1, "score": 0.9}],
        "retrieval": {
            "first_gold_rank": gold_rank, "hit@5": gold_rank is not None, "recall@5": 1.0 if gold_rank else 0.0,
            "reciprocal_rank": 1 / gold_rank if gold_rank else 0.0,
        } if answerable else None,
        "latency": {"retrieval_s": 0.1 * latency, "generation_s": latency, "end_to_end_s": 1.1 * latency},
        "answer": f"Answer to {qid}",
        "refusal_phrase_present": refused,
        "judge": {"refused": refused, "correctness": correctness, "faithful": faithful,
                  "unsupported_claim": "", "reason": f"reason {qid}", "score": score},
        "models": {"generation": "gen", "judge": "judge"},
        "tokens": {"input": 1000, "output": 100},
        "cost_usd": {"generation": 0.001, "judge": 0.002},
    }


def write_result(results_dir, config, split, records, retrieval_only=False, limit=None):
    from eval.run import aggregate

    results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "config": {"name": config, "retrieval": {"k": 5}, "judge": {"model": "judge-model"}},
        "split": split, "retrieval_only": retrieval_only, "limit": limit,
        "timestamp": "2026-12-12T00:00:00+00:00", "git": {"commit": "abc", "dirty": False},
        "models": ["gen", "judge"], "corpus_chunks": 10,
        "aggregates": aggregate(records, 5, retrieval_only), "questions": records,
    }
    suffix = (f"__limit{limit}" if limit else "") + ("__retrieval" if retrieval_only else "")
    path = results_dir / f"{config}__{split}{suffix}.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    return path
