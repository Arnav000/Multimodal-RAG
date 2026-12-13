import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest

import rag
from eval import metrics, run
from eval.config import load_config
from eval.judge import parse_verdict
from eval.llm import Gemini

REPO = Path(__file__).resolve().parents[2]
PAGES = [
    "Cache memory sits between the CPU and main memory RAM.",
    "OLAP roll up aggregates data to a higher level in the data cube.",
    "Ridge regression adds an L2 penalty to shrink coefficients.",
]


def bag_of_words(text, dim=64):
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", " ").replace(".", " ").split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return v + 1e-3


class FakeModels:
    def __init__(self):
        self.calls = {"embed": 0, "generate": 0}

    def embed_content(self, model, contents):
        self.calls["embed"] += 1
        texts = contents if isinstance(contents, list) else [contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=bag_of_words(t).tolist()) for t in texts])

    def generate_content(self, model, contents, config=None):
        self.calls["generate"] += 1
        if config is not None:  # the judge asks for JSON
            refused = "I don't know" in contents.split("SYSTEM ANSWER:")[1]
            text = json.dumps({"refused": refused, "correctness": "correct", "faithful": True,
                               "unsupported_claim": "", "reason": "ok"})
        elif "transistor" not in contents.split("USER QUESTION:")[1]:
            text = "Between the CPU and RAM."
        else:
            text = rag.REFUSAL_TEXT
        usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=50)
        return SimpleNamespace(text=text, model_version=f"{model}-fake", usage_metadata=usage)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "corpus"
    pdf_dir.mkdir()
    doc = pymupdf.open()
    for text in PAGES:
        doc.new_page().insert_text((72, 72), text, fontsize=10)
    doc.save(pdf_dir / "notes.pdf")
    questions = tmp_path / "q.jsonl"
    rows = [
        {"id": "d1", "question": "Where does cache memory sit?", "gold_answer": "Between CPU and RAM",
         "gold_pages": [{"doc": "notes.pdf", "page": 1}], "type": "single_fact", "split": "dev", "source": "handwritten"},
        {"id": "d2", "question": "What does OLAP roll up do?", "gold_answer": "Aggregates to a higher level",
         "gold_pages": [{"doc": "notes.pdf", "page": 2}], "type": "paraphrased", "split": "dev", "source": "handwritten"},
        {"id": "d3", "question": "Who invented the transistor?", "gold_answer": "NOT_IN_DOCS",
         "gold_pages": [], "type": "unanswerable", "split": "dev", "source": "handwritten"},
        {"id": "t1", "question": "What penalty does ridge regression add?", "gold_answer": "L2",
         "gold_pages": [{"doc": "notes.pdf", "page": 3}], "type": "single_fact", "split": "test", "source": "handwritten"},
    ]
    questions.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    fake = FakeModels()
    client = SimpleNamespace(models=fake)
    monkeypatch.setattr(run, "Gemini", lambda: Gemini(client=client, cache_path=tmp_path / "cache.sqlite"))
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path / "results")
    args = ["--config", str(REPO / "configs" / "baseline.yaml"), "--questions", str(questions), "--pdf-dir", str(pdf_dir)]
    return SimpleNamespace(args=args, fake=fake, results=tmp_path / "results")


def test_baseline_config_matches_the_app():
    c = load_config(REPO / "configs" / "baseline.yaml")
    assert (c.chunking.size, c.chunking.overlap) == (500, 50)  # rag.chunk_text defaults
    assert c.embedding.model == rag.EMBED_MODEL
    assert c.generation.model == rag.GENERATION_MODEL
    assert c.retrieval.k == rag.TOP_K
    assert c.generation.temperature is None


def test_config_rejects_typos(tmp_path):
    text = (REPO / "configs" / "baseline.yaml").read_text().replace("  k: 5", "  top_k: 5")
    bad = tmp_path / "baseline.yaml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="top_k"):
        load_config(bad)


def test_metrics():
    retrieved = [("a", 3), ("a", 1), ("b", 2), ("a", 1)]
    gold = {("a", 1), ("c", 9)}
    assert metrics.first_relevant_rank(retrieved, gold) == 2
    assert metrics.hit_at_k(retrieved, gold, 1) is False
    assert metrics.hit_at_k(retrieved, gold, 2) is True
    assert metrics.recall_at_k(retrieved, gold, 5) == 0.5
    assert metrics.reciprocal_rank(retrieved, gold) == 0.5
    assert str(metrics.Rate(24, 30)) == "24/30 (80.0%)"


def test_judge_forces_unanswerable_consistency():
    text = json.dumps({"refused": False, "correctness": "correct", "faithful": True, "unsupported_claim": "", "reason": ""})
    assert parse_verdict(text, "NOT_IN_DOCS").correctness == "wrong"
    assert parse_verdict(text, "some answer").correctness == "correct"


def test_full_run_writes_results_and_reruns_from_cache(setup):
    assert run.main(setup.args + ["--split", "dev"]) == 0
    result = json.loads((setup.results / "baseline__dev.json").read_text(encoding="utf-8"))
    agg = result["aggregates"]
    assert [q["id"] for q in result["questions"]] == ["d1", "d2", "d3"]
    assert agg["retrieval"]["hit@5"]["display"] == "2/2 (100.0%)"
    assert agg["retrieval"]["mrr"] == 1.0  # bag-of-words puts the right page first
    assert agg["answer"]["refusal_on_unanswerable"]["display"] == "1/1 (100.0%)"
    assert agg["answer"]["correct"]["hits"] == 3
    assert result["questions"][2]["retrieval"] is None
    assert result["questions"][0]["cost_usd"]["generation"] == pytest.approx((1000 * 0.30 + 150 * 2.50) / 1e6)  # gemini-3.5-flash-lite
    assert set(result["git"]) == {"commit", "dirty"}

    calls = dict(setup.fake.calls)
    assert run.main(setup.args + ["--split", "dev"]) == 0
    assert setup.fake.calls == calls  # second run is fully cached
    rerun = json.loads((setup.results / "baseline__dev.json").read_text(encoding="utf-8"))
    # API latencies are replayed from the cache; only the local vector search is re-timed.
    assert {k: v for k, v in rerun["aggregates"].items() if k != "latency"} == {
        k: v for k, v in agg.items() if k != "latency"
    }
    first, again = result["questions"][0]["latency"], rerun["questions"][0]["latency"]
    assert again["generation_s"] == first["generation_s"]
    assert again["retrieval_s"] == pytest.approx(first["retrieval_s"], abs=0.05)


def test_retrieval_only_skips_llm(setup):
    assert run.main(setup.args + ["--split", "dev", "--retrieval-only"]) == 0
    assert setup.fake.calls["generate"] == 0
    assert (setup.results / "baseline__dev__retrieval.json").exists()


def test_test_split_runs_once(setup):
    assert run.main(setup.args + ["--split", "test"]) == 0
    assert run.main(setup.args + ["--split", "test"]) == 1


@pytest.mark.parametrize("extra", [["--limit", "1"], ["--retrieval-only"]])
def test_test_split_rejects_partial_runs(setup, extra):
    assert run.main(setup.args + ["--split", "test", *extra]) == 1
    assert not setup.results.exists()


def test_bad_gold_page_fails_before_any_api_call(setup, tmp_path):
    questions = Path(setup.args[setup.args.index("--questions") + 1])
    questions.write_text(questions.read_text(encoding="utf-8").replace('"page": 1', '"page": 99'), encoding="utf-8")
    with pytest.raises(ValueError, match="page is 99"):
        run.main(setup.args + ["--split", "dev"])
    assert setup.fake.calls == {"embed": 0, "generate": 0}


def test_daily_quota_stops_at_once_and_keeps_cache(setup, monkeypatch):
    from google.genai import errors

    import eval.llm

    monkeypatch.setattr(eval.llm.time, "sleep", lambda s: pytest.fail("should not retry a daily quota"))
    real = setup.fake.embed_content

    def embed(model, contents):
        if isinstance(contents, str):  # chunk batch succeeds, then the query hits the daily cap
            raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                     "message": "Embed content requests per day limit exceeded"}})
        return real(model, contents)

    monkeypatch.setattr(setup.fake, "embed_content", embed)
    assert run.main(setup.args + ["--split", "dev"]) == 1
    calls = setup.fake.calls["embed"]
    monkeypatch.setattr(setup.fake, "embed_content", real)
    assert run.main(setup.args + ["--split", "dev"]) == 0
    assert setup.fake.calls["embed"] == calls + 3  # chunks came from the cache; only the 3 queries were new


def test_judge_reply_with_trailing_fence_parses():
    from eval.judge import parse_verdict

    text = ' {"refused": false, "correctness": "correct", "faithful": true, "unsupported_claim": "", "reason": "ok"}\n```'
    assert parse_verdict(text, "gold").correctness == "correct"


def test_network_error_is_retried(monkeypatch):
    import httpx2

    import eval.llm

    monkeypatch.setattr(eval.llm.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise httpx2.ConnectError("getaddrinfo failed")
        return "ok"

    assert eval.llm._with_retries(flaky) == "ok" and len(calls) == 3


def test_latency_excludes_retry_waits(monkeypatch):
    import httpx2

    import eval.llm

    monkeypatch.setattr(eval.llm.time, "sleep", lambda s: None)
    clock = iter([0.0, 100.0, 101.5])  # first attempt starts at 0 and fails; the retry starts at 100 and takes 1.5s
    monkeypatch.setattr(eval.llm.time, "perf_counter", lambda: next(clock))
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise httpx2.ConnectError("down")
        return "ok"

    timing = []
    assert eval.llm._with_retries(flaky, timing) == "ok"
    assert timing == [1.5]
