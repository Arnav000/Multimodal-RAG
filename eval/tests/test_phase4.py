import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from eval import run, tune_refusal
from eval.config import load_config
from eval.corpus import Chunk, token_chunker
from eval.retrieval import BM25Index, Hit, Retriever, reciprocal_rank_fusion
from eval.tests.helpers import record
from eval.tests.test_phase2 import setup  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parents[2]
CONFIGS = sorted((REPO / "configs").glob("*.yaml"))
SECTIONS = ["chunking", "embedding", "retrieval", "rerank", "refusal", "generation", "judge"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_each_config_changes_exactly_one_thing_vs_its_parent(path):
    config = load_config(path)
    if config.parent is None:
        return
    parent = load_config(REPO / "configs" / f"{config.parent}.yaml")
    changed = [s for s in SECTIONS if getattr(config, s) != getattr(parent, s)]
    assert len(changed) == 1, f"{config.name} changes {changed} vs {parent.name}"


def test_token_chunker_windows_and_overlap():
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    text = " ".join(f"word{i}" for i in range(700))  # 1400 tokens
    n = len(enc.encode(text))
    chunks = token_chunker(512, 64)(text)
    assert [len(enc.encode(c)) for c in chunks] == [512, 512, n - 2 * 448]
    assert chunks[0][-40:] in chunks[1]  # the overlap is shared
    assert chunks[-1].endswith("word699")  # nothing at the end is lost
    assert token_chunker(512, 64)("short page") == ["short page"]
    # a page of 300..512 tokens is one chunk, not one chunk plus a copy of its last 64 tokens
    page = " ".join(f"word{i}" for i in range(250))
    assert 300 < len(enc.encode(page)) <= 512
    assert token_chunker(512, 64)(page) == [page]


def chunk(i, text):
    return Chunk("a.pdf", i, 0, text)


def test_rrf_uses_ranks_only():
    a, b, c = chunk(1, "a"), chunk(2, "b"), chunk(3, "c")
    fused = reciprocal_rank_fusion([[Hit(a, 0.9), Hit(b, 0.8)], [Hit(b, 99.0), Hit(c, 50.0)]], rrf_k=60)
    assert [h.chunk.page for h in fused] == [2, 1, 3]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_finds_exact_terms():
    chunks = [chunk(1, "dense passage retrieval"), chunk(2, "the MS MARCO benchmark"), chunk(3, "data cube")]
    assert [h.chunk.page for h in BM25Index(chunks).search("MARCO", 5)] == [2]


class FakeReranker:
    """Scores a chunk by the share of query words it contains."""

    def rerank(self, query, hits):
        words = set(query.lower().split())
        scored = [Hit(h.chunk, len(words & set(h.chunk.text.lower().split())) / len(words)) for h in hits]
        return sorted(scored, key=lambda h: -h.score)


def test_hybrid_rerank_retriever_puts_best_match_first():
    config = load_config(REPO / "configs" / "hybrid_rerank.yaml")
    chunks = [chunk(i, t) for i, t in enumerate(["cache memory", "olap roll up", "ridge penalty", "lasso"], 1)]
    vectors = np.eye(4, dtype=np.float32) + 0.01
    retriever = Retriever(config, chunks, vectors, reranker=FakeReranker())
    hits = retriever.retrieve("olap roll up", np.array([1, 0, 0, 0], dtype=np.float32))
    assert hits[0].chunk.page == 2 and hits[0].score == 1.0
    assert len(hits) == 4  # k=5 but only 4 chunks exist


def write_config(tmp_path, name, threshold):
    data = yaml.safe_load((REPO / "configs" / "hybrid_rerank_refuse.yaml").read_text())
    data["name"] = name
    data["refusal"]["min_rerank_score"] = threshold
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_threshold_refusal_skips_the_llm(setup, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("eval.retrieval.Reranker", lambda model: FakeReranker())
    config = write_config(tmp_path, "hybrid_rerank_refuse", 0.3)
    args = [a if a != setup.args[1] else str(config) for a in setup.args]
    assert run.main(args + ["--split", "dev"]) == 0
    result = json.loads((setup.results / "hybrid_rerank_refuse__dev.json").read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in result["questions"]}
    assert by_id["d3"]["refused_by_threshold"] is True  # "transistor" matches nothing
    assert by_id["d3"]["judge"]["correctness"] == "correct"
    assert by_id["d1"]["refused_by_threshold"] is False
    assert by_id["d3"]["cost_usd"]["generation"] == 0.0
    # 2 answerable answers generated + 3 judge calls; d3 never reaches the generator
    assert setup.fake.calls["generate"] == 5


def test_untuned_refusal_config_is_refused(setup, tmp_path):  # noqa: F811
    config = write_config(tmp_path, "hybrid_rerank_refuse", None)
    args = [a if a != setup.args[1] else str(config) for a in setup.args]
    assert run.main(args + ["--split", "dev"]) == 1


def test_tune_refusal_picks_best_threshold(tmp_path, monkeypatch):
    from eval.tests.helpers import write_result

    recs = []
    for qid, qtype, top, correctness in [
        ("a1", "single_fact", 0.9, "correct"), ("a2", "single_fact", 0.6, "partial"),
        ("a3", "single_fact", 0.2, "wrong"), ("u1", "unanswerable", 0.1, "wrong"),
        ("u2", "unanswerable", 0.3, "wrong"),
    ]:
        r = record(qid, qtype, correctness=correctness, gold_rank=1)
        r["top_rerank_score"] = top
        recs.append(r)
    monkeypatch.setattr(tune_refusal, "RESULTS_DIR", tmp_path)
    write_result(tmp_path, "hybrid_rerank", "dev", recs)
    sweep = [tune_refusal.simulate(recs, t) for t in tune_refusal.candidate_thresholds([r["top_rerank_score"] for r in recs])]
    chosen = tune_refusal.best(sweep)
    # refusing below 0.45 turns u1, u2 into correct refusals and loses only a3 (already wrong)
    assert chosen["threshold"] == 0.45
    assert chosen["mean_score"] == pytest.approx((1 + 0.5 + 0 + 1 + 1) / 5)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "hybrid_rerank_refuse.yaml").write_text(
        (REPO / "configs" / "hybrid_rerank_refuse.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(tune_refusal, "CONFIGS_DIR", cfg_dir)
    assert tune_refusal.main(["--write"]) == 0
    tuned = load_config(cfg_dir / "hybrid_rerank_refuse.yaml")
    assert tuned.refusal.min_rerank_score == 0.45
