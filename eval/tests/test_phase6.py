import json
from types import SimpleNamespace

import pytest

import rag
from eval import ci
from eval.llm import Gemini
from eval.retrieval import Retriever
from eval.tests.test_phase2 import FakeModels, setup  # noqa: F401  (fixture)


@pytest.fixture
def snap(setup, tmp_path):  # noqa: F811
    paths = dict(zip(setup.args[2::2], setup.args[3::2]))  # --questions, --pdf-dir values
    questions, pdf_dir = paths["--questions"], paths["--pdf-dir"]
    ci_dir = tmp_path / "ci_snapshot"
    llm = Gemini(client=SimpleNamespace(models=FakeModels()), cache_path=tmp_path / "main.sqlite")
    from pathlib import Path
    assert ci.snapshot(Path(questions), Path(pdf_dir), ci_dir, llm=llm) == 0
    return SimpleNamespace(questions=Path(questions), pdf_dir=Path(pdf_dir), ci_dir=ci_dir)


def test_snapshot_then_offline_check_passes(snap, capsys, monkeypatch):
    stored = json.loads((snap.ci_dir / "baseline.json").read_text(encoding="utf-8"))
    assert stored["ids"] == ["d1", "d2"]  # answerable dev questions only
    assert stored["hit@5"]["display"] == "2/2 (100.0%)"
    # no client at all: any API call would raise
    monkeypatch.setattr("eval.llm.Gemini.client", property(lambda self: (_ for _ in ()).throw(AssertionError("API call"))))
    assert ci.check(snap.questions, snap.pdf_dir, snap.ci_dir) == 0
    assert "PASS" in capsys.readouterr().out


def test_check_fails_on_retrieval_regression(snap, monkeypatch, capsys):
    original = Retriever.retrieve
    monkeypatch.setattr(Retriever, "retrieve", lambda self, q, v: original(self, q, v)[::-1][:1])
    assert ci.check(snap.questions, snap.pdf_dir, snap.ci_dir) == 1
    assert "FAIL" in capsys.readouterr().out


def test_check_fails_with_instructions_when_chunking_changes(snap, monkeypatch, capsys):
    monkeypatch.setattr(rag, "chunk_text", lambda text, size=500, overlap=50: [text[:20]])
    assert ci.check(snap.questions, snap.pdf_dir, snap.ci_dir) == 1
    assert "eval.ci snapshot" in capsys.readouterr().out


def test_check_without_snapshot_warns_and_passes(tmp_path, capsys):
    assert ci.check(tmp_path / "q.jsonl", tmp_path, tmp_path / "none") == 0
    assert "::warning::" in capsys.readouterr().out
