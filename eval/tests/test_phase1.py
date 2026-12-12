import importlib
import json

import pymupdf
import pytest

from eval.corpus import chunk_pdf, load_corpus
from eval.schema import main as validate_main, validate
from eval.search import search

LONG_PAGE = "Pipeline hazards stall the processor. " * 40  # > 500 chars, forces several chunks


@pytest.fixture
def pdf_dir(tmp_path):
    d = tmp_path / "pdfs"
    d.mkdir()
    doc = pymupdf.open()
    for text in ["Cache memory sits between CPU and RAM.", "", LONG_PAGE]:
        page = doc.new_page()
        if text:
            page.insert_textbox(page.rect + (36, 36, -36, -36), text, fontsize=9)
    doc.save(d / "coa.pdf")
    return d


def write_questions(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def row(**over):
    base = {
        "id": "q1", "question": "Where is cache memory?", "gold_answer": "Between CPU and RAM",
        "gold_pages": [{"doc": "coa.pdf", "page": 1}], "type": "single_fact",
        "split": "dev", "source": "handwritten",
    }
    return base | over


def test_chunks_match_production_ingestion(pdf_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-used")
    ingest = importlib.import_module("ingest")
    prod = ingest.extract_pdf_content(str(pdf_dir / "coa.pdf"), str(tmp_path / "images"))
    ours = chunk_pdf(pdf_dir / "coa.pdf")
    assert [c.text for c in ours] == [i["content"] for i in prod if i["type"] == "text"]
    assert {c.page for c in ours} == {1, 3}
    assert len([c for c in ours if c.page == 3]) > 1


def test_template_rows_are_valid_and_skipped():
    report = validate()
    assert report.ok, report.errors
    assert not any(q.is_example for q in report.questions)


def test_valid_file_passes_corpus_check(pdf_dir, tmp_path):
    path = write_questions(tmp_path / "q.jsonl", [
        row(),
        row(id="q2", type="unanswerable", gold_answer="NOT_IN_DOCS", gold_pages=[], split="test"),
    ])
    report = validate(path, load_corpus(pdf_dir))
    assert report.ok, report.errors
    assert len(report.questions) == 2


@pytest.mark.parametrize("bad, expected", [
    (row(type="trivia"), "type 'trivia'"),
    (row(split="train"), "split 'train'"),
    (row(gold_pages=[]), "at least one gold page"),
    (row(type="unanswerable"), "NOT_IN_DOCS"),
    (row(gold_answer="NOT_IN_DOCS"), "only for type unanswerable"),
    (row(gold_pages=[{"doc": "coa.pdf", "page": "1"}]), "gold_pages[0]"),
    (row(gold_pages=[{"doc": "coa.pdf", "page": 9}]), "has 3 pages"),
    (row(gold_pages=[{"doc": "coa.pdf", "page": 2}]), "no extractable text"),
    (row(gold_pages=[{"doc": "other.pdf", "page": 1}]), "not in"),
    (row(gold_page=[]), "unknown field"),
])
def test_rejects_bad_rows(pdf_dir, tmp_path, bad, expected):
    report = validate(write_questions(tmp_path / "q.jsonl", [bad]), load_corpus(pdf_dir))
    assert any(expected in e for e in report.errors), report.errors


def test_rejects_duplicate_ids(tmp_path):
    report = validate(write_questions(tmp_path / "q.jsonl", [row(), row(question="Other?")]))
    assert any("duplicate id" in e for e in report.errors)


def test_cli_exit_codes(pdf_dir, tmp_path):
    good = write_questions(tmp_path / "good.jsonl", [row()])
    bad = write_questions(tmp_path / "bad.jsonl", [row(split="train")])
    assert validate_main(["--questions", str(good), "--pdf-dir", str(pdf_dir)]) == 0
    assert validate_main(["--questions", str(bad), "--pdf-dir", str(pdf_dir)]) == 1
    assert validate_main(["--questions", str(good), "--pdf-dir", str(tmp_path / "none")]) == 1


def test_search_finds_pages(pdf_dir):
    chunks = load_corpus(pdf_dir).chunks
    assert {c.page for c, _ in search(chunks, "cache memory")} == {1}
    assert search(chunks, "cache hazards") == []
    assert {c.page for c, _ in search(chunks, "cache hazards", match_any=True)} == {1, 3}
