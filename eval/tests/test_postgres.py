"""The app's SQL against a real Postgres with pgvector; Gemini is faked.

Runs only when RAG_TEST_DATABASE_URL is set, because it empties the documents
table. CI sets it to a throwaway pgvector container (.github/workflows/eval.yml).
Locally: docker-compose up -d, then
    RAG_TEST_DATABASE_URL=postgresql://rag_user:rag_password@localhost:5432/rag_db pytest eval/tests/test_postgres.py
"""

import os
from pathlib import Path

os.environ.setdefault("GEMINI_API_KEY", "test-key")

import fitz
import pytest
from fastapi.testclient import TestClient

import ingest
import main
import rag

URL = os.environ.get("RAG_TEST_DATABASE_URL")
# Never skipped in CI (GitHub sets CI=true), so a missing database fails instead of passing quietly.
pytestmark = pytest.mark.skipif(not URL and not os.environ.get("CI"),
                                reason="set RAG_TEST_DATABASE_URL to a disposable pgvector database")
DIM = 3072  # init.sql: VECTOR(3072), the size of gemini-embedding-001 vectors


def one_hot(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


@pytest.fixture
def db(monkeypatch, tmp_path):
    assert URL, "RAG_TEST_DATABASE_URL is not set"
    monkeypatch.setenv("DATABASE_URL", URL)
    monkeypatch.chdir(tmp_path)  # extracted images go to tmp_path/images
    conn = rag.get_db_connection()
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute((Path(__file__).resolve().parents[2] / "init.sql").read_text())
        cur.execute("TRUNCATE documents")
    yield conn
    conn.close()


def rows(conn, filename):
    with conn.cursor() as cur:
        cur.execute("SELECT content_type, text_content FROM documents WHERE source_filename = %s ORDER BY id", (filename,))
        return cur.fetchall()


def make_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    doc.new_page().insert_textbox(fitz.Rect(36, 36, 560, 800), text)
    doc.save(path)
    return path


def test_ingest_search_and_reupload(db, tmp_path, monkeypatch):
    # Chunk i gets vector e_i, so a query of e_i must find chunk i first.
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [one_hot(i) for i in range(len(texts))])
    pdf = make_pdf(tmp_path / "notes.pdf", "breadth-first search explores level by level. " * 30)

    ingest.process_and_ingest(str(pdf))
    stored = rows(db, "notes.pdf")
    assert len(stored) >= 2 and all(kind == "text" for kind, _ in stored)

    ingest.process_and_ingest(str(pdf))  # re-upload replaces, never duplicates
    assert rows(db, "notes.pdf") == stored

    class Models:
        def generate_content(self, model, contents):
            assert stored[1][1] in contents  # the retrieved chunk reached the prompt
            return type("R", (), {"text": "answer"})()

    monkeypatch.setattr(main, "embed_query", lambda q: one_hot(1))
    monkeypatch.setattr(main, "client", type("C", (), {"models": Models()})())
    response = TestClient(main.app).post("/ask", json={"query": "how does BFS explore?"})

    assert response.status_code == 200
    sources = response.json()["sources"]
    assert len(sources) == min(rag.TOP_K, len(stored))
    assert sources[0]["content"] == stored[1][1] and sources[0]["similarity"] == pytest.approx(1.0)


def test_failed_ingest_keeps_the_previous_version(db, tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [one_hot(i) for i in range(len(texts))])
    pdf = make_pdf(tmp_path / "notes.pdf", "first version " * 100)
    ingest.process_and_ingest(str(pdf))
    before = rows(db, "notes.pdf")

    def wrong_size(texts):  # the database rejects these, after the DELETE has run
        return [[1.0, 2.0]] * len(texts)

    monkeypatch.setattr(ingest, "embed_texts", wrong_size)
    make_pdf(pdf, "second version " * 100)
    with pytest.raises(Exception, match="dimensions"):
        ingest.process_and_ingest(str(pdf))
    assert rows(db, "notes.pdf") == before
