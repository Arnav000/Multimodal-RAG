"""The app's upload and ingestion path, with a fake database and fake embeddings."""

import os

os.environ.setdefault("GEMINI_API_KEY", "test-key")  # main and ingest build a client at import

import fitz
import pytest
from fastapi.testclient import TestClient

import ingest
import main


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=()):
        self.log.append((" ".join(sql.split()), params))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeDB:
    def __init__(self):
        self.log, self.commits, self.rollbacks, self.closed = [], 0, 0, False

    def cursor(self):
        return FakeCursor(self.log)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "notes.pdf"
    doc = fitz.open()
    doc.new_page().insert_textbox(fitz.Rect(36, 36, 560, 800), "breadth-first search " * 60)
    doc.save(path)
    return path


@pytest.fixture
def db(monkeypatch, tmp_path):
    fake = FakeDB()
    monkeypatch.setattr(ingest, "get_db_connection", lambda: fake)
    monkeypatch.chdir(tmp_path)  # extracted images go to tmp_path/images
    return fake


def test_reupload_replaces_rows_in_one_transaction(pdf, db, monkeypatch):
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[0.0]] * len(texts))
    ingest.process_and_ingest(str(pdf))

    assert db.log[0] == ("DELETE FROM documents WHERE source_filename = %s", ("notes.pdf",))
    inserts = [params for sql, params in db.log if sql.startswith("INSERT")]
    assert len(inserts) >= 2 and all(p[-1] == "notes.pdf" for p in inserts)
    assert (db.commits, db.rollbacks, db.closed) == (1, 0, True)


def test_failed_embedding_raises_and_writes_nothing(pdf, db, monkeypatch):
    def embed(texts):
        raise RuntimeError("429 quota")

    monkeypatch.setattr(ingest, "embed_texts", embed)
    with pytest.raises(RuntimeError, match="429"):
        ingest.process_and_ingest(str(pdf))
    assert (db.log, db.commits) == ([], 0)


def test_failed_insert_rolls_back(pdf, db, monkeypatch):
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[0.0]] * len(texts))

    def fail(sql, params=()):
        raise RuntimeError("disk full")

    monkeypatch.setattr(FakeCursor, "execute", lambda self, sql, params=(): fail(sql))
    with pytest.raises(RuntimeError, match="disk full"):
        ingest.process_and_ingest(str(pdf))
    assert (db.commits, db.rollbacks, db.closed) == (0, 1, True)


def test_embeddings_are_batched_and_kept_in_order(monkeypatch):
    class Embedding:
        def __init__(self, text):
            self.values = [float(text)]

    calls = []

    class Models:
        def embed_content(self, model, contents):
            calls.append(len(contents))
            return type("R", (), {"embeddings": [Embedding(t) for t in contents]})()

    monkeypatch.setattr(ingest, "client", type("C", (), {"models": Models()})())
    texts = [str(i) for i in range(250)]
    assert ingest.embed_texts(texts) == [[float(i)] for i in range(250)]
    assert calls == [100, 100, 50]


def test_unreadable_pdf_raises(tmp_path, db):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(Exception):
        ingest.process_and_ingest(str(bad))
    assert db.log == []


@pytest.mark.parametrize("name", ["../../evil.pdf", "..\\..\\evil.pdf", "/tmp/evil.pdf"])
def test_upload_stays_inside_upload_dir(name, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    ingested = []
    monkeypatch.setattr(main, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(main, "process_and_ingest", ingested.append)

    response = TestClient(main.app).post("/upload", files={"file": (name, b"%PDF-1.4", "application/pdf")})

    assert response.status_code == 200
    assert ingested == [os.path.join(str(upload_dir), "evil.pdf")]
    assert [p.name for p in tmp_path.rglob("*.pdf")] == ["evil.pdf"]


def test_upload_reports_ingest_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "UPLOAD_DIR", str(tmp_path))

    def fail(path):
        raise RuntimeError("429 quota")

    monkeypatch.setattr(main, "process_and_ingest", fail)
    response = TestClient(main.app).post("/upload", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
    assert response.status_code == 500 and "429 quota" in response.json()["detail"]


def test_pdf_without_text_raises(tmp_path, db):
    blank = tmp_path / "scanned.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(blank)
    with pytest.raises(ValueError, match="No text"):
        ingest.process_and_ingest(str(blank))
    assert db.log == []


def test_server_answers_while_an_upload_is_ingesting(tmp_path, monkeypatch):
    import threading
    import time

    monkeypatch.setattr(main, "UPLOAD_DIR", str(tmp_path))
    started, release = threading.Event(), threading.Event()

    def slow_ingest(path):  # stands in for minutes of embedding calls
        started.set()
        release.wait(10)

    monkeypatch.setattr(main, "process_and_ingest", slow_ingest)
    with TestClient(main.app) as client:
        upload = threading.Thread(
            target=client.post, args=("/upload",),
            kwargs={"files": {"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}},
        )
        upload.start()
        assert started.wait(5)
        t0 = time.perf_counter()
        response = client.post("/ask", json={"query": ""})  # 400 straight away, no API call
        waited = time.perf_counter() - t0
        release.set()
        upload.join()
    assert response.status_code == 400
    assert waited < 2, f"/ask waited {waited:.1f}s for the upload to finish"


def test_ask_closes_the_connection_when_the_search_fails(monkeypatch):
    fake = FakeDB()

    def broken_cursor():
        raise RuntimeError("relation documents does not exist")

    fake.cursor = broken_cursor
    monkeypatch.setattr(main, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(main, "get_db_connection", lambda: fake)
    response = TestClient(main.app).post("/ask", json={"query": "what is BFS?"})
    assert response.status_code == 500 and fake.closed


def test_database_url_comes_from_env(monkeypatch):
    import psycopg2

    import rag

    seen = []
    monkeypatch.setattr(psycopg2, "connect", seen.append)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db:5432/x")
    rag.get_db_connection()
    monkeypatch.delenv("DATABASE_URL")
    rag.get_db_connection()
    assert seen == ["postgresql://u:p@db:5432/x", rag.DEFAULT_DATABASE_URL]
