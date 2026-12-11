"""Page-aware view of the PDF corpus, chunked exactly like production ingestion.

Production (ingest.py) chunks each page's text with `chunk_text` but drops the
page number. The eval needs the page to match retrieved chunks against gold
(doc, page) labels, so this module repeats the same per-page loop and keeps it.

`chunk_text` is taken from ingest.py's source rather than imported, because
importing ingest.py constructs a Gemini client and fails without an API key.
Loading the function's own source keeps the chunker byte-for-byte identical
while letting keyword search and validation run offline.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
# The eval corpus is committed so CI and anyone reproducing get identical documents.
# pdfs/ stays the app's (gitignored) upload folder.
DEFAULT_PDF_DIR = REPO_ROOT / "eval" / "corpus"


@dataclass(frozen=True)
class Chunk:
    doc: str  # PDF filename, as stored in documents.source_filename
    page: int  # 1-based, as shown in a PDF viewer
    index: int  # position of the chunk within its page
    text: str

    @property
    def chunk_id(self) -> str:
        # Stable only for a given chunking config; gold labels use (doc, page).
        return f"{self.doc}::p{self.page}::c{self.index}"


@cache
def production_chunk_text():
    """Return ingest.chunk_text, compiled from ingest.py without importing it."""
    source = (REPO_ROOT / "ingest.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    func = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "chunk_text"
    )
    namespace: dict = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), "ingest.py", "exec"), namespace)
    return namespace["chunk_text"]


def page_texts(pdf_path: Path) -> list[str]:
    """Text of every page, index 0 = page 1. Same call as ingest.py."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text() for page in doc]


def chunk_pdf(pdf_path: Path, chunker=None) -> list[Chunk]:
    chunker = chunker or production_chunk_text()
    chunks = []
    for page_num, text in enumerate(page_texts(pdf_path), start=1):
        if not text.strip():  # ingest.py skips blank pages the same way
            continue
        for i, piece in enumerate(chunker(text)):
            chunks.append(Chunk(pdf_path.name, page_num, i, piece))
    return chunks


@dataclass(frozen=True)
class Corpus:
    pdf_dir: Path
    page_counts: dict[str, int]  # doc -> number of pages
    chunks: list[Chunk]

    def pages_with_text(self) -> set[tuple[str, int]]:
        return {(c.doc, c.page) for c in self.chunks}


def load_corpus(pdf_dir: Path = DEFAULT_PDF_DIR, chunker=None) -> Corpus:
    if not pdf_dir.is_dir():
        raise FileNotFoundError(
            f"No corpus at {pdf_dir}. Put the eval PDFs in eval/corpus/ first."
        )
    pdfs = sorted(p for p in pdf_dir.iterdir() if p.suffix == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"{pdf_dir} has no .pdf files.")
    page_counts, chunks = {}, []
    for pdf in pdfs:
        page_counts[pdf.name] = len(page_texts(pdf))
        chunks.extend(chunk_pdf(pdf, chunker))
    return Corpus(pdf_dir, page_counts, chunks)
