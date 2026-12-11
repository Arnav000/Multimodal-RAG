"""Page-aware view of the PDF corpus, chunked like production ingestion.

Production (ingest.py) chunks each page's text with `rag.chunk_text` but drops
the page number. The eval needs the page to match retrieved chunks against gold
(doc, page) labels, so this module repeats the same per-page loop and keeps it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

import rag

REPO_ROOT = Path(__file__).resolve().parent.parent
# The eval corpus is committed so CI and anyone reproducing get identical documents.
# pdfs/ stays the app's (gitignored) upload folder.
DEFAULT_PDF_DIR = REPO_ROOT / "eval" / "corpus"

Chunker = Callable[[str], list[str]]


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


def page_texts(pdf_path: Path) -> list[str]:
    """Text of every page, index 0 = page 1. Same call as ingest.py."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text() for page in doc]


def chunk_pages(doc: str, pages: list[str], chunker: Chunker = rag.chunk_text) -> list[Chunk]:
    chunks = []
    for page_num, text in enumerate(pages, start=1):
        if not text.strip():  # ingest.py skips blank pages the same way
            continue
        for i, piece in enumerate(chunker(text)):
            chunks.append(Chunk(doc, page_num, i, piece))
    return chunks


def chunk_pdf(pdf_path: Path, chunker: Chunker = rag.chunk_text) -> list[Chunk]:
    return chunk_pages(pdf_path.name, page_texts(pdf_path), chunker)


@dataclass(frozen=True)
class Corpus:
    pdf_dir: Path
    page_counts: dict[str, int]  # doc -> number of pages
    chunks: list[Chunk]

    def pages_with_text(self) -> set[tuple[str, int]]:
        return {(c.doc, c.page) for c in self.chunks}


def load_corpus(pdf_dir: Path = DEFAULT_PDF_DIR, chunker: Chunker = rag.chunk_text) -> Corpus:
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"No corpus at {pdf_dir}. Put the eval PDFs in eval/corpus/ first.")
    pdfs = sorted(p for p in pdf_dir.iterdir() if p.suffix == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"{pdf_dir} has no .pdf files.")
    page_counts, chunks = {}, []
    for pdf in pdfs:
        pages = page_texts(pdf)
        page_counts[pdf.name] = len(pages)
        chunks.extend(chunk_pages(pdf.name, pages, chunker))
    return Corpus(pdf_dir, page_counts, chunks)


def token_chunker(size: int, overlap: int) -> Chunker:
    """Windows of `size` tiktoken cl100k_base tokens, `overlap` tokens shared.

    Slices the page's UTF-8 bytes at token boundaries, so chunk text is exactly
    the original text (a character split across a boundary is dropped at the edge).
    """
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")

    def chunk(text: str) -> list[str]:
        tokens = enc.encode(text, disallowed_special=())
        offsets = [0]
        for t in tokens:
            offsets.append(offsets[-1] + len(enc.decode_single_token_bytes(t)))
        raw = text.encode("utf-8")
        step = size - overlap
        return [
            raw[offsets[start] : offsets[min(start + size, len(tokens))]].decode("utf-8", errors="ignore")
            # Stop once a window reaches the end, so no chunk is just a copy of the last overlap.
            for start in range(0, max(len(tokens) - overlap, 1), step)
        ]

    return chunk


def make_chunker(unit: str, size: int, overlap: int) -> Chunker:
    if unit == "chars":
        return lambda text: rag.chunk_text(text, size, overlap)
    if unit == "tokens":
        return token_chunker(size, overlap)
    raise ValueError(f"unknown chunking unit {unit!r}")
