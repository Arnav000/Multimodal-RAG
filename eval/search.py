"""Search the corpus by keyword to find gold (doc, page) labels.

    python -m eval.search "pipeline hazard"          # every word must appear
    python -m eval.search "pipeline hazard" --any    # any word may appear
    python -m eval.search "cache" --doc coa.pdf --limit 50

Each hit prints the ready-to-paste gold_pages entry, the chunk id under the
current chunking, and a snippet around the first match.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from eval.corpus import DEFAULT_PDF_DIR, Chunk, load_corpus


def search(chunks: list[Chunk], query: str, match_any: bool = False) -> list[tuple[Chunk, int]]:
    """Chunks containing the query words (case-insensitive), most matches first."""
    words = [w.lower() for w in query.split()]
    if not words:
        return []
    hits = []
    for c in chunks:
        text = c.text.lower()
        counts = [text.count(w) for w in words]
        present = sum(1 for n in counts if n)
        if present == len(words) or (match_any and present):
            hits.append((c, sum(counts)))
    hits.sort(key=lambda h: (-h[1], h[0].doc, h[0].page, h[0].index))
    return hits


def snippet(text: str, query: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    positions = [m.start() for w in query.split() for m in [re.search(re.escape(w), flat, re.I)] if m]
    start = max(0, min(positions, default=0) - width // 3)
    out = flat[start : start + width]
    return ("..." if start else "") + out + ("..." if start + width < len(flat) else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--any", action="store_true", help="match chunks containing any word")
    parser.add_argument("--doc", help="only search this PDF filename")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    args = parser.parse_args(argv)

    try:
        corpus = load_corpus(args.pdf_dir)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    chunks = [c for c in corpus.chunks if args.doc in (None, c.doc)]
    hits = search(chunks, args.query, args.any)
    pages = sorted({(c.doc, c.page) for c, _ in hits})
    print(f"{len(hits)} chunk(s) on {len(pages)} page(s) match {args.query!r}\n")
    for c, n in hits[: args.limit]:
        gold = json.dumps({"doc": c.doc, "page": c.page})
        print(f"{gold}  [{c.chunk_id}, {n} match(es)]")
        print(f"    {snippet(c.text, args.query)}\n")
    if len(hits) > args.limit:
        print(f"... {len(hits) - args.limit} more; raise --limit to see them.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
