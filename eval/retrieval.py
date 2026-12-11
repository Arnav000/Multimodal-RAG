"""Retrievers the eval runs against its own page-aware chunk index.

The app searches Postgres with pgvector `ORDER BY embedding <=> q LIMIT k` and
no ANN index, which is an exact cosine-distance scan. An exact cosine scan in
numpy gives the same ranking without needing Docker, so the eval (and CI) can
run anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eval.corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, as main.py reports it (1 - cosine distance)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        self.chunks = chunks
        self._unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        scores = self._unit @ (query_vector / np.linalg.norm(query_vector))
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]
