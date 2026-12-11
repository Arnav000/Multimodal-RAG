"""Retrievers the eval runs against its own page-aware chunk index.

The app searches Postgres with pgvector `ORDER BY embedding <=> q LIMIT k` and
no ANN index, which is an exact cosine-distance scan. An exact cosine scan in
numpy gives the same ranking without needing Docker, so the eval (and CI) can
run anywhere.

Ablation stages, each switched on by config:
  hybrid  BM25 and vector rankings fused with reciprocal rank fusion (RRF)
  rerank  a cross-encoder rescores the first-stage candidates
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from eval.config import Config
from eval.corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, RRF score or reranker score, depending on the last stage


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


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[Hit]], rrf_k: int) -> list[Hit]:
    """score(chunk) = sum over rankings of 1 / (rrf_k + rank). Uses ranks only, so
    BM25 and cosine scores never need to be put on the same scale."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk.chunk_id
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank)
            chunks[key] = hit.chunk
    order = sorted(scores, key=lambda key: -scores[key])  # stable: first-seen wins ties
    return [Hit(chunks[key], scores[key]) for key in order]


class Reranker:
    def __init__(self, model: str):
        import torch
        from sentence_transformers import CrossEncoder

        torch.manual_seed(0)
        # Sigmoid puts scores in 0..1, so the refusal threshold is readable.
        self._model = CrossEncoder(model, activation_fn=torch.nn.Sigmoid())

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self._model.predict([(query, h.chunk.text) for h in hits], show_progress_bar=False)
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [Hit(hits[i].chunk, float(scores[i])) for i in order]


class Retriever:
    """The full retrieval stage for one config."""

    def __init__(self, config: Config, chunks: list[Chunk], vectors: np.ndarray, reranker=None):
        self.config = config
        self.vector = VectorIndex(chunks, vectors)
        self.bm25 = BM25Index(chunks) if config.retrieval.method == "hybrid" else None
        self.reranker = reranker
        if config.rerank and reranker is None:
            self.reranker = Reranker(config.rerank.model)

    @property
    def chunks(self) -> list[Chunk]:
        return self.vector.chunks

    def retrieve(self, query: str, query_vector: np.ndarray) -> list[Hit]:
        r = self.config.retrieval
        depth = self.config.rerank.candidates if self.config.rerank else r.k
        if self.bm25 is None:
            hits = self.vector.search(query_vector, depth)
        else:
            fused = reciprocal_rank_fusion(
                [self.vector.search(query_vector, r.depth), self.bm25.search(query, r.depth)], r.rrf_k
            )
            hits = fused[:depth]
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return hits[: r.k]
