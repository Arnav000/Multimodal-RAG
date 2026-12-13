"""Metric definitions, written out so each number can be explained line by line.

Retrieval metrics are page-level: a retrieved chunk is relevant if its
(doc, page) is one of the question's gold pages. Unanswerable questions have
no gold pages and are left out of retrieval metrics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Page = tuple[str, int]


@dataclass(frozen=True)
class Rate:
    hits: int
    total: int

    @property
    def value(self) -> float | None:
        return self.hits / self.total if self.total else None

    def __str__(self) -> str:
        if not self.total:
            return "n/a (0 questions)"
        return f"{self.hits}/{self.total} ({100 * self.hits / self.total:.1f}%)"

    def to_json(self) -> dict:
        return {"hits": self.hits, "total": self.total, "value": self.value, "display": str(self)}


def first_relevant_rank(retrieved: Sequence[Page], gold: set[Page]) -> int | None:
    """1-based rank of the first retrieved chunk on a gold page, or None."""
    return next((rank for rank, page in enumerate(retrieved, 1) if page in gold), None)


def hit_at_k(retrieved: Sequence[Page], gold: set[Page], k: int) -> bool:
    return any(page in gold for page in retrieved[:k])


def recall_at_k(retrieved: Sequence[Page], gold: set[Page], k: int) -> float:
    """Share of distinct gold pages that appear in the top k."""
    return len(gold & set(retrieved[:k])) / len(gold)


def reciprocal_rank(retrieved: Sequence[Page], gold: set[Page]) -> float:
    rank = first_relevant_rank(retrieved, gold)
    return 1 / rank if rank else 0.0


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def percentiles(seconds: Iterable[float]) -> dict:
    values = np.asarray(list(seconds), dtype=float)
    if not len(values):
        return {"n": 0, "p50_s": None, "p95_s": None}
    return {
        "n": len(values),
        "p50_s": float(np.percentile(values, 50)),
        "p95_s": float(np.percentile(values, 95)),
    }


CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}
