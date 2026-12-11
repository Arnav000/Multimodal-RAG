"""Run configs (configs/*.yaml), parsed strictly so a typo fails loudly.

Each ablation config names its `parent` and the one `change` it makes, so the
report can show what each row adds over the row it builds on.
"""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from types import NoneType, UnionType
from typing import Literal, get_args, get_origin, get_type_hints

import yaml


@dataclass(frozen=True)
class Chunking:
    unit: Literal["chars", "tokens"]  # tokens = tiktoken cl100k_base
    size: int
    overlap: int


@dataclass(frozen=True)
class Embedding:
    model: str


@dataclass(frozen=True)
class Retrieval:
    method: Literal["vector", "hybrid"]
    k: int  # chunks given to the generator
    depth: int = 50  # hybrid: top-N from each of BM25 and vector fed into fusion
    rrf_k: int = 60  # hybrid: reciprocal rank fusion constant


@dataclass(frozen=True)
class Rerank:
    model: str
    candidates: int  # first-stage chunks the cross-encoder rescores


@dataclass(frozen=True)
class Refusal:
    # Refuse without calling the LLM if the top reranker score is below this.
    # None = not tuned yet; set it with `python -m eval.tune_refusal`.
    min_rerank_score: float | None


@dataclass(frozen=True)
class Generation:
    model: str
    temperature: float | None


@dataclass(frozen=True)
class Judge:
    model: str
    temperature: float
    seed: int


@dataclass(frozen=True)
class Config:
    name: str
    parent: str | None
    change: str
    chunking: Chunking
    embedding: Embedding
    retrieval: Retrieval
    generation: Generation
    judge: Judge
    rerank: Rerank | None = None
    refusal: Refusal | None = None


def _is_dataclass(kind: object) -> bool:
    return isinstance(kind, type) and dataclasses.is_dataclass(kind)


def _check(value: object, kind: object, where: str) -> object:
    if _is_dataclass(kind):
        return _build(kind, value, where)
    if get_origin(kind) is Literal:
        if value not in get_args(kind):
            raise ValueError(f"{where}: {value!r} not in {get_args(kind)}")
        return value
    allowed = get_args(kind) if isinstance(kind, UnionType) else (kind,)
    if value is None and NoneType in allowed:
        return None
    for sub in allowed:
        if _is_dataclass(sub):
            return _build(sub, value, where)
    if float in allowed:
        allowed += (int,)
    if not isinstance(value, allowed) or (isinstance(value, bool) and bool not in allowed):
        raise ValueError(f"{where}: {value!r} is not {kind}")
    return value


def _build(cls, data: object, where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping")
    hints = get_type_hints(cls)
    required = {
        f.name for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    unknown, missing = set(data) - set(hints), required - set(data)
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    return cls(**{name: _check(data[name], hints[name], f"{where}.{name}") for name in data})


def load_config(path: Path) -> Config:
    path = Path(path)
    config = _build(Config, yaml.safe_load(path.read_text(encoding="utf-8")), path.name)
    if config.name != path.stem:
        raise ValueError(f"{path.name}: name '{config.name}' must match the file name")
    if not 0 <= config.chunking.overlap < config.chunking.size:
        raise ValueError(f"{path.name}: need 0 <= overlap < size")
    if config.rerank and config.rerank.candidates < config.retrieval.k:
        raise ValueError(f"{path.name}: rerank.candidates must be >= retrieval.k")
    if config.refusal and not config.rerank:
        raise ValueError(f"{path.name}: refusal needs rerank (it thresholds the reranker score)")
    return config
