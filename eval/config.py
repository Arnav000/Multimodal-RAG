"""Run configs (configs/*.yaml), parsed strictly so a typo fails loudly."""

from dataclasses import dataclass, fields
from pathlib import Path
from types import UnionType
from typing import Literal, get_args, get_origin, get_type_hints

import yaml


@dataclass(frozen=True)
class Chunking:
    unit: Literal["chars"]
    size: int
    overlap: int


@dataclass(frozen=True)
class Embedding:
    model: str


@dataclass(frozen=True)
class Retrieval:
    method: Literal["vector"]
    k: int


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
    chunking: Chunking
    embedding: Embedding
    retrieval: Retrieval
    generation: Generation
    judge: Judge


def _check(value: object, kind: object, where: str) -> object:
    if hasattr(kind, "__dataclass_fields__"):
        return _build(kind, value, where)
    if get_origin(kind) is Literal:
        if value not in get_args(kind):
            raise ValueError(f"{where}: {value!r} not in {get_args(kind)}")
        return value
    allowed = get_args(kind) if isinstance(kind, UnionType) else (kind,)
    allowed = tuple(type(None) if a is None else a for a in allowed)
    if float in allowed:
        allowed += (int,)
    if not isinstance(value, allowed) or (isinstance(value, bool) and bool not in allowed):
        raise ValueError(f"{where}: {value!r} is not {kind}")
    return value


def _build(cls, data: object, where: str):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping")
    hints = get_type_hints(cls)
    unknown, missing = set(data) - set(hints), set(hints) - set(data)
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    return cls(**{name: _check(data[name], kind, f"{where}.{name}") for name, kind in hints.items()})


def load_config(path: Path) -> Config:
    config = _build(Config, yaml.safe_load(Path(path).read_text(encoding="utf-8")), path.name)
    if config.name != Path(path).stem:
        raise ValueError(f"{path.name}: name '{config.name}' must match the file name")
    if not 0 <= config.chunking.overlap < config.chunking.size:
        raise ValueError(f"{path.name}: need 0 <= overlap < size")
    return config
