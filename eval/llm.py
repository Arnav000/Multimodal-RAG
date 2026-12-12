"""Gemini calls for the eval, cached on disk so reruns are free and deterministic.

Every call is keyed by a hash of (kind, model, input, settings). A cached
result also stores the latency measured when the call was really made, so
latency stats survive reruns instead of collapsing to cache-read time.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "llm.sqlite"
EMBED_BATCH = 100
RETRYABLE = {429, 500, 502, 503, 504}
RETRY_BUDGET_S = 20 * 60  # free-tier models hit per-minute limits and overload (503) bursts lasting minutes

# USD per 1M tokens, Gemini API paid tier, standard (non-batch) list prices,
# read from https://aistudio.google.com/docs/pricing on 2026-12-12.
# Both flash prices double on 2027-01-01 ($1.50 in / $7.50 out); update then.
# Free-tier usage costs nothing; these give the "what it would cost" estimate.
PRICES = {
    "gemini-3.6-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
}


@dataclass(frozen=True)
class Generated:
    text: str
    model_version: str
    input_tokens: int
    output_tokens: int  # includes thinking tokens, which are billed as output
    latency_s: float

    def cost_usd(self, model: str) -> float | None:
        price = PRICES.get(model)
        if price is None:
            return None
        return (self.input_tokens * price["input"] + self.output_tokens * price["output"]) / 1e6


def cache_key(kind: str, model: str, payload: object) -> str:
    blob = json.dumps([kind, model, payload], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DailyQuotaExceeded(RuntimeError):
    """A per-day quota: retrying within minutes cannot help."""


def _with_retries(call, timing: list | None = None):
    """Run call(), retrying overloads and network drops. If timing is given, append the
    duration of the attempt that succeeded, so latency excludes time spent waiting to retry."""
    import httpx2
    from google.genai import errors

    waited, attempt = 0, 0
    while True:
        try:
            start = time.perf_counter()
            result = call()
            if timing is not None:
                timing.append(time.perf_counter() - start)
            return result
        except errors.APIError as e:
            if "per day" in str(e).lower():
                limit = re.search(r"metric: ([^,]+), limit: (\d+), model: ([\w.-]+)", str(e))
                which = f"{limit.group(3)} allows {limit.group(2)} requests/day ({limit.group(1)})" if limit else "a per-day limit"
                retry = re.search(r"retry in ((?:\d+h)?(?:\d+m)?)", str(e))
                raise DailyQuotaExceeded(
                    f"Gemini daily quota used up: {which}. Everything finished so far is cached; "
                    f"rerun the same command {'in ' + retry.group(1) if retry else 'after the quota resets'}."
                ) from e
            wait = min(60, 2 ** (attempt + 2))
            if e.code not in RETRYABLE or waited + wait > RETRY_BUDGET_S:
                raise
            attempt += 1
            waited += wait
            print(f"  Gemini {e.code}, retrying in {wait}s (waited {waited - wait}s of {RETRY_BUDGET_S}s)")
            time.sleep(wait)
        except httpx2.TransportError as e:  # network drop (DNS, reset, timeout): same budget
            wait = min(60, 2 ** (attempt + 2))
            if waited + wait > RETRY_BUDGET_S:
                raise
            attempt += 1
            waited += wait
            print(f"  network error ({type(e).__name__}), retrying in {wait}s")
            time.sleep(wait)


class CacheMiss(RuntimeError):
    """Raised in offline mode when a call is not in the cache."""


class Gemini:
    def __init__(self, client=None, cache_path: Path = CACHE_PATH, offline: bool = False):
        self._client = client
        self.offline = offline
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value BLOB)")

    @property
    def client(self):
        if self.offline:
            raise CacheMiss("offline mode: this call is not in the cache")
        if self._client is None:  # only needs a key when something isn't cached
            from dotenv import load_dotenv
            from google import genai

            load_dotenv()
            self._client = genai.Client()
        return self._client

    def close(self) -> None:
        self._db.close()

    def copy_to(self, other: "Gemini", keys: list[str]) -> None:
        for key in keys:
            value = self._get(key)
            if value is None:
                raise CacheMiss(f"cannot copy {key[:12]}: not cached")
            other._put(key, value)

    def _get(self, key: str):
        row = self._db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _put(self, key: str, value) -> None:
        self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
        self._db.commit()

    def embed_documents(self, model: str, texts: list[str]) -> np.ndarray:
        """One row per text. Uncached texts are embedded in batches."""
        keys = [cache_key("embed", model, t) for t in texts]
        found = {k: v for k in set(keys) if (v := self._get(k)) is not None}
        todo = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in found))
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start : start + EMBED_BATCH]
            print(f"  embedding chunks {start + 1}-{start + len(batch)} of {len(todo)} uncached")
            resp = _with_retries(lambda: self.client.models.embed_content(model=model, contents=batch))
            for text, emb in zip(batch, resp.embeddings, strict=True):
                vec = np.asarray(emb.values, dtype=np.float32).tobytes()
                key = cache_key("embed", model, text)
                self._put(key, vec)
                found[key] = vec
        return np.stack([np.frombuffer(found[k], dtype=np.float32) for k in keys])

    def embed_query(self, model: str, text: str) -> tuple[np.ndarray, float]:
        """One call per query, like the app, so the latency is realistic."""
        key = cache_key("embed_query", model, text)
        if (hit := self._get(key)) is not None:
            data = json.loads(hit)
            return np.asarray(data["vector"], dtype=np.float32), data["latency_s"]
        timing: list[float] = []
        resp = _with_retries(lambda: self.client.models.embed_content(model=model, contents=text), timing)
        latency = timing[0]
        vector = resp.embeddings[0].values
        self._put(key, json.dumps({"vector": vector, "latency_s": latency}))
        return np.asarray(vector, dtype=np.float32), latency

    def generate(self, model: str, prompt: str, settings: dict | None = None) -> Generated:
        """settings=None sends no config at all, exactly like the app."""
        key = cache_key("generate", model, [prompt, settings])
        if (hit := self._get(key)) is not None:
            return Generated(**json.loads(hit))
        kwargs = {}
        if settings is not None:
            from google.genai import types

            kwargs["config"] = types.GenerateContentConfig(**settings)
        timing: list[float] = []
        resp = _with_retries(
            lambda: self.client.models.generate_content(model=model, contents=prompt, **kwargs), timing
        )
        usage = resp.usage_metadata
        result = Generated(
            text=resp.text or "",
            model_version=resp.model_version or model,
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=(usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
            latency_s=timing[0],
        )
        self._put(key, json.dumps(asdict(result)))
        return result
