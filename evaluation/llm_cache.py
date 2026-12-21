"""
Disk cache for the LLM calls inside the retrieval pipeline (eval only).

Why: every eval query makes 1-2 LLM calls (rewrite, decompose). Without a
cache, re-running the eval costs API quota, can hit Groq free-tier limits
mid-run, and gives slightly different rewrites each time -- so two runs of
the same code can disagree. With it, the first run fills the cache and every
later run is free and identical.

What is cached:
  - rewrite:   the raw LLMService.rewrite_query() output, ONLY on success.
               rewrite_query() returns the raw query when every provider
               fails, so an unchanged result is never cached -- a
               rate-limited run can't freeze a fallback into future runs. guardrails'
               safe_rewrite_query still validates the cached value exactly
               as it would a live one.
  - decompose: the final decompose_query() output, except when it equals the
               heuristic fallback for a comparison query (likely an LLM
               failure, so not frozen into the cache).

The key includes the rewrite prompt fingerprint and model, so editing the
prompt or switching model automatically misses the cache.
"""
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable, List, Optional

from backend.core import prompts
from backend.core.llm_service import (
    decompose_query, decompose_query_heuristic, is_comparison_query,
)

DEFAULT_PATH = Path(__file__).resolve().parent / "cache" / "llm_cache.json"


class LLMCache:
    def __init__(self, path: Path = DEFAULT_PATH, refresh: bool = False):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.data = {}
        if self.path.exists() and not refresh:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(*parts: Any) -> str:
        raw = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str):
        with self._lock:
            if key in self.data:
                self.hits += 1
                return True, self.data[key]
            self.misses += 1
            return False, None

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self.data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)


class CachedRewriteLLM:
    """Wraps an LLMService: rewrite_query() is cached, everything else
    (client, cerebras_client, ...) passes straight through."""

    def __init__(self, llm_service, cache: LLMCache):
        self._llm = llm_service
        self._cache = cache
        variant = getattr(llm_service, "rewrite_variant", None)
        try:
            fp = prompts.fingerprint("query_rewrite", variant) if variant else None
        except Exception:
            fp = None
        self._tag = ("rewrite", variant, fp)

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def rewrite_query(self, query: str, chat_history: Optional[List[Any]] = None) -> str:
        key = self._cache._key(*self._tag, query, chat_history or [])
        found, value = self._cache.get(key)
        if found:
            return value
        value = self._llm.rewrite_query(query, chat_history)   # raises on failure
        if value and value.strip() and value.strip() != query.strip():
            self._cache.put(key, value)                        # only real rewrites
        return value


def cached_decompose(cache: LLMCache) -> Callable:
    def _decompose(query: str, llm_service=None) -> List[str]:
        model = getattr(getattr(llm_service, "_llm", llm_service), "model_name", None)
        key = cache._key("decompose", model, query)
        found, value = cache.get(key)
        if found:
            return value
        value = decompose_query(query, llm_service=llm_service)
        # decompose_query hides LLM failures by falling back to the heuristic.
        # Don't cache a result that looks like that fallback, or one
        # rate-limited run would freeze it into every future run.
        looks_like_fallback = (is_comparison_query(query)
                               and value == decompose_query_heuristic(query))
        if not looks_like_fallback:
            cache.put(key, value)
        return value
    return _decompose
