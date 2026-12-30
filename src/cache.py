"""Thread-safe LRU + TTL query cache for BitLens."""

import copy
import json
from src.runtime import REDIS_URL, redis_client
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple


CacheKey = Tuple[str, str, str, str]


class QueryCache:
    """Thread-safe LRU cache with 1-hour TTL keyed by (role, department_id, doc_id, normalized_query)."""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._entries: OrderedDict[CacheKey, Tuple[float, Dict[str, Any]]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _normalize_query(query: str) -> str:
        return " ".join((query or "").strip().lower().split())

    @classmethod
    def make_key(
        cls,
        role: str,
        department_id: Optional[str],
        doc_id: Optional[str],
        query: str,
    ) -> CacheKey:
        return (
            (role or "finance").strip().lower(),
            str(department_id).strip().lower() if department_id else "",
            str(doc_id).strip() if doc_id else "",
            cls._normalize_query(query),
        )

    def get(
        self,
        role: str,
        department_id: Optional[str],
        doc_id: Optional[str],
        query: str,
    ) -> Optional[Dict[str, Any]]:
        """Returns a cached response dict if present and unexpired, else None."""
        key = self.make_key(role, department_id, doc_id, query)
        now = time.monotonic()

        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                del self._entries[key]
                self._misses += 1
                return None

            self._entries.move_to_end(key)
            self._hits += 1
            return copy.deepcopy(value)

    def set(
        self,
        role: str,
        department_id: Optional[str],
        doc_id: Optional[str],
        query: str,
        value: Dict[str, Any],
    ) -> None:
        """Stores a response dict under the normalized composite key with TTL."""
        key = self.make_key(role, department_id, doc_id, query)
        expires_at = time.monotonic() + self.ttl_seconds

        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (expires_at, copy.deepcopy(value))

            while len(self._entries) > self.max_size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Clears all cached query responses (e.g., after a new document finishes indexing)."""
        with self._lock:
            self._entries.clear()

    def stats(self) -> Dict[str, int]:
        """Returns cache hit/miss counts and current active entry count (evicting expired items)."""
        now = time.monotonic()
        with self._lock:
            expired_keys = [k for k, (exp, _) in self._entries.items() if now >= exp]
            for k in expired_keys:
                del self._entries[k]
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._entries),
            }


query_cache = QueryCache()


class RedisCache(QueryCache):
    """Use generation keys so invalidation never flushes unrelated Redis data."""

    def _key(self, role, department_id, doc_id, query):
        import hashlib
        from src.config import settings
        epoch = redis_client().get("bl:epoch") or b"0"
        key = self.make_key(role, department_id, doc_id, query)
        return "bl:answer:" + hashlib.sha256(epoch + json.dumps(
            [settings.GEMINI_MODEL, key]).encode()).hexdigest()

    def get(self, role, department_id, doc_id, query):
        raw = redis_client().get(self._key(role, department_id, doc_id, query))
        redis_client().incr("bl:hits" if raw else "bl:misses")
        return json.loads(raw) if raw else None

    def set(self, role, department_id, doc_id, query, value):
        redis_client().setex(self._key(role, department_id, doc_id, query),
                             self.ttl_seconds, json.dumps(value))

    def clear(self):
        redis_client().incr("bl:epoch")

    def stats(self):
        hits, misses = redis_client().mget("bl:hits", "bl:misses")
        return {"hits": int(hits or 0), "misses": int(misses or 0),
                "size": sum(1 for _ in redis_client().scan_iter("bl:answer:*"))}


if REDIS_URL:
    query_cache = RedisCache()
