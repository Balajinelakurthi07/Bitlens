"""Unit tests for thread-safe LRU + TTL QueryCache."""

import time
from concurrent.futures import ThreadPoolExecutor
from src.cache import QueryCache


def test_cache_hit_miss_and_normalization():
    cache = QueryCache(max_size=10, ttl_seconds=3600)
    assert cache.get("finance", None, None, "What is Q3 revenue?") is None

    cache.set("finance", None, None, "What is Q3 revenue?", {"answer": "$25B"})
    # Normalized whitespace and case
    hit = cache.get("FINANCE", "", "", "  what   is q3   revenue? ")
    assert hit == {"answer": "$25B"}

    # Different role must miss
    assert cache.get("legal", None, None, "What is Q3 revenue?") is None

    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 2
    assert stats["size"] == 1


def test_cache_lru_eviction_and_clear():
    cache = QueryCache(max_size=2, ttl_seconds=3600)
    cache.set("finance", None, None, "q1", {"a": 1})
    cache.set("finance", None, None, "q2", {"a": 2})
    # Access q1 so q2 becomes LRU
    assert cache.get("finance", None, None, "q1") == {"a": 1}
    # Adding q3 should evict q2
    cache.set("finance", None, None, "q3", {"a": 3})

    assert cache.get("finance", None, None, "q2") is None
    assert cache.get("finance", None, None, "q1") == {"a": 1}
    assert cache.get("finance", None, None, "q3") == {"a": 3}

    cache.clear()
    assert cache.stats()["size"] == 0


def test_cache_ttl_expiration():
    cache = QueryCache(max_size=10, ttl_seconds=0.05)
    cache.set("executive", "legal", "doc1", "risks", {"answer": "none"})
    assert cache.get("executive", "legal", "doc1", "risks") == {"answer": "none"}
    time.sleep(0.08)
    assert cache.get("executive", "legal", "doc1", "risks") is None


def test_cache_thread_safety():
    cache = QueryCache(max_size=128, ttl_seconds=3600)

    def worker(i: int):
        cache.set("finance", None, None, f"query {i}", {"idx": i})
        res = cache.get("finance", None, None, f"query {i}")
        assert res == {"idx": i}

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(64)))

    assert cache.stats()["size"] == 64
