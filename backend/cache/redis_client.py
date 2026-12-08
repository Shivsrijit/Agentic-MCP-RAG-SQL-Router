# Redis wrapper for response caching (with versioned invalidation), fixed-window
# rate limiting, and background document upload status tracking.
# Includes `InMemoryRedisStore` so API tests run 100% offline without a Redis server.

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Protocol


def normalize_query(query: str) -> str:
    # Handling lowercase, collapse whitespace, and strip trailing punctuation for cache keys.
    collapsed = " ".join(query.strip().lower().split())
    return re.sub(r"[?.!,;:]+$", "", collapsed).strip()


def hash_api_key(api_key: str) -> str:
    # Handling hash API keys before using them in Redis rate-limit keys.
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


class CacheStore(Protocol):
    # Handling async interface implemented by both RedisStore and InMemoryRedisStore.

    async def ping(self) -> bool: ...

    async def get_cache_version(self) -> int: ...

    async def bump_cache_version(self) -> int: ...

    async def get_cached_response(self, query: str) -> dict[str, Any] | None: ...

    async def set_cached_response(
        self, query: str, payload: dict[str, Any], ttl_s: int
    ) -> None: ...

    async def check_rate_limit(
        self, api_key: str, limit_per_min: int
    ) -> tuple[bool, int]: ...

    async def set_doc_status(
        self, doc_id: str, status: str, error: str | None = None
    ) -> None: ...

    async def get_doc_status(self, doc_id: str) -> dict[str, Any] | None: ...


class RedisStore:
    # Handling production Redis store backed by `redis.asyncio.Redis`.

    _VERSION_KEY = "cache_version"

    def __init__(self, redis_url: str) -> None:
        from redis.asyncio import Redis

        self._client: Redis = Redis.from_url(redis_url, decode_responses=True)

    async def close(self) -> None:
        # Closing underlying Redis connection pool.
        await self._client.aclose()

    async def ping(self) -> bool:
        # Returning True if Redis responds to PING.
        return bool(await self._client.ping())

    async def get_cache_version(self) -> int:
        # Returning current global cache version (defaults to 1).
        raw = await self._client.get(self._VERSION_KEY)
        return int(raw) if raw is not None else 1

    async def bump_cache_version(self) -> int:
        # Incrementing `cache_version` to invalidate all cached answers in O(1).
        # Initialize to 1 first if missing so the first bump moves 1 -> 2
        if await self._client.get(self._VERSION_KEY) is None:
            await self._client.setnx(self._VERSION_KEY, 1)
        return int(await self._client.incr(self._VERSION_KEY))

    async def _cache_key(self, query: str) -> str:
        version = await self.get_cache_version()
        digest = hashlib.sha256(normalize_query(query).encode()).hexdigest()
        return f"cache:v{version}:{digest}"

    async def get_cached_response(self, query: str) -> dict[str, Any] | None:
        # Looking up a cached first-turn response for `query`.
        key = await self._cache_key(query)
        raw = await self._client.get(key)
        if not raw:
            return None
        return json.loads(raw)

    async def set_cached_response(
        self, query: str, payload: dict[str, Any], ttl_s: int
    ) -> None:
        # Storing a response in Redis for `ttl_s` seconds.
        if ttl_s <= 0:
            return
        key = await self._cache_key(query)
        await self._client.set(key, json.dumps(payload), ex=ttl_s)

    async def check_rate_limit(
        self, api_key: str, limit_per_min: int
    ) -> tuple[bool, int]:
        # Handling fixed 60-second window rate limiter keyed by hashed API key.
        now = int(time.time())
        bucket = now // 60
        retry_after = max(1, 60 - (now % 60))
        key = f"rl:{hash_api_key(api_key)}:{bucket}"
        count = int(await self._client.incr(key))
        if count == 1:
            await self._client.expire(key, 65)
        return (count <= limit_per_min, retry_after)

    async def set_doc_status(
        self, doc_id: str, status: str, error: str | None = None
    ) -> None:
        # Updating document indexing status hash `doc_status:{id}`.
        key = f"doc_status:{doc_id}"
        await self._client.hset(
            key,
            mapping={
                "document_id": doc_id,
                "status": status,
                "error": error or "",
            },
        )

    async def get_doc_status(self, doc_id: str) -> dict[str, Any] | None:
        # Fetching document indexing status or None if unknown.
        raw = await self._client.hgetall(f"doc_status:{doc_id}")
        if not raw:
            return None
        err = raw.get("error") or None
        return {
            "document_id": raw.get("document_id", doc_id),
            "status": raw.get("status", "queued"),
            "error": err,
        }


class InMemoryRedisStore:
    # Handling in-memory stand-in for RedisStore used by offline unit tests.

    def __init__(self, *, healthy: bool = True) -> None:
        self.healthy = healthy
        self.cache_version = 1
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._rate_counts: dict[str, int] = {}
        self._doc_statuses: dict[str, dict[str, Any]] = {}

    async def ping(self) -> bool:
        # Simulating Redis PING.
        if not self.healthy:
            raise ConnectionError("Redis unavailable")
        return True

    async def get_cache_version(self) -> int:
        # Returning current cache version.
        return self.cache_version

    async def bump_cache_version(self) -> int:
        # Incrementing cache version.
        self.cache_version += 1
        return self.cache_version

    def _cache_key(self, query: str) -> str:
        digest = hashlib.sha256(normalize_query(query).encode()).hexdigest()
        return f"cache:v{self.cache_version}:{digest}"

    async def get_cached_response(self, query: str) -> dict[str, Any] | None:
        # Fetching non-expired cached item.
        key = self._cache_key(query)
        entry = self._cache.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if time.monotonic() > expires_at:
            self._cache.pop(key, None)
            return None
        return payload

    async def set_cached_response(
        self, query: str, payload: dict[str, Any], ttl_s: int
    ) -> None:
        # Storing cached response with TTL.
        if ttl_s <= 0:
            return
        key = self._cache_key(query)
        self._cache[key] = (time.monotonic() + ttl_s, payload)

    async def check_rate_limit(
        self, api_key: str, limit_per_min: int
    ) -> tuple[bool, int]:
        # Handling track request count in the current 60s bucket.
        now = int(time.time())
        bucket = now // 60
        retry_after = max(1, 60 - (now % 60))
        key = f"rl:{hash_api_key(api_key)}:{bucket}"
        self._rate_counts[key] = self._rate_counts.get(key, 0) + 1
        return (self._rate_counts[key] <= limit_per_min, retry_after)

    async def set_doc_status(
        self, doc_id: str, status: str, error: str | None = None
    ) -> None:
        # Storing status in memory.
        self._doc_statuses[doc_id] = {
            "document_id": doc_id,
            "status": status,
            "error": error,
        }

    async def get_doc_status(self, doc_id: str) -> dict[str, Any] | None:
        # Reading status from memory.
        return self._doc_statuses.get(doc_id)
