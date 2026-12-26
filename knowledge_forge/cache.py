"""Shared Redis coordination for BM25 caches and per-client rate limits."""
from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid

from knowledge_forge.config import get_settings

logger = logging.getLogger(__name__)

_redis_client = None
_redis_failed_at = 0.0
_RETRY_SECONDS = 30.0
_local_version = 0
_lock = threading.Lock()


def _get_redis():
    """Return a connected Redis client, or None. Thread-safe; retries every 30 s after a failure."""
    global _redis_client, _redis_failed_at
    if _redis_client is not None:
        return _redis_client
    if not get_settings().redis_url:
        return None
    with _lock:
        if _redis_client is not None:
            return _redis_client
        if _redis_failed_at and time.monotonic() - _redis_failed_at < _RETRY_SECONDS:
            return None
        try:
            import redis

            client = redis.from_url(get_settings().redis_url, decode_responses=True, socket_timeout=5)
            client.ping()
            _redis_client = client
            logger.info("Connected to Redis for KB cache coordination.")
            return client
        except Exception as exc:
            logger.warning("Redis unavailable (%s); using in-process cache only.", type(exc).__name__)
            _redis_failed_at = time.monotonic()
            return None


# One atomic check per request. Use the Redis clock across workers and a unique
# member per hit, including when two requests arrive in the same microsecond.
_RATE_LIMIT_SCRIPT = """
local clock = redis.call('TIME')
local now = clock[1] * 1000000 + clock[2]
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - 60000000)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then
    return 0
end
redis.call('ZADD', KEYS[1], now, ARGV[2])
redis.call('EXPIRE', KEYS[1], 60)
return 1
"""


def try_rate_limit(key: str, per_minute: int) -> bool | None:
    """Return True for admission, False for rejection, or None for local fallback."""
    client = _get_redis()
    if client is None:
        return None
    identifier = hashlib.sha256(key.encode()).hexdigest()
    try:
        return bool(client.eval(_RATE_LIMIT_SCRIPT, 1, f"kf:rate:{identifier}", per_minute, uuid.uuid4().hex))
    except Exception as exc:
        logger.warning("Redis rate limit unavailable (%s), using local limits.", type(exc).__name__)
        return None


def get_kb_version() -> int:
    client = _get_redis()
    if client:
        try:
            val = client.get(get_settings().kb_cache_version_key)
            return int(val) if val else 0
        except Exception as exc:
            logger.warning("Redis get version failed: %s", type(exc).__name__)
    return _local_version


def bump_kb_version() -> int:
    client = _get_redis()
    if client:
        try:
            return int(client.incr(get_settings().kb_cache_version_key))
        except Exception as exc:
            logger.warning("Redis bump version failed: %s", type(exc).__name__)
    global _local_version
    with _lock:
        _local_version += 1
        return _local_version


def reset_kb_version() -> None:
    client = _get_redis()
    if client:
        try:
            client.set(get_settings().kb_cache_version_key, 0)
            return
        except Exception as exc:
            logger.warning("Redis reset version failed: %s", type(exc).__name__)
    global _local_version
    _local_version = 0


def redis_health_check() -> bool:
    client = _get_redis()
    if not client:
        return not get_settings().redis_url
    try:
        client.ping()
        return True
    except Exception:
        return False


def reset_cache_client() -> None:
    """Drop the cached Redis client (used by tests and after config changes)."""
    global _redis_client, _local_version, _redis_failed_at
    with _lock:
        _redis_client = None
        _redis_failed_at = 0.0
        _local_version = 0
