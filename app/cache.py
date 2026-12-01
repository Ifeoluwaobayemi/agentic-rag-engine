import hashlib
import json
from typing import Optional
import redis.asyncio as redis
from app.config import settings

redis_client = redis.from_url(settings.redis_url, decode_responses=True)


def _normalize_key(query: str, top_k: int) -> str:
    normalized = " ".join(query.strip().lower().split())
    digest = hashlib.sha256(f"{normalized}:{top_k}".encode("utf-8")).hexdigest()
    return f"rag:cache:{digest}"


async def get_cached_response(query: str, top_k: int) -> Optional[dict]:
    key = _normalize_key(query, top_k)
    raw = await redis_client.get(key)
    return json.loads(raw) if raw else None


async def set_cached_response(query: str, top_k: int, payload: dict) -> None:
    key = _normalize_key(query, top_k)
    await redis_client.setex(key, settings.cache_ttl_seconds, json.dumps(payload))
