"""Security middleware: API key authentication + per-IP rate limiting.

Auth
----
Pass the key in the X-API-Key header.
If API_KEYS is empty the service runs in dev mode (no auth check).

Rate limiting
-------------
Sliding-window counter stored in Redis.
Default: 20 requests per 60 seconds per client IP (configurable in settings).
Returns HTTP 429 with a Retry-After header when exceeded.

Excluded paths: /health, /metrics (always open).
"""

from __future__ import annotations

import logging
import time

import redis.asyncio as aioredis
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config.settings import settings

logger = logging.getLogger(__name__)

_OPEN_PATHS = {"/health", "/metrics", "/docs", "/openapi.json"}


class AuthRateLimitMiddleware(BaseHTTPMiddleware):
    """Auth + rate-limit middleware.

    Registered at import time (before the app starts), so it creates its
    own Redis connection pool rather than receiving one from lifespan.
    """

    def __init__(self, app, redis_url: str | None = None) -> None:
        super().__init__(app)
        url = redis_url or settings.REDIS_URL
        self._redis = aioredis.Redis.from_url(url, decode_responses=True)
        self._valid_keys: set[str] = {
            k.strip() for k in settings.API_KEYS.split(",") if k.strip()
        }
        self._dev_mode = not self._valid_keys
        if self._dev_mode:
            logger.warning(
                "API_KEYS not configured — running in dev mode (no authentication)"
            )

    async def dispatch(self, request: Request, call_next):
        if request.url.path in _OPEN_PATHS:
            return await call_next(request)

        # ── Auth ──────────────────────────────────────────────────────────
        if not self._dev_mode:
            api_key = request.headers.get("X-API-Key", "")
            if api_key not in self._valid_keys:
                logger.warning(
                    "Rejected request from %s — invalid API key", request.client.host
                )
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing API key"},
                )

        # ── Rate limiting (sliding window via Redis sorted set) ───────────
        client_ip = request.client.host if request.client else "unknown"
        rl_key = f"rl:{client_ip}"
        now = time.time()
        window_start = now - settings.RATE_LIMIT_WINDOW_SECONDS

        try:
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(rl_key, 0, window_start)
            pipe.zadd(rl_key, {f"{now}": now})
            pipe.zcard(rl_key)
            pipe.expire(rl_key, settings.RATE_LIMIT_WINDOW_SECONDS)
            _, _, count, _ = await pipe.execute()

            if count > settings.RATE_LIMIT_REQUESTS:
                logger.warning("Rate limit exceeded for IP %s", client_ip)
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded"},
                    headers={"Retry-After": str(settings.RATE_LIMIT_WINDOW_SECONDS)},
                )
        except Exception as exc:
            # Redis unavailable → allow the request through rather than blocking all traffic
            logger.error("Rate-limit Redis error (%s); skipping check", exc)

        return await call_next(request)
