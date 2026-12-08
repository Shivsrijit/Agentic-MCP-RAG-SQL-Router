# Constant-time API key authentication and Redis-backed rate limiting.

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status


async def require_api_key_and_rate_limit(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    """Verify `X-API-Key` using constant-time comparison and enforce per-minute rate limit."""
    deps = request.app.state.deps
    expected_key = deps.settings.app_api_key

    if not x_api_key or not expected_key or not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )

    allowed, retry_after = await deps.cache.check_rate_limit(
        x_api_key, deps.settings.rate_limit_per_min
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded.",
            headers={"Retry-After": str(retry_after)},
        )
    return x_api_key


AuthDep = Annotated[str, Depends(require_api_key_and_rate_limit)]
