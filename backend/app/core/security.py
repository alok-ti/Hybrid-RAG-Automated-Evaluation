"""API key authentication dependency.

When ``API_KEYS`` is empty, authentication is disabled and every request is
allowed; settings permit that only for ``APP_ENV=development``. When it is set,
requests must present a matching ``X-API-Key`` header. Keys are compared in
constant time.
"""

import hmac
from typing import Annotated

from fastapi import Depends, Header

from app.core.config import Settings, get_settings
from app.core.errors import AppError


async def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Reject requests with a missing or invalid API key when keys are set."""
    keys = settings.api_key_set
    if not keys:
        return
    candidate = x_api_key.encode("utf-8") if x_api_key is not None else b""
    if x_api_key is None or not any(
        hmac.compare_digest(candidate, key.encode("utf-8")) for key in keys
    ):
        raise AppError("Invalid or missing API key", code="unauthorized", http_status=401)
