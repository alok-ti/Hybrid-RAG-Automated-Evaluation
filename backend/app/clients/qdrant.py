"""Qdrant async client factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.config import Settings

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient


def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Create an async Qdrant client from settings (API key optional)."""
    from qdrant_client import AsyncQdrantClient

    api_key = (
        settings.QDRANT_API_KEY.get_secret_value()
        if settings.QDRANT_API_KEY and settings.QDRANT_API_KEY.get_secret_value()
        else None
    )
    return AsyncQdrantClient(
        url=settings.QDRANT_URL.get_secret_value(), api_key=api_key, timeout=10
    )
