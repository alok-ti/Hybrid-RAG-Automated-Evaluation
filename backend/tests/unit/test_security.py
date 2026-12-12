"""Unit tests for optional constant-time API-key authentication."""

import pytest

from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import require_api_key

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


@pytest.mark.asyncio
async def test_empty_api_key_list_disables_authentication_in_development() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS, APP_ENV="development")

    await require_api_key(settings=settings, x_api_key=None)


@pytest.mark.asyncio
async def test_valid_api_key_is_accepted() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS, API_KEYS="first, second")

    await require_api_key(settings=settings, x_api_key="second")


@pytest.mark.asyncio
async def test_missing_or_invalid_key_raises_typed_unauthorized_error() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS, API_KEYS="known-key")

    with pytest.raises(AppError) as captured:
        await require_api_key(settings=settings, x_api_key="wrong-key")

    assert captured.value.code == "unauthorized"
    assert captured.value.http_status == 401
    assert "known-key" not in str(captured.value)
