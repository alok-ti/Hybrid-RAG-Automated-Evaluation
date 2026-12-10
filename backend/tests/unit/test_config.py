"""Unit tests for environment settings and validation."""

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://:redis-password@localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


def test_missing_required_setting_has_clear_field_names() -> None:
    with pytest.raises(ValidationError) as captured:
        Settings(_env_file=None)

    message = str(captured.value)
    assert "DATABASE_URL" in message
    assert "REDIS_URL" in message
    assert "QDRANT_URL" in message


def test_wildcard_cors_is_rejected_when_api_keys_are_set() -> None:
    with pytest.raises(ValidationError, match="CORS_ORIGINS must not contain"):
        Settings(
            _env_file=None,
            **BASE_SETTINGS,
            API_KEYS="first-key,second-key",
            CORS_ORIGINS="*",
        )


def test_settings_secrets_are_masked_in_repr() -> None:
    settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        QDRANT_API_KEY="qdrant-secret-value",
        LLM_API_KEY="llm-secret-value",
        JUDGE_API_KEY="judge-secret-value",
        API_KEYS="api-secret-value",
    )

    assert isinstance(settings.DATABASE_URL, SecretStr)
    rendered = repr(settings)
    for secret in (
        "db-password",
        "redis-password",
        "qdrant-secret-value",
        "llm-secret-value",
        "judge-secret-value",
        "api-secret-value",
    ):
        assert secret not in rendered


def test_embedding_dimension_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, EMBEDDING_DIM=0)


def test_redis_must_use_database_zero() -> None:
    with pytest.raises(ValidationError, match="Redis database 0"):
        Settings(
            _env_file=None,
            **{**BASE_SETTINGS, "REDIS_URL": "redis://localhost:6379/1"},
        )


def test_comma_separated_values_are_normalized() -> None:
    settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        API_KEYS=" first , second ",
        CORS_ORIGINS="https://one.example, https://two.example",
    )

    assert settings.api_key_set == {"first", "second"}
    assert settings.cors_origin_list == ["https://one.example", "https://two.example"]


def test_ingestion_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)

    assert settings.ALLOW_LOCAL is False
    assert settings.GIT_TIMEOUT_SECONDS == 180
    assert settings.EMBEDDING_DEVICE == "cpu"
    assert settings.EMBEDDING_BATCH_SIZE == 32
    assert settings.EMBEDDING_QUERY_PREFIX.startswith("Represent this sentence")


def test_git_timeout_and_embedding_batch_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, GIT_TIMEOUT_SECONDS=0)
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, EMBEDDING_BATCH_SIZE=0)
