"""Unit tests for environment settings and validation."""

from pathlib import Path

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


def test_wildcard_cors_is_rejected_even_when_api_keys_are_disabled() -> None:
    with pytest.raises(ValidationError, match="CORS_ORIGINS must list explicit"):
        Settings(_env_file=None, **BASE_SETTINGS, CORS_ORIGINS="*")


def test_settings_secrets_are_masked_in_repr() -> None:
    settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        QDRANT_API_KEY="qdrant-secret-value",
        LLM_API_KEY="llm-secret-value",
        JUDGE_API_KEY="judge-secret-value",
        COHERE_API_KEY="cohere-secret-value",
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
        "cohere-secret-value",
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


def test_empty_api_keys_are_allowed_only_in_development() -> None:
    development = Settings(_env_file=None, **BASE_SETTINGS, APP_ENV=" Development ", API_KEYS=" , ")
    assert development.api_key_set == set()

    with pytest.raises(
        ValidationError,
        match="API_KEYS must contain at least one key unless APP_ENV is development",
    ):
        Settings(_env_file=None, **BASE_SETTINGS, APP_ENV=" Production ", API_KEYS=" , ")

    production = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        APP_ENV="production",
        API_KEYS=" first-service-key ",
    )
    assert production.api_key_set == {"first-service-key"}


def test_ingestion_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)

    assert settings.ALLOW_LOCAL is False
    assert settings.GIT_TIMEOUT_SECONDS == 180
    assert settings.EMBEDDING_DEVICE == "cpu"
    assert settings.EMBEDDING_BATCH_SIZE == 32
    assert settings.EMBEDDING_QUERY_PREFIX.startswith("Represent this sentence")


def test_retrieval_and_reranker_have_bounded_defaults() -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)

    assert settings.RETRIEVE_K == 50
    assert settings.FINAL_K == 8
    assert settings.RERANKER_ENABLED is True
    assert settings.RERANKER_PROVIDER == "cross_encoder"
    assert settings.RERANKER_MAX_LENGTH == 1024
    assert settings.RERANKER_BATCH_SIZE == 16
    assert settings.RERANKER_CONCURRENCY == 1
    assert settings.QUERY_REWRITE_LLM is False


def test_cohere_requires_secret_when_enabled_and_final_k_cannot_exceed_retrieve_k() -> None:
    with pytest.raises(ValidationError, match="COHERE_API_KEY is required"):
        Settings(_env_file=None, **BASE_SETTINGS, RERANKER_PROVIDER="cohere")

    cohere_settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        RERANKER_PROVIDER="cohere",
        COHERE_API_KEY="cohere-token",
    )
    assert cohere_settings.COHERE_API_KEY is not None

    with pytest.raises(ValidationError, match="FINAL_K must not exceed RETRIEVE_K"):
        Settings(_env_file=None, **BASE_SETTINGS, RETRIEVE_K=5, FINAL_K=6)
    with pytest.raises(ValidationError, match="less than or equal to 2"):
        Settings(_env_file=None, **BASE_SETTINGS, RERANKER_CONCURRENCY=3)


def test_git_timeout_and_embedding_batch_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, GIT_TIMEOUT_SECONDS=0)
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, EMBEDDING_BATCH_SIZE=0)


def test_phase5_defaults_and_relative_calibration_path() -> None:
    settings = Settings(
        _env_file=None,
        **BASE_SETTINGS,
        GUARDRAIL_CALIBRATION_PATH="evals/calibration.json",
    )

    expected_calibration_path = Path(__file__).resolve().parents[3] / "evals" / "calibration.json"
    assert expected_calibration_path == settings.GUARDRAIL_CALIBRATION_PATH
    assert settings.GUARDRAIL_FALSE_REFUSAL_CAP == 0.05
    assert settings.GUARDRAIL_STRICT_REGENERATION_ENABLED is False
    assert settings.SEMANTIC_CACHE_ENABLED is True
    assert settings.SEMANTIC_CACHE_TTL_SECONDS == 86400
    assert settings.SEMANTIC_CACHE_MAX_COSINE_DISTANCE == 0.15


def test_phase5_cache_and_calibration_limits_are_validated() -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        Settings(_env_file=None, **BASE_SETTINGS, SEMANTIC_CACHE_TTL_SECONDS=0)
    with pytest.raises(ValidationError, match="less than or equal to 2"):
        Settings(_env_file=None, **BASE_SETTINGS, SEMANTIC_CACHE_MAX_COSINE_DISTANCE=2.1)
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        Settings(_env_file=None, **BASE_SETTINGS, GUARDRAIL_FALSE_REFUSAL_CAP=1.1)
