"""Application configuration loaded from environment variables.

All settings come from the environment (or a ``.env`` file). Secrets are
``SecretStr`` and never appear in ``repr`` or logs. Required variables fail
fast at startup with a readable message.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSUFFICIENT_SOURCES_MESSAGE = (
    "The provided sources do not contain enough information to answer this question."
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime configuration for the Codebase RAG Engine backend."""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: SecretStr
    REDIS_URL: SecretStr
    QDRANT_URL: SecretStr
    QDRANT_API_KEY: SecretStr | None = None

    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = Field(default=384, gt=0)
    EMBEDDING_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "
    EMBEDDING_BATCH_SIZE: int = Field(default=32, gt=0)
    EMBEDDING_DEVICE: str = "cpu"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_ENABLED: bool = True
    RERANKER_PROVIDER: Literal["cross_encoder", "cohere"] = "cross_encoder"
    RERANKER_DEVICE: str = "cpu"
    RERANKER_MAX_LENGTH: int = Field(default=1024, gt=0)
    RERANKER_BATCH_SIZE: int = Field(default=16, gt=0)
    RERANKER_CONCURRENCY: int = Field(default=1, ge=1, le=2)
    COHERE_API_KEY: SecretStr | None = None
    COHERE_RERANKER_MODEL: str = "rerank-v3.5"

    RETRIEVE_K: int = Field(default=50, gt=0)
    FINAL_K: int = Field(default=8, gt=0)
    QUERY_REWRITE_LLM: bool = False

    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: SecretStr = SecretStr("")
    LLM_MODEL: str = "llama3.1:8b"
    LLM_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0, le=600)
    LLM_CONNECT_RETRIES: int = Field(default=1, ge=0, le=3)
    CONTEXT_MAX_TOKENS: int = Field(default=12000, gt=0)

    GUARDRAIL_CALIBRATION_PATH: Path = _REPOSITORY_ROOT / "evals" / "calibration.json"
    GUARDRAIL_FALSE_REFUSAL_CAP: float = Field(default=0.05, ge=0.0, le=1.0)
    GUARDRAIL_STRICT_REGENERATION_ENABLED: bool = False

    SEMANTIC_CACHE_ENABLED: bool = True
    SEMANTIC_CACHE_TTL_SECONDS: int = Field(default=86400, gt=0)
    SEMANTIC_CACHE_MAX_COSINE_DISTANCE: float = Field(default=0.15, ge=0.0, le=2.0)

    JUDGE_BASE_URL: str = "http://localhost:11434/v1"
    JUDGE_API_KEY: SecretStr = SecretStr("")
    JUDGE_MODEL: str = "llama3.1:8b"
    JUDGE_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0, le=600)
    EVAL_DATASET_PATH: Path = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
    EVAL_GENERATION_TIMEOUT_SECONDS: float = Field(default=180.0, gt=0, le=1800)
    EVAL_JUDGE_CONCURRENCY: int = Field(default=4, ge=1, le=32)
    EVAL_QUESTION_TIMEOUT_SECONDS: float = Field(default=180.0, gt=0, le=1800)
    EVAL_JUDGE_RATE_LIMIT_RETRIES: int = Field(default=2, ge=0, le=8)
    EVAL_JUDGE_RETRY_BACKOFF_SECONDS: float = Field(default=1.0, ge=0.0, le=60.0)
    EVAL_JUDGE_MAX_BACKOFF_SECONDS: float = Field(default=8.0, gt=0.0, le=300.0)
    EVAL_RUN_TIMEOUT_SECONDS: int = Field(default=28800, gt=0)
    EVAL_RUN_STUCK_SECONDS: int = Field(default=30000, gt=0)

    API_KEYS: SecretStr = SecretStr("")
    CORS_ORIGINS: str = "http://localhost:3000"

    RATE_LIMIT_WINDOW_SECONDS: int = Field(default=60, ge=1, le=3600)
    RATE_LIMIT_QUERY_REQUESTS: int = Field(default=60, ge=1, le=100_000)
    RATE_LIMIT_INGEST_REQUESTS: int = Field(default=10, ge=1, le=10_000)
    RATE_LIMIT_EVAL_REQUESTS: int = Field(default=5, ge=1, le=10_000)

    MAX_REQUEST_BODY_BYTES: int = Field(default=1_048_576, ge=1024, le=10_485_760)
    MAX_QUERY_STRING_BYTES: int = Field(default=4096, ge=128, le=65_536)

    ARQ_QUEUE_NAME: str = "arq:queue"
    INGEST_JOB_TIMEOUT_SECONDS: int = Field(default=3600, gt=0)
    INGEST_LOCK_TTL_SECONDS: int = Field(default=300, ge=3)
    INGEST_JOB_STUCK_SECONDS: int = Field(default=600, gt=0)

    DATA_DIR: Path = Path("data")
    REPOS_DIR: Path = Path("data/repos")
    MODEL_CACHE_DIR: Path = Path("data/models")

    MAX_REPO_MB: int = Field(default=500, gt=0)
    MAX_FILES: int = Field(default=20000, gt=0)
    MAX_FILE_BYTES: int = Field(default=2_000_000, gt=0)
    GIT_TIMEOUT_SECONDS: int = Field(default=180, gt=0)
    ALLOW_LOCAL: bool = False

    @field_validator("GUARDRAIL_CALIBRATION_PATH", "EVAL_DATASET_PATH", mode="before")
    @classmethod
    def _resolve_evaluation_paths(cls, value: object) -> object:
        if isinstance(value, str | Path):
            path = Path(value)
            return path if path.is_absolute() else _REPOSITORY_ROOT / path
        return value

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.upper()
        return value

    @field_validator("LOG_LEVEL")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        allowed_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if value not in allowed_levels:
            raise ValueError(f"LOG_LEVEL must be one of {', '.join(sorted(allowed_levels))}")
        return value

    @model_validator(mode="after")
    def _validate_configuration(self) -> "Settings":
        database_url = self.DATABASE_URL.get_secret_value()
        if not database_url.startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must use the postgresql+asyncpg:// scheme")

        redis_url = self.REDIS_URL.get_secret_value()
        parsed_redis_url = urlsplit(redis_url)
        database_path = parsed_redis_url.path
        query_databases = parse_qs(parsed_redis_url.query).get("db", ["0"])
        if database_path not in {"", "/", "/0"} or query_databases != ["0"]:
            raise ValueError("REDIS_URL must use Redis database 0; RediSearch does not support DBs")

        if "*" in self.cors_origin_list:
            raise ValueError("CORS_ORIGINS must list explicit HTTP(S) origins; '*' is not allowed")
        for origin in self.cors_origin_list:
            parsed_origin = urlsplit(origin)
            try:
                has_valid_port = parsed_origin.port is None or 1 <= parsed_origin.port <= 65535
            except ValueError:
                has_valid_port = False
            if (
                parsed_origin.scheme not in {"http", "https"}
                or parsed_origin.hostname is None
                or parsed_origin.username is not None
                or parsed_origin.password is not None
                or parsed_origin.path != ""
                or parsed_origin.query
                or parsed_origin.fragment
                or not has_valid_port
            ):
                raise ValueError(f"CORS_ORIGINS entry is not a valid origin: {origin!r}")
        cohere_key = self.COHERE_API_KEY.get_secret_value().strip() if self.COHERE_API_KEY else ""
        if self.RERANKER_ENABLED and self.RERANKER_PROVIDER == "cohere" and not cohere_key:
            raise ValueError("COHERE_API_KEY is required when the Cohere reranker is enabled")
        if self.APP_ENV.strip().casefold() != "development" and not self.api_key_set:
            raise ValueError("API_KEYS must contain at least one key unless APP_ENV is development")
        if self.FINAL_K > self.RETRIEVE_K:
            raise ValueError("FINAL_K must not exceed RETRIEVE_K")
        if not self.ARQ_QUEUE_NAME.startswith("arq:") or len(self.ARQ_QUEUE_NAME) > 128:
            raise ValueError("ARQ_QUEUE_NAME must be a bounded name with the arq: prefix")
        for field_name in (
            "RERANKER_MODEL",
            "RERANKER_DEVICE",
            "COHERE_RERANKER_MODEL",
            "LLM_BASE_URL",
            "LLM_MODEL",
            "JUDGE_BASE_URL",
            "JUDGE_MODEL",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        judge_url = urlsplit(self.JUDGE_BASE_URL)
        if judge_url.scheme not in {"http", "https"} or judge_url.hostname is None:
            raise ValueError("JUDGE_BASE_URL must be an absolute HTTP or HTTPS URL")
        if self.EVAL_JUDGE_MAX_BACKOFF_SECONDS < self.EVAL_JUDGE_RETRY_BACKOFF_SECONDS:
            raise ValueError("EVAL_JUDGE_MAX_BACKOFF_SECONDS must not be below the base backoff")
        if self.EVAL_RUN_STUCK_SECONDS <= self.EVAL_RUN_TIMEOUT_SECONDS:
            raise ValueError("EVAL_RUN_STUCK_SECONDS must exceed EVAL_RUN_TIMEOUT_SECONDS")
        return self

    @property
    def api_key_set(self) -> set[str]:
        """Parsed API keys from the comma-separated API_KEYS variable."""
        values = self.API_KEYS.get_secret_value()
        return {key.strip() for key in values.split(",") if key.strip()}

    @property
    def cors_origin_list(self) -> list[str]:
        """Parsed CORS origins from the comma-separated CORS_ORIGINS variable."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings; report field paths without echoing input secrets."""
    try:
        return Settings()  # type: ignore[call-arg]  # values are loaded from environment sources
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise RuntimeError(f"Invalid configuration: {details}") from exc
