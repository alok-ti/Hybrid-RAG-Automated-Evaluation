"""Application configuration loaded from environment variables.

All settings come from the environment (or a ``.env`` file). Secrets are
``SecretStr`` and never appear in ``repr`` or logs. Required variables fail
fast at startup with a readable message.
"""

from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: SecretStr = SecretStr("")
    LLM_MODEL: str = "llama3.1:8b"

    JUDGE_BASE_URL: str = "http://localhost:11434/v1"
    JUDGE_API_KEY: SecretStr = SecretStr("")
    JUDGE_MODEL: str = "llama3.1:8b"

    API_KEYS: SecretStr = SecretStr("")
    CORS_ORIGINS: str = "http://localhost:3000"

    DATA_DIR: Path = Path("data")
    REPOS_DIR: Path = Path("data/repos")
    MODEL_CACHE_DIR: Path = Path("data/models")

    MAX_REPO_MB: int = Field(default=500, gt=0)
    MAX_FILES: int = Field(default=20000, gt=0)
    MAX_FILE_BYTES: int = Field(default=2_000_000, gt=0)
    GIT_TIMEOUT_SECONDS: int = Field(default=180, gt=0)
    ALLOW_LOCAL: bool = False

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

        if self.api_key_set and "*" in self.cors_origin_list:
            raise ValueError(
                "CORS_ORIGINS must not contain '*' when API_KEYS is set; "
                "list explicit origins instead."
            )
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
