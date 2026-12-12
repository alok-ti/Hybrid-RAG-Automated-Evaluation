"""Typed application errors and FastAPI exception handlers (contract C10).

Every API error — application errors, validation errors, HTTP errors and
unhandled exceptions — returns the single schema::

    {"error": {"code": "internal_error", "message": "Internal server error", "request_id": "req-1"}}

Unhandled exceptions log a full stack trace but return a generic message so
internal details never leak to clients.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.core.logging import get_logger, get_request_id

logger = get_logger(__name__)


class AppError(Exception):
    """Base class for all application errors."""

    code: str = "internal_error"
    http_status: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status


class BadRequestError(AppError):
    """The request is malformed or semantically invalid."""

    code = "bad_request"
    http_status = 400


class NotFoundError(AppError):
    """The requested resource does not exist."""

    code = "not_found"
    http_status = 404


class ConflictError(AppError):
    """The request conflicts with the current state of the resource."""

    code = "conflict"
    http_status = 409


class QueueUnavailableError(AppError):
    """A durable ingestion job could not be handed to the background queue."""

    code = "queue_unavailable"
    http_status = 503


class RateLimitExceededError(AppError):
    """A caller exceeded a fixed-window API-key or peer-IP quota."""

    code = "rate_limited"
    http_status = 429

    def __init__(self, *, retry_after: int) -> None:
        super().__init__("Request rate limit exceeded")
        self.retry_after = max(1, retry_after)


class RateLimitBackendUnavailableError(AppError):
    """Redis could not make an authoritative rate-limit decision."""

    code = "rate_limit_unavailable"
    http_status = 503

    def __init__(self) -> None:
        super().__init__("Rate limiting is temporarily unavailable")


class RequestTooLargeError(AppError):
    """A request body exceeded the configured byte limit."""

    code = "request_too_large"
    http_status = 413


class QueryStringTooLargeError(AppError):
    """A URL query string exceeded the configured byte limit."""

    code = "query_string_too_large"
    http_status = 414


class IngestionError(AppError):
    """Base class for typed ingestion and indexing failures."""

    code = "ingestion_error"
    http_status = 500


class InvalidRepositoryUrlError(BadRequestError):
    """The repository URL is not a supported public GitHub HTTPS URL."""

    code = "invalid_repository_url"


class LocalRepositoryDisabledError(BadRequestError):
    """A local repository source was requested while local mode is disabled."""

    code = "local_repository_disabled"


class GitOperationError(IngestionError):
    """A Git operation failed or exceeded its configured timeout."""

    code = "git_operation_failed"


class RepositoryLimitError(IngestionError):
    """A repository exceeds configured size or file-count limits."""

    code = "repository_limit_exceeded"
    http_status = 413


class RepositoryFileReadError(IngestionError):
    """A verified tracked source file could not be read."""

    code = "repository_file_read_failed"


class ChunkingError(IngestionError):
    """A source file cannot be represented within the embedding token limit."""

    code = "chunking_failed"


class EmbeddingError(IngestionError):
    """A model could not create a valid, non-truncated embedding."""

    code = "embedding_failed"


class CollectionConfigurationError(IngestionError):
    """An existing Qdrant collection has an incompatible vector configuration."""

    code = "collection_configuration_mismatch"


class IndexingError(IngestionError):
    """A Qdrant indexing operation failed."""

    code = "indexing_failed"


class RepoRegistryError(IngestionError):
    """The persistent local repository registry cannot be read or updated."""

    code = "repo_registry_failed"


class RetrievalError(AppError):
    """A retrieval backend or result failed validation."""

    code = "retrieval_failed"


class ContextBuildError(RetrievalError):
    """Retrieved evidence could not be safely prepared for the answer prompt."""

    code = "context_build_failed"


class LLMClientError(AppError):
    """An OpenAI-compatible model stream could not be opened or completed."""

    code = "llm_error"
    http_status = 502


class PromptError(AppError):
    """A versioned prompt file is missing or malformed."""

    code = "prompt_error"


class HybridSearchError(RetrievalError):
    """A Qdrant dense-sparse fusion request failed."""

    code = "hybrid_search_failed"


class RerankerError(RetrievalError):
    """A local or remote reranker failed to produce valid scores."""

    code = "reranker_failed"


class RerankerDisabledError(BadRequestError):
    """Hybrid reranking was requested while reranking is disabled."""

    code = "reranker_disabled"


class QueryRewriteError(RetrievalError):
    """An enabled upstream history condensor failed to produce a query."""

    code = "query_rewrite_failed"
    http_status = 502


class CalibrationError(AppError):
    """A present confidence-calibration artifact is unreadable or invalid."""

    code = "calibration_invalid"
    http_status = 500


def _error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message, "request_id": get_request_id()}}


async def app_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle :class:`AppError` subclasses with their code and status."""
    assert isinstance(exc, AppError)
    logger.warning("app_error", code=exc.code, path=request.url.path)
    headers: dict[str, str] | None = None
    if isinstance(exc, RateLimitExceededError):
        headers = {"Retry-After": str(exc.retry_after)}
    return JSONResponse(
        status_code=exc.http_status,
        content=_error_body(exc.code, exc.message),
        headers=headers,
    )


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle request validation failures as 422 with field details."""
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    message = "; ".join(
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in errors
    )
    logger.warning("validation_error", error_count=len(errors), path=request.url.path)
    return JSONResponse(status_code=422, content=_error_body("validation_error", message))


async def http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle framework HTTP exceptions (e.g. unknown routes) in the C10 schema."""
    assert isinstance(exc, HTTPException)
    code = "not_found" if exc.status_code == 404 else "http_error"
    message = str(exc.detail) if exc.detail else "Request failed"
    logger.warning("http_error", status=exc.status_code, path=request.url.path)
    return JSONResponse(status_code=exc.status_code, content=_error_body(code, message))


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log the stack trace and return a generic 500 without leaking details."""
    logger.exception("unhandled_exception", path=request.url.path)
    return JSONResponse(
        status_code=500, content=_error_body("internal_error", "Internal server error")
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all C10 exception handlers on the application."""
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
