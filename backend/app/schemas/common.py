"""Common API schemas (contract C10)."""

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Machine-readable error details."""

    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """The single error body returned by every API error."""

    error: ErrorDetail
