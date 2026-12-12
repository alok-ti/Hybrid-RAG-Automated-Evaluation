"""Validated request and response models for repository/job management APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class IngestRequest(BaseModel):
    """Request to register a GitHub repository and enqueue its first index."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2048)
    force_full: bool = False

    @field_validator("url", mode="before")
    @classmethod
    def _strip_url(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class SyncRequest(BaseModel):
    """Optional synchronization override for a registered repository."""

    model_config = ConfigDict(extra="forbid")

    force_full: bool = False


class EnqueueResponse(BaseModel):
    """Stable response returned for an accepted ingestion job."""

    job_id: UUID
    repo_id: UUID
    status: Literal["queued"] = "queued"


class JobSummary(BaseModel):
    """Compact active/latest job information nested in repository responses."""

    job_id: UUID
    status: Literal["queued", "running", "succeeded", "failed"]
    stage: str | None
    progress_completed: int
    progress_total: int
    created_at: datetime
    updated_at: datetime


class JobResponse(JobSummary):
    """Full durable ingestion job status returned by the polling endpoint."""

    repo_id: UUID
    force_full: bool
    from_sha: str | None
    to_sha: str | None
    result: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None


class RepoResponse(BaseModel):
    """Registered repository metadata and its most recent ingestion state."""

    repo_id: UUID
    canonical_url: str
    owner: str
    name: str
    last_indexed_sha: str | None
    embed_model: str | None
    chunker_version: str | None
    created_at: datetime
    updated_at: datetime
    latest_job: JobSummary | None


class RepoListResponse(BaseModel):
    """Pageless repository listing response with deterministic ordering."""

    repos: list[RepoResponse]


class ContextLine(BaseModel):
    """One line of the source file at the indexed Git commit."""

    line_number: int
    text: str
    is_chunk_line: bool


class ChunkContextResponse(BaseModel):
    """Verified chunk range plus bounded source lines from its indexed commit."""

    repo_id: UUID
    chunk_id: UUID
    commit_sha: str
    path: str
    start_line: int
    end_line: int
    lines: list[ContextLine]


class FeedbackRequest(BaseModel):
    """Feedback submitted for a previously logged query stream."""

    model_config = ConfigDict(extra="forbid")

    query_id: UUID
    helpful: StrictBool
    comment: str | None = Field(default=None, max_length=2000)

    @field_validator("comment", mode="before")
    @classmethod
    def _strip_comment(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip()
            return normalized or None
        return value


class FeedbackResponse(BaseModel):
    """Confirmation that feedback was attached to a query record."""

    query_id: UUID
    accepted: Literal[True] = True
