"""Strict request/response schemas for durable Phase 7 evaluation runs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import RetrievalMode

EvaluationSplit = Literal["dev", "test"]
EvaluationStatus = Literal["queued", "running", "succeeded", "failed"]


class EvalRunCreate(BaseModel):
    """Request one run of the fixed, commit-pinned golden dataset."""

    model_config = ConfigDict(extra="forbid")

    repo_id: UUID
    split: EvaluationSplit = "dev"
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK


class EvalRunAccepted(BaseModel):
    """Stable response for a queued durable evaluation run."""

    run_id: UUID
    repo_id: UUID
    status: Literal["queued"] = "queued"


class EvalResultResponse(BaseModel):
    """One persisted per-question metric row and its ranked evidence."""

    question_id: str
    answerable: bool
    metrics: dict[str, Any]
    ranked_evidence: list[dict[str, Any]]
    created_at: datetime
    updated_at: datetime


class EvalRunResponse(BaseModel):
    """Durable run state, pinned dataset identity, progress, and optional results."""

    run_id: UUID
    repo_id: UUID
    status: EvaluationStatus
    dataset_name: str
    dataset_sha256: str | None
    config: dict[str, Any]
    progress_completed: int = Field(ge=0)
    progress_total: int = Field(ge=0)
    summary: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    updated_at: datetime
    results: list[EvalResultResponse] | None = None


class EvalRunListResponse(BaseModel):
    """Bounded newest-first evaluation history; individual question rows are not embedded."""

    runs: list[EvalRunResponse]
