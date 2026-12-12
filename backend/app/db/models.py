"""Typed SQLAlchemy models for Phase 6 relational persistence."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base used by application models and Alembic autogeneration."""


class TimestampMixin:
    """Timezone-aware creation and update timestamps shared by persisted rows."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class Repo(TimestampMixin, Base):
    """A registered GitHub repository and its last fully indexed revision."""

    __tablename__ = "repos"
    __table_args__ = (
        CheckConstraint(
            "(last_indexed_sha IS NULL AND embed_model IS NULL AND chunker_version IS NULL) "
            "OR (last_indexed_sha IS NOT NULL AND embed_model IS NOT NULL "
            "AND chunker_version IS NOT NULL)",
            name="ck_repos_index_state_complete",
        ),
        Index("ix_repos_owner_name", "owner", "name"),
        UniqueConstraint("canonical_url", name="uq_repos_canonical_url"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    canonical_url: Mapped[str] = mapped_column(String(512), nullable=False)
    owner: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    last_indexed_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embed_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    chunker_version: Mapped[str | None] = mapped_column(String(64), nullable=True)


class IngestionJob(TimestampMixin, Base):
    """Durable state and rate-limited progress for one ARQ ingestion task."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_ingestion_jobs_status",
        ),
        CheckConstraint(
            "stage IS NULL OR stage IN "
            "('cloning', 'diffing', 'chunking', 'embedding', 'indexing', 'finalizing')",
            name="ck_ingestion_jobs_stage",
        ),
        CheckConstraint(
            "progress_completed >= 0 AND progress_total >= 0",
            name="ck_ingestion_jobs_progress_nonnegative",
        ),
        Index("ix_ingestion_jobs_repo_created", "repo_id", "created_at"),
        Index("ix_ingestion_jobs_repo_status", "repo_id", "status"),
        Index(
            "uq_ingestion_jobs_repo_active",
            "repo_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    repo_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("repos.id", ondelete="CASCADE", name="fk_ingestion_jobs_repo_id_repos"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    force_full: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    progress_completed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    progress_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    from_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    to_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class QueryLog(TimestampMixin, Base):
    """Completed, refused, or client-interrupted query audit record."""

    __tablename__ = "query_logs"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ('completed', 'partial', 'refused')",
            name="ck_query_logs_outcome",
        ),
        CheckConstraint(
            "mode IN ('dense', 'hybrid', 'hybrid_rerank')",
            name="ck_query_logs_mode",
        ),
        CheckConstraint("emitted_characters >= 0", name="ck_query_logs_emitted_nonnegative"),
        Index("ix_query_logs_repo_created", "repo_id", "created_at"),
        Index("ix_query_logs_repo_outcome", "repo_id", "outcome"),
        UniqueConstraint("query_id", name="uq_query_logs_query_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    query_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    repo_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("repos.id", ondelete="CASCADE", name="fk_query_logs_repo_id_repos"),
        nullable=False,
    )
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    emitted_characters: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    feedback_helpful: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    feedback_comment: Mapped[str | None] = mapped_column(Text, nullable=True)


class EvalRun(TimestampMixin, Base):
    """A persisted evaluation execution, fixed config, progress, and terminal summary."""

    __tablename__ = "eval_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_eval_runs_status",
        ),
        CheckConstraint(
            "progress_completed >= 0 AND progress_total >= 0 "
            "AND progress_completed <= progress_total",
            name="ck_eval_runs_progress_nonnegative",
        ),
        Index("ix_eval_runs_repo_created", "repo_id", "created_at"),
        Index("ix_eval_runs_repo_status", "repo_id", "status"),
        Index("ix_eval_runs_status_updated", "status", "updated_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    repo_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("repos.id", ondelete="CASCADE", name="fk_eval_runs_repo_id_repos"),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    dataset_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    progress_completed: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    progress_total: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(255), nullable=True)


class EvalResult(TimestampMixin, Base):
    """Per-question metrics and ranked evidence for one evaluation run."""

    __tablename__ = "eval_results"
    __table_args__ = (
        UniqueConstraint("eval_run_id", "question_id", name="uq_eval_results_run_question"),
        Index("ix_eval_results_run", "eval_run_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    eval_run_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "eval_runs.id", ondelete="CASCADE", name="fk_eval_results_eval_run_id_eval_runs"
        ),
        nullable=False,
    )
    question_id: Mapped[str] = mapped_column(String(255), nullable=False)
    answerable: Mapped[bool] = mapped_column(Boolean, nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    ranked_evidence: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
