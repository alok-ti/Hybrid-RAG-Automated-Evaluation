"""Phase 6 relational persistence for repositories, jobs, queries, and evals.

Revision ID: 0002_phase6_persistence
Revises: 0001_baseline
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_phase6_persistence"
down_revision: str | None = "0001_baseline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the Phase 6 persistence schema with reviewed checks and indexes."""
    op.create_table(
        "repos",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("canonical_url", sa.String(length=512), nullable=False),
        sa.Column("owner", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("last_indexed_sha", sa.String(length=64), nullable=True),
        sa.Column("embed_model", sa.String(length=255), nullable=True),
        sa.Column("chunker_version", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(last_indexed_sha IS NULL AND embed_model IS NULL AND chunker_version IS NULL) "
            "OR (last_indexed_sha IS NOT NULL AND embed_model IS NOT NULL "
            "AND chunker_version IS NOT NULL)",
            name="ck_repos_index_state_complete",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_repos"),
        sa.UniqueConstraint("canonical_url", name="uq_repos_canonical_url"),
    )
    op.create_index("ix_repos_owner_name", "repos", ["owner", "name"], unique=False)

    op.create_table(
        "ingestion_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("repo_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "status", sa.String(length=16), server_default=sa.text("'queued'"), nullable=False
        ),
        sa.Column("stage", sa.String(length=32), nullable=True),
        sa.Column("force_full", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("progress_completed", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("progress_total", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("from_sha", sa.String(length=64), nullable=True),
        sa.Column("to_sha", sa.String(length=64), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.String(length=255), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_ingestion_jobs_status",
        ),
        sa.CheckConstraint(
            "stage IS NULL OR stage IN "
            "('cloning', 'diffing', 'chunking', 'embedding', 'indexing', 'finalizing')",
            name="ck_ingestion_jobs_stage",
        ),
        sa.CheckConstraint(
            "progress_completed >= 0 AND progress_total >= 0",
            name="ck_ingestion_jobs_progress_nonnegative",
        ),
        sa.ForeignKeyConstraint(
            ["repo_id"], ["repos.id"], name="fk_ingestion_jobs_repo_id_repos", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_jobs"),
    )
    op.create_index(
        "ix_ingestion_jobs_repo_created", "ingestion_jobs", ["repo_id", "created_at"], unique=False
    )
    op.create_index(
        "ix_ingestion_jobs_repo_status", "ingestion_jobs", ["repo_id", "status"], unique=False
    )
    op.create_index(
        "uq_ingestion_jobs_repo_active",
        "ingestion_jobs",
        ["repo_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )

    op.create_table(
        "query_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("query_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("repo_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("query_text", sa.Text(), nullable=False),
        sa.Column("mode", sa.String(length=32), nullable=False),
        sa.Column("commit_sha", sa.String(length=64), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=True),
        sa.Column("emitted_characters", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("cache_hit", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("feedback_helpful", sa.Boolean(), nullable=True),
        sa.Column("feedback_comment", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "outcome IN ('completed', 'partial', 'refused')",
            name="ck_query_logs_outcome",
        ),
        sa.CheckConstraint(
            "mode IN ('dense', 'hybrid', 'hybrid_rerank')",
            name="ck_query_logs_mode",
        ),
        sa.CheckConstraint("emitted_characters >= 0", name="ck_query_logs_emitted_nonnegative"),
        sa.ForeignKeyConstraint(
            ["repo_id"], ["repos.id"], name="fk_query_logs_repo_id_repos", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_query_logs"),
        sa.UniqueConstraint("query_id", name="uq_query_logs_query_id"),
    )
    op.create_index("ix_query_logs_repo_created", "query_logs", ["repo_id", "created_at"])
    op.create_index("ix_query_logs_repo_outcome", "query_logs", ["repo_id", "outcome"])

    op.create_table(
        "eval_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("repo_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "status", sa.String(length=16), server_default=sa.text("'queued'"), nullable=False
        ),
        sa.Column("dataset_name", sa.String(length=255), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_eval_runs_status",
        ),
        sa.ForeignKeyConstraint(
            ["repo_id"], ["repos.id"], name="fk_eval_runs_repo_id_repos", ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name="pk_eval_runs"),
    )
    op.create_index("ix_eval_runs_repo_created", "eval_runs", ["repo_id", "created_at"])
    op.create_index("ix_eval_runs_repo_status", "eval_runs", ["repo_id", "status"])

    op.create_table(
        "eval_results",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("eval_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question_id", sa.String(length=255), nullable=False),
        sa.Column("answerable", sa.Boolean(), nullable=False),
        sa.Column("metrics", sa.JSON(), nullable=False),
        sa.Column("ranked_evidence", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["eval_run_id"],
            ["eval_runs.id"],
            name="fk_eval_results_eval_run_id_eval_runs",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_eval_results"),
        sa.UniqueConstraint("eval_run_id", "question_id", name="uq_eval_results_run_question"),
    )
    op.create_index("ix_eval_results_run", "eval_results", ["eval_run_id"], unique=False)


def downgrade() -> None:
    """Drop Phase 6 tables in foreign-key-safe order."""
    op.drop_index("ix_eval_results_run", table_name="eval_results")
    op.drop_table("eval_results")
    op.drop_index("ix_eval_runs_repo_status", table_name="eval_runs")
    op.drop_index("ix_eval_runs_repo_created", table_name="eval_runs")
    op.drop_table("eval_runs")
    op.drop_index("ix_query_logs_repo_outcome", table_name="query_logs")
    op.drop_index("ix_query_logs_repo_created", table_name="query_logs")
    op.drop_table("query_logs")
    op.drop_index("uq_ingestion_jobs_repo_active", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_repo_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_repo_created", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
    op.drop_index("ix_repos_owner_name", table_name="repos")
    op.drop_table("repos")
