"""Add durable evaluation-run progress, dataset identity, and summaries.

Revision ID: 0003_phase7_evaluation_runs
Revises: 0002_phase6_persistence
Create Date: 2026-12-10
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_phase7_evaluation_runs"
down_revision: str | None = "0002_phase6_persistence"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Persist evaluation identity, bounded progress, summaries, and failure codes."""
    op.add_column("eval_runs", sa.Column("dataset_sha256", sa.String(length=64), nullable=True))
    op.add_column(
        "eval_runs",
        sa.Column("progress_completed", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column(
        "eval_runs",
        sa.Column("progress_total", sa.Integer(), server_default=sa.text("0"), nullable=False),
    )
    op.add_column("eval_runs", sa.Column("summary", sa.JSON(), nullable=True))
    op.add_column("eval_runs", sa.Column("error_code", sa.String(length=64), nullable=True))
    op.create_check_constraint(
        "ck_eval_runs_progress_nonnegative",
        "eval_runs",
        "progress_completed >= 0 AND progress_total >= 0 "
        "AND progress_completed <= progress_total",
    )
    op.create_index("ix_eval_runs_status_updated", "eval_runs", ["status", "updated_at"])


def downgrade() -> None:
    """Remove Phase 7 run metadata without altering existing evaluation records."""
    op.drop_index("ix_eval_runs_status_updated", table_name="eval_runs")
    op.drop_constraint("ck_eval_runs_progress_nonnegative", "eval_runs", type_="check")
    op.drop_column("eval_runs", "error_code")
    op.drop_column("eval_runs", "summary")
    op.drop_column("eval_runs", "progress_total")
    op.drop_column("eval_runs", "progress_completed")
    op.drop_column("eval_runs", "dataset_sha256")
