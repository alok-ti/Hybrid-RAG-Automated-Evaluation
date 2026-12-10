"""Baseline revision with no application tables.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-10
"""

from collections.abc import Sequence

revision: str = "0001_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """No application tables exist in Phase 0."""
    return None


def downgrade() -> None:
    """The empty baseline has no schema changes to reverse."""
    return None
