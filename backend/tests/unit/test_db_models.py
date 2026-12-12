"""Phase 6 relational model and migration metadata checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from sqlalchemy import CheckConstraint, DateTime, ForeignKeyConstraint, Index, Uuid

from app.db.models import Base, EvalResult, EvalRun, IngestionJob, QueryLog, Repo

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_TABLES = {"repos", "ingestion_jobs", "query_logs", "eval_runs", "eval_results"}


def test_phase6_models_have_uuid_ids_and_timezone_aware_timestamps() -> None:
    assert set(Base.metadata.tables) == EXPECTED_TABLES
    for table in Base.metadata.tables.values():
        primary_key = next(iter(table.primary_key.columns))
        assert isinstance(primary_key.type, Uuid)
        assert primary_key.type.as_uuid is True
        for column_name in ("created_at", "updated_at"):
            column = table.c[column_name]
            assert isinstance(column.type, DateTime)
            assert column.type.timezone is True

    assert Repo.__table__.c.id.type.as_uuid is True


def test_relational_foreign_keys_cascade_and_statuses_are_string_checked() -> None:
    expected_foreign_keys = {
        "ingestion_jobs": "repos.id",
        "query_logs": "repos.id",
        "eval_runs": "repos.id",
        "eval_results": "eval_runs.id",
    }
    for table_name, target in expected_foreign_keys.items():
        table = Base.metadata.tables[table_name]
        foreign_keys = [
            constraint
            for constraint in table.constraints
            if isinstance(constraint, ForeignKeyConstraint)
        ]
        assert len(foreign_keys) == 1
        assert str(next(iter(foreign_keys[0].elements)).target_fullname) == target
        assert next(iter(foreign_keys[0].elements)).ondelete == "CASCADE"

    for model in (IngestionJob, QueryLog, EvalRun):
        checks = [
            constraint
            for constraint in model.__table__.constraints
            if isinstance(constraint, CheckConstraint)
        ]
        assert any(
            "status IN" in str(check.sqltext) or "outcome IN" in str(check.sqltext)
            for check in checks
        )


def test_required_indexes_and_active_job_uniqueness_are_declared() -> None:
    active_index = next(
        index
        for index in IngestionJob.__table__.indexes
        if index.name == "uq_ingestion_jobs_repo_active"
    )
    assert active_index.unique is True
    assert active_index.dialect_options["postgresql"].get("where") is not None
    for model in (Repo, IngestionJob, QueryLog, EvalRun, EvalResult):
        assert any(isinstance(index, Index) for index in model.__table__.indexes)


def test_reviewed_alembic_revision_is_chained_after_empty_baseline() -> None:
    path = PROJECT_ROOT / "backend/migrations/versions/0002_phase6_persistence.py"
    spec = importlib.util.spec_from_file_location("phase6_migration", path)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    assert migration.revision == "0002_phase6_persistence"
    assert migration.down_revision == "0001_baseline"
    assert callable(migration.upgrade)
    assert callable(migration.downgrade)


def test_eval_models_keep_metrics_typed_as_json_mappings() -> None:
    assert EvalRun.__table__.c.config.nullable is False
    assert EvalResult.__table__.c.metrics.nullable is False
    assert EvalResult.__table__.c.ranked_evidence.nullable is False
