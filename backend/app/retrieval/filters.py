"""Repository-scoped Qdrant filter construction (shared contract C7)."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Any


def build_filter(
    repo_id: str,
    *,
    path: str | None = None,
    language: str | None = None,
    symbol_kind: str | None = None,
    is_test: bool | None = None,
    point_ids: Sequence[str] | None = None,
    exclude_point_ids: Sequence[str] | None = None,
) -> Any:
    """Build a Qdrant filter that always scopes results to exactly one repo."""
    if not repo_id:
        raise ValueError("repo_id is required for every repository-scoped filter")
    models = import_module("qdrant_client.models")
    must = [
        models.FieldCondition(
            key="repo_id",
            match=models.MatchValue(value=repo_id),
        )
    ]
    for field_name, value in (
        ("path", path),
        ("language", language),
        ("symbol_kind", symbol_kind),
        ("is_test", is_test),
    ):
        if value is not None:
            must.append(
                models.FieldCondition(
                    key=field_name,
                    match=models.MatchValue(value=value),
                )
            )
    if point_ids:
        must.append(models.HasIdCondition(has_id=list(point_ids)))
    must_not = (
        [models.HasIdCondition(has_id=list(exclude_point_ids))] if exclude_point_ids else None
    )
    return models.Filter(must=must, must_not=must_not)
