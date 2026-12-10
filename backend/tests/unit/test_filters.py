"""Unit tests for mandatory repository-scoped Qdrant filters."""

from dataclasses import dataclass
from typing import Any

import pytest

from app.retrieval import filters


@dataclass(frozen=True)
class FakeMatchValue:
    value: object


@dataclass(frozen=True)
class FakeFieldCondition:
    key: str
    match: FakeMatchValue


@dataclass(frozen=True)
class FakeHasIdCondition:
    has_id: list[str]


@dataclass(frozen=True)
class FakeFilter:
    must: list[Any]
    must_not: list[Any] | None


class FakeModels:
    MatchValue = FakeMatchValue
    FieldCondition = FakeFieldCondition
    HasIdCondition = FakeHasIdCondition
    Filter = FakeFilter


def test_build_filter_always_includes_repo_and_requested_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(filters, "import_module", lambda name: FakeModels)

    qdrant_filter = filters.build_filter(
        "repo-a",
        path="src/a.py",
        language="python",
        symbol_kind="function",
        is_test=False,
        point_ids=["point-1"],
        exclude_point_ids=["point-2"],
    )

    assert qdrant_filter.must[0] == FakeFieldCondition("repo_id", FakeMatchValue("repo-a"))
    fields = {
        condition.key: condition.match.value
        for condition in qdrant_filter.must
        if isinstance(condition, FakeFieldCondition)
    }
    assert fields == {
        "repo_id": "repo-a",
        "path": "src/a.py",
        "language": "python",
        "symbol_kind": "function",
        "is_test": False,
    }
    assert qdrant_filter.must[-1] == FakeHasIdCondition(["point-1"])
    assert qdrant_filter.must_not == [FakeHasIdCondition(["point-2"])]


def test_repo_id_is_required_and_nonempty() -> None:
    with pytest.raises(ValueError, match="repo_id is required"):
        filters.build_filter("")
