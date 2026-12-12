"""Tests for the JSON ingestion CLI; model and Qdrant are never contacted."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pytest

from app.core.config import Settings
from app.ingestion import cli
from app.ingestion.pipeline import IndexResult

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}
REPO_URL = "https://github.com/example/cli-fixture"
REPO_ID = str(uuid5(NAMESPACE_URL, REPO_URL))
SHA = "a" * 40


def make_settings(tmp_path: Path, *, allow_local: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        **BASE_SETTINGS,
        DATA_DIR=tmp_path / "data",
        ALLOW_LOCAL=allow_local,
    )


def make_result() -> IndexResult:
    return IndexResult(
        repo_id=REPO_ID,
        from_sha=None,
        to_sha=SHA,
        mode="full",
        files_seen=1,
        files_indexed=1,
        files_skipped_by_reason={},
        chunks_upserted=1,
        chunks_deleted=0,
        chunks_unchanged=0,
        timings_ms={"total_ms": 12.5},
    )


def test_cli_emits_exactly_one_json_result_and_passes_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(tmp_path, allow_local=True)
    local_path = tmp_path / "fixture-repo"
    calls: list[tuple[Settings, str, bool, Path | None]] = []

    async def fake_run_index(
        selected_settings: Settings,
        url: str,
        force_full: bool,
        selected_local_path: Path | None,
    ) -> IndexResult:
        print("model progress")
        calls.append((selected_settings, url, force_full, selected_local_path))
        return make_result()

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda level, *, stream: None)
    monkeypatch.setattr(cli, "_run_index", fake_run_index)

    exit_code = cli.main(["index", REPO_URL, "--force-full", "--local-path", str(local_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    expected_json = json.loads(json.dumps(make_result().to_dict()))
    assert json.loads(captured.out) == expected_json
    assert captured.out.count("\n") == 1
    assert captured.err == "model progress\n"
    assert calls == [(settings, REPO_URL, True, local_path)]


def test_invalid_url_returns_json_without_loading_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(tmp_path)
    invoked = False

    async def unexpected_run_index(*args: object, **kwargs: object) -> IndexResult:
        nonlocal invoked
        invoked = True
        raise AssertionError("invalid URLs must be rejected before model loading")

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda level, *, stream: None)
    monkeypatch.setattr(cli, "_run_index", unexpected_run_index)

    exit_code = cli.main(["index", "http://github.com/example/private"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert not invoked
    assert json.loads(captured.out) == {
        "error": {
            "code": "invalid_repository_url",
            "message": "Only https://github.com/{owner}/{repo}[.git][/] is accepted",
        }
    }
    assert captured.out.count("\n") == 1


def test_local_source_is_blocked_without_allow_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    settings = make_settings(tmp_path, allow_local=False)
    local_path = tmp_path / "fixture-repo"
    invoked = False

    async def unexpected_run_index(*args: object, **kwargs: object) -> IndexResult:
        nonlocal invoked
        invoked = True
        raise AssertionError("local source must be rejected before model loading")

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "configure_logging", lambda level, *, stream: None)
    monkeypatch.setattr(cli, "_run_index", unexpected_run_index)

    exit_code = cli.main(["index", REPO_URL, "--local-path", str(local_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert not invoked
    assert json.loads(captured.out) == {
        "error": {"code": "local_repository_disabled", "message": "Local Git sources are disabled"}
    }
