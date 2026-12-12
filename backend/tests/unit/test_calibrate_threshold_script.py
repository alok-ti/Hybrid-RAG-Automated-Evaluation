"""CLI configuration tests for the artifact-only calibration runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT_PATH = _REPOSITORY_ROOT / "scripts" / "calibrate_threshold.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location("calibrate_threshold_script", _SCRIPT_PATH)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
calibration_script: Any = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(calibration_script)


def test_calibration_cap_reads_repository_env_then_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GUARDRAIL_FALSE_REFUSAL_CAP", raising=False)
    monkeypatch.setattr(
        calibration_script,
        "dotenv_values",
        lambda _path: {"GUARDRAIL_FALSE_REFUSAL_CAP": "0.2"},
    )

    env_cap = calibration_script._build_parser().parse_args([]).false_refusal_cap
    monkeypatch.setenv("GUARDRAIL_FALSE_REFUSAL_CAP", "0.35")
    process_cap = calibration_script._build_parser().parse_args([]).false_refusal_cap

    assert env_cap == 0.2
    assert process_cap == 0.35
