#!/usr/bin/env python3
"""Calibrate confidence thresholds from a saved dev/test retrieval A/B report."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from dotenv import dotenv_values

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPOSITORY_ROOT / "backend"))

from app.core.errors import CalibrationError  # noqa: E402
from app.evaluation.benchmark import git_revision  # noqa: E402
from app.evaluation.calibration import (  # noqa: E402
    calibrate_report,
    parse_benchmark_json,
    sha256_file,
)
from app.evaluation.dataset import load_golden_dataset  # noqa: E402

_DEFAULT_BENCHMARK = _REPOSITORY_ROOT / "evals" / "results" / "phase3-ab.json"
_DEFAULT_DATASET = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
_DEFAULT_OUTPUT = _REPOSITORY_ROOT / "evals" / "calibration.json"


def _bounded_float(value: str) -> float:
    """Parse a finite refusal cap in the inclusive range zero to one."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("false-refusal cap must be numeric") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("false-refusal cap must be between zero and one")
    return parsed


def _default_false_refusal_cap() -> float:
    """Resolve the calibration cap from the process environment, then repository .env."""
    raw_cap = os.environ.get("GUARDRAIL_FALSE_REFUSAL_CAP")
    if raw_cap is None:
        raw_cap = dotenv_values(_REPOSITORY_ROOT / ".env").get("GUARDRAIL_FALSE_REFUSAL_CAP")
    if raw_cap is None:
        raw_cap = "0.05"
    try:
        return _bounded_float(raw_cap)
    except argparse.ArgumentTypeError as exc:
        raise RuntimeError("GUARDRAIL_FALSE_REFUSAL_CAP is invalid") from exc


def _build_parser() -> argparse.ArgumentParser:
    """Create the artifact-only calibration command without live service access."""
    default_cap = _default_false_refusal_cap()
    parser = argparse.ArgumentParser(
        prog="scripts/calibrate_threshold.py",
        description=(
            "Select per-mode thresholds from dev scores only; compute held-out "
            "test decisions after the thresholds are fixed."
        ),
    )
    parser.add_argument("--benchmark", type=Path, default=_DEFAULT_BENCHMARK)
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument("--repo-root", type=Path, default=_REPOSITORY_ROOT)
    parser.add_argument("--false-refusal-cap", type=_bounded_float, default=default_cap)
    return parser


def _write_json_atomically(path: Path, payload: dict[str, object]) -> None:
    """Durably replace the output artifact without leaving a partial JSON file."""
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as output:
            temporary_path = Path(output.name)
            json.dump(
                payload,
                output,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (OSError, TypeError, ValueError) as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise CalibrationError("calibration output could not be written") from exc


def main(argv: Sequence[str] | None = None) -> int:
    """Load artifacts, calibrate from dev, score test separately, and write JSON."""
    args = _build_parser().parse_args(argv)
    try:
        if args.output.resolve() in {args.benchmark.resolve(), args.dataset.resolve()}:
            raise CalibrationError("output path must not overwrite the input dataset or benchmark")
        benchmark_bytes = args.benchmark.read_bytes()
        benchmark = parse_benchmark_json(benchmark_bytes)
        dataset, dataset_sha256 = load_golden_dataset(args.dataset)
        git_commit = git_revision(args.repo_root)
        report = calibrate_report(
            benchmark,
            dataset,
            false_refusal_cap=args.false_refusal_cap,
            dataset_sha256=dataset_sha256,
            benchmark_sha256=sha256_file(benchmark_bytes),
            git_commit=git_commit,
            calibrated_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        _write_json_atomically(args.output, report)
    except (OSError, CalibrationError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"Calibration failed: {type(exc).__name__}: {exc}\n")
        return 1

    modes = report["modes"]
    test_results = report["test_evaluation"]
    assert isinstance(modes, dict) and isinstance(test_results, dict)
    summary = {
        mode: {
            "threshold": values["threshold"],
            "dev_f1": values["dev"]["f1"],
            "dev_false_refusal_rate": values["dev"]["false_refusal_rate"],
            "test_f1": test_results[mode]["metrics"]["f1"],
            "test_false_refusal_rate": test_results[mode]["metrics"]["false_refusal_rate"],
        }
        for mode, values in modes.items()
        if isinstance(values, dict)
    }
    sys.stdout.write(
        json.dumps(
            {
                "output": str(args.output),
                "calibration_split": "dev",
                "test_evaluation": summary,
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
