#!/usr/bin/env python3
"""Render docs/eval-report.md using only a previously saved benchmark JSON report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPOSITORY_ROOT / "backend"))

from app.evaluation.ab_benchmark import (  # noqa: E402
    ABBenchmarkError,
    write_markdown_from_saved_json,
)


def main(argv: list[str] | None = None) -> int:
    """Reload the selected result file, validate provenance, and render Markdown."""
    parser = argparse.ArgumentParser(
        prog="scripts/render_eval_report.py",
        description=(
            "Render an evaluation table from stored evals/results JSON; " "never reruns retrieval."
        ),
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=_REPOSITORY_ROOT / "evals" / "results" / "phase3-ab.json",
        help="completed benchmark JSON report",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPOSITORY_ROOT / "docs" / "eval-report.md",
    )
    args = parser.parse_args(argv)
    try:
        markdown = write_markdown_from_saved_json(args.json, args.output)
    except (ABBenchmarkError, OSError, ValueError) as exc:
        sys.stderr.write(f"Evaluation report rendering failed: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
