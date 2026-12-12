#!/usr/bin/env python3
"""Validate the Phase 7 Flask dataset and loudly enumerate unreviewed items."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPOSITORY_ROOT / "backend"))

from app.evaluation.dataset import (  # noqa: E402
    DatasetValidationError,
    canonical_dataset_sha256,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.ingestion.url_validator import parse_github_url  # noqa: E402

PINNED_FLASK_URL = "https://github.com/pallets/flask"
PINNED_FLASK_COMMIT = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"
PINNED_FLASK_REPO_ID = "624472f2-43b0-50ba-9afc-4ca2e5fbbff6"
_DEFAULT_DATASET = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
_DEFAULT_REPOSITORY = _REPOSITORY_ROOT / "data" / "repos" / PINNED_FLASK_REPO_ID


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/validate_dataset.py",
        description="Strictly validate the pinned Flask v1 dataset and all inclusive Git spans.",
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument(
        "--repository",
        type=Path,
        default=_DEFAULT_REPOSITORY,
        help="local Flask Git checkout containing the pinned commit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        dataset, dataset_sha256 = load_golden_dataset(args.dataset)
        identity = parse_github_url(PINNED_FLASK_URL)
        if (
            dataset.repo.url != PINNED_FLASK_URL
            or dataset.repo.repo_id != PINNED_FLASK_REPO_ID
            or identity.repo_id != PINNED_FLASK_REPO_ID
        ):
            raise DatasetValidationError("dataset repository identity is not the pinned Flask URL")
        if dataset.repo.commit_sha != PINNED_FLASK_COMMIT:
            raise DatasetValidationError(
                "dataset repo.commit_sha does not equal the required Flask commit"
            )
        validate_fixture_spans(dataset, args.repository)
    except (DatasetValidationError, OSError, ValueError) as exc:
        sys.stderr.write(f"Dataset validation failed: {type(exc).__name__}: {exc}\n")
        return 1

    category_counts = Counter(question.category for question in dataset.questions)
    split_counts = Counter(question.split for question in dataset.questions)
    unreviewed = [question for question in dataset.questions if not question.reviewed]
    if unreviewed:
        sys.stderr.write(
            f"\n!!! MANUAL REVIEW REQUIRED: {len(unreviewed)}/{len(dataset.questions)} "
            "dataset items are still reviewed=false. "
            "Do not treat the gold labels as human-verified. !!!\n"
        )
        for question in unreviewed:
            sys.stderr.write(
                f"- {question.question_id} [{question.category}/{question.split}] "
                f"{question.question}\n"
            )
        sys.stderr.write("\n")

    payload = {
        "status": "valid",
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": canonical_dataset_sha256(dataset),
        "repo": {
            "url": dataset.repo.url,
            "repo_id": dataset.repo.repo_id,
            "release_tag": dataset.repo.release_tag,
            "commit_sha": dataset.repo.commit_sha,
        },
        "question_count": len(dataset.questions),
        "category_counts": dict(sorted(category_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "prompt_injection_probe_ids": sorted(
            question.question_id
            for question in dataset.questions
            if "prompt_injection_probe" in question.tags
        ),
        "reviewed_count": len(dataset.questions) - len(unreviewed),
        "unreviewed_count": len(unreviewed),
        "manual_review_ids": [question.question_id for question in unreviewed],
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
