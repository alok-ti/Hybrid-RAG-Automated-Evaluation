"""Command-line validation and execution for retrieval benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from app.clients.qdrant import create_qdrant_client
from app.core.config import Settings, get_settings
from app.evaluation.benchmark import (
    BenchmarkConfig,
    BenchmarkError,
    evaluation_code_sha256,
    git_revision,
    reports_are_reproducible,
    run_benchmark,
)
from app.evaluation.dataset import (
    DatasetValidationError,
    GoldenDataset,
    demonstrate_broken_span_validation,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.ingestion.embedder import Embedder
from app.ingestion.indexer import collection_name_for_model
from app.retrieval.dense_search import DenseSearcher, DenseSearchError

LOGGER = logging.getLogger(__name__)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATASET = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"


def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    """Add dataset and Git-root arguments shared by non-network commands."""
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_DEFAULT_DATASET,
        help="strict golden dataset JSON (default: evals/golden_dataset.json)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPOSITORY_ROOT,
        help="Git work tree used to resolve the pinned fixture commit",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the validate, broken-validation-demo, and benchmark commands."""
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.cli",
        description="Validate a golden dataset or measure dense retrieval once at a fixed config.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate", help="validate dataset schema and Git spans"
    )
    _add_dataset_arguments(validate_parser)

    demo_parser = subparsers.add_parser(
        "demo-broken-validation",
        help="prove that a missing Git path and an out-of-range span are rejected",
    )
    _add_dataset_arguments(demo_parser)

    run_parser = subparsers.add_parser("run", help="run one fixed-config dense retrieval benchmark")
    _add_dataset_arguments(run_parser)
    run_parser.add_argument(
        "--output",
        type=Path,
        default=_REPOSITORY_ROOT / "evals" / "results" / "baseline.json",
        help="atomic JSON report output path",
    )
    run_parser.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="dev",
        help="default is dev; do not tune on test",
    )
    run_parser.add_argument("--k", type=int, default=5, help="metric cutoff (default: 5)")
    run_parser.add_argument(
        "--limit", type=int, default=10, help="Qdrant result limit (default: 10)"
    )
    run_parser.add_argument(
        "--exact-search",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use Qdrant exact search (default); --no-exact-search enables approximate search",
    )
    run_parser.add_argument(
        "--vector-name", default="dense", help="named dense Qdrant vector (default: dense)"
    )
    run_parser.add_argument("--collection", help="override the model-and-dimension collection name")
    run_parser.add_argument(
        "--score-threshold",
        type=float,
        help="optional cosine score threshold between -1 and 1",
    )
    run_parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="run the same fixed config twice and compare rankings/metrics, excluding latency",
    )
    return parser


def _write_stdout(payload: dict[str, object]) -> None:
    """Write one canonical JSON object to stdout."""
    sys.stdout.write(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    )
    sys.stdout.flush()


def _load_and_validate(dataset_path: Path, repository_root: Path) -> tuple[GoldenDataset, str]:
    """Load schema-checked data and validate all paths/ranges at the pinned commit."""
    dataset, dataset_sha256 = load_golden_dataset(dataset_path)
    validate_fixture_spans(dataset, repository_root)
    return dataset, dataset_sha256


def _run_validation(dataset_path: Path, repository_root: Path) -> dict[str, object]:
    """Return a small success summary after schema and commit-pinned checks."""
    dataset, dataset_sha256 = _load_and_validate(dataset_path, repository_root)
    split_counts = Counter(question.split for question in dataset.questions)
    return {
        "status": "valid",
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": dataset_sha256,
        "fixture_commit": dataset.fixture_commit,
        "fixture_repo_id": dataset.fixture_repo_id,
        "question_count": len(dataset.questions),
        "split_counts": dict(sorted(split_counts.items())),
    }


def _run_broken_validation_demo(dataset_path: Path, repository_root: Path) -> dict[str, object]:
    """Report expected rejections for one missing path and one invalid line range."""
    dataset, dataset_sha256 = _load_and_validate(dataset_path, repository_root)
    demonstrations = demonstrate_broken_span_validation(dataset, repository_root)
    return {
        "status": "demonstrated",
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": dataset_sha256,
        "demonstrations": demonstrations,
    }


def _write_report_atomically(output_path: Path, report: dict[str, object]) -> None:
    """Write JSON to a same-directory temporary file then atomically replace output."""
    parent = output_path.parent
    temporary_path: Path | None = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                report,
                temporary_file,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, output_path)
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (OSError, TypeError, ValueError) as exc:
        LOGGER.exception("Could not atomically write benchmark report %s", output_path)
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise BenchmarkError(f"cannot write benchmark report to {str(output_path)!r}") from exc


def _settings_endpoint(settings: Settings) -> str:
    """Read the configured Qdrant URL without exposing it in report output."""
    return settings.QDRANT_URL.get_secret_value()


async def _run_live_benchmark(args: argparse.Namespace) -> tuple[dict[str, object], bool | None]:
    """Create model/client dependencies, run once or twice, and close the client."""
    dataset, dataset_sha256 = _load_and_validate(args.dataset, args.repo_root)
    settings = get_settings()
    collection_name = args.collection or collection_name_for_model(
        settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM
    )
    config = BenchmarkConfig(
        split=args.split,
        k=args.k,
        limit=args.limit,
        exact_search=args.exact_search,
        collection_name=collection_name,
        vector_name=args.vector_name,
        embedding_model=settings.EMBEDDING_MODEL,
        embedding_dimension=settings.EMBEDDING_DIM,
        embedding_batch_size=settings.EMBEDDING_BATCH_SIZE,
        embedding_device=settings.EMBEDDING_DEVICE,
        query_prefix=settings.EMBEDDING_QUERY_PREFIX,
        qdrant_endpoint=_settings_endpoint(settings),
        score_threshold=args.score_threshold,
    )
    embedder = await Embedder.from_settings(settings)
    qdrant_client = create_qdrant_client(settings)
    try:
        try:
            collection_exists = await qdrant_client.collection_exists(collection_name)
        except Exception as exc:
            LOGGER.error(
                "Qdrant collection availability check failed (error_type=%s)",
                type(exc).__name__,
            )
            raise BenchmarkError("Qdrant collection availability check failed") from exc
        if not collection_exists:
            raise BenchmarkError(f"Qdrant collection {collection_name!r} does not exist")
        searcher = DenseSearcher(
            qdrant_client,
            collection_name=collection_name,
            vector_name=args.vector_name,
            default_limit=args.limit,
            exact_search=args.exact_search,
            score_threshold=args.score_threshold,
        )
        code_sha256 = evaluation_code_sha256(args.repo_root)
        source_commit = git_revision(args.repo_root)
        report = await run_benchmark(
            dataset,
            dataset_sha256,
            embedder,
            searcher,
            config=config,
            code_sha256=code_sha256,
            git_commit=source_commit,
        )
        reproducible: bool | None = None
        if args.verify_reproducibility:
            verification_report = await run_benchmark(
                dataset,
                dataset_sha256,
                embedder,
                searcher,
                config=config,
                code_sha256=code_sha256,
                git_commit=source_commit,
            )
            reproducible = reports_are_reproducible(report, verification_report)
        report["reproducibility_check"] = {
            "performed": args.verify_reproducibility,
            "deterministic_results_match": reproducible,
            "compared": ["dataset", "code", "config", "rankings", "metrics"],
            "ignored": ["per-question latency", "p50/p95 latency"],
        }
        return report, reproducible
    finally:
        try:
            await qdrant_client.close()
        except Exception as exc:
            LOGGER.error("Qdrant client close failed (error_type=%s)", type(exc).__name__)


def main(argv: Sequence[str] | None = None) -> int:
    """Validate a dataset, demonstrate rejection, or run the configured benchmark."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        if args.command == "validate":
            _write_stdout(_run_validation(args.dataset, args.repo_root))
            return 0
        if args.command == "demo-broken-validation":
            _write_stdout(_run_broken_validation_demo(args.dataset, args.repo_root))
            return 0
        if args.command == "run":
            report, reproducible = asyncio.run(_run_live_benchmark(args))
            _write_report_atomically(args.output, report)
            _write_stdout(
                {
                    "status": "complete" if reproducible is not False else "non_reproducible",
                    "output": str(args.output),
                    "dataset_sha256": cast(dict[str, str], report["dataset"])["sha256"],
                    "code_sha256": cast(dict[str, str], report["code"])["sha256"],
                    "question_count": len(cast(list[object], report["results"])),
                    "reproducibility_check": reproducible,
                }
            )
            return 0 if reproducible is not False else 3
    except (DatasetValidationError, DenseSearchError, BenchmarkError, OSError, ValueError) as exc:
        LOGGER.error("evaluation command failed: %s (%s)", exc, type(exc).__name__)
        _write_stdout(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )
        return 1
    except Exception as exc:
        LOGGER.error("Unexpected evaluation command failure (error_type=%s)", type(exc).__name__)
        _write_stdout(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": "evaluation failed unexpectedly; see stderr logs",
            }
        )
        return 1
    parser.error("unknown evaluation command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
