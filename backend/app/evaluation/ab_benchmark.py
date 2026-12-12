"""Exact-mode dense/hybrid/reranked A/B retrieval benchmark and report rendering."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import platform
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, cast

from app.clients.qdrant import create_qdrant_client
from app.core.config import Settings, get_settings
from app.core.enums import RetrievalMode
from app.core.errors import RerankerDisabledError
from app.evaluation.benchmark import evaluation_code_sha256, git_revision
from app.evaluation.dataset import (
    DatasetValidationError,
    GoldenDataset,
    canonical_dataset_sha256,
    load_golden_dataset,
    validate_fixture_spans,
)
from app.evaluation.metrics import (
    SourceSpan,
    binary_ndcg_at_k,
    mean_reciprocal_rank,
    span_recall_at_k,
)
from app.ingestion.embedder import Embedder
from app.ingestion.indexer import collection_name_for_model
from app.retrieval.dense_search import DenseSearcher
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.pipeline import RetrievalPipeline, RetrievalResult
from app.retrieval.reranker import Reranker

LOGGER = logging.getLogger(__name__)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_DATASET = _REPOSITORY_ROOT / "evals" / "golden_dataset.json"
_DEFAULT_JSON = _REPOSITORY_ROOT / "evals" / "results" / "phase3-ab.json"
_DEFAULT_MARKDOWN = _REPOSITORY_ROOT / "docs" / "eval-report.md"
_METRIC_CUTOFFS = (1, 3, 5, 10)
_STAGE_NAMES = ("analysis", "rewrite", "query_embedding", "retrieval", "rerank", "total")
_ALLOWED_MODES = tuple(mode.value for mode in RetrievalMode)


class ABBenchmarkError(RuntimeError):
    """Raised when the fixed-config comparison cannot produce a complete report."""


class ABPipeline(Protocol):
    """The query-level pipeline contract consumed by A/B evaluation."""

    async def retrieve(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> RetrievalResult:
        """Run one retrieval mode and return ranked chunks with stage timing."""


async def run_ab_benchmark(
    dataset: GoldenDataset,
    dataset_sha256: str,
    pipeline: ABPipeline,
    *,
    modes: Sequence[RetrievalMode],
    splits: Sequence[Literal["dev", "test"]],
    code_sha256: str,
    git_commit: str,
    retrieve_k: int,
    final_k: int,
    collection_name: str,
    embedding_model: str,
    embedding_dimension: int,
) -> dict[str, object]:
    """Evaluate the exact same pinned questions in every requested mode and split."""
    _validate_digest(dataset_sha256, 64, "dataset_sha256")
    _validate_digest(code_sha256, 64, "code_sha256")
    _validate_digest(git_commit, 40, "git_commit")
    if dataset_sha256 != canonical_dataset_sha256(dataset):
        raise ValueError("dataset_sha256 does not match canonical dataset JSON")
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("modes must be a non-empty sequence without duplicates")
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("splits must be a non-empty sequence without duplicates")
    if any(split not in {"dev", "test"} for split in splits):
        raise ValueError("splits may contain only dev and test")
    if retrieve_k < 10 or final_k != 10 or final_k > retrieve_k:
        raise ValueError("benchmark requires retrieve_k >= 10 and final_k exactly 10")

    comparison_results: list[dict[str, object]] = []
    for split in splits:
        questions = [question for question in dataset.questions if question.split == split]
        if not questions:
            raise ABBenchmarkError(f"dataset contains no questions for split {split!r}")
        for mode in modes:
            question_reports: list[dict[str, object]] = []
            per_query_metrics: list[dict[str, float]] = []
            latency_samples: dict[str, list[float]] = {name: [] for name in _STAGE_NAMES}
            candidate_counts: list[int] = []
            answerable_count = 0
            for question in questions:
                started = time.perf_counter()
                try:
                    result = await pipeline.retrieve(
                        dataset.fixture_repo_id,
                        question.question,
                        mode=mode,
                    )
                except Exception as exc:
                    LOGGER.error(
                        "A/B retrieval failed split=%s mode=%s question_id=%s error_type=%s",
                        split,
                        mode.value,
                        question.question_id,
                        type(exc).__name__,
                    )
                    raise ABBenchmarkError(
                        f"retrieval failed for {split}/{mode.value}/{question.question_id}"
                    ) from exc
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                _validate_pipeline_result(
                    result, mode, dataset.fixture_repo_id, dataset.fixture_commit
                )
                if len(result.chunks) > 10:
                    raise ABBenchmarkError(
                        "pipeline returned more than the top-10 evaluation window"
                    )
                candidate_counts.append(result.raw_candidate_count)
                for stage_name in _STAGE_NAMES:
                    duration_value = result.stage_timings_ms.get(stage_name)
                    if duration_value is None:
                        if stage_name == "total":
                            duration_value = elapsed_ms
                        else:
                            raise ABBenchmarkError(f"pipeline omitted stage timing {stage_name!r}")
                    if not math.isfinite(duration_value) or duration_value < 0.0:
                        raise ABBenchmarkError(f"pipeline returned invalid {stage_name!r} latency")
                    latency_samples[stage_name].append(duration_value)

                retrieved_spans = [chunk.hit.span for chunk in result.chunks]
                gold_spans = [
                    SourceSpan(span.path, span.start_line, span.end_line)
                    for span in question.gold_spans
                ]
                metrics: dict[str, float] | None = None
                if question.answerable:
                    answerable_count += 1
                    metrics = {
                        **{
                            f"recall@{cutoff}": span_recall_at_k(
                                retrieved_spans,
                                gold_spans,
                                cutoff,
                            )
                            for cutoff in _METRIC_CUTOFFS
                        },
                        "mrr": mean_reciprocal_rank(retrieved_spans[:10], gold_spans),
                        "ndcg@10": binary_ndcg_at_k(
                            retrieved_spans,
                            gold_spans,
                            10,
                        ),
                    }
                    per_query_metrics.append(metrics)
                question_reports.append(
                    {
                        "question_id": question.question_id,
                        "question": question.question,
                        "answerable": question.answerable,
                        "raw_candidate_count": result.raw_candidate_count,
                        "source_mode": result.source_mode.value,
                        "top_dense_score": result.top_dense_score,
                        "retrieved": [
                            {
                                "rank": rank,
                                "point_id": chunk.hit.point_id,
                                "path": chunk.hit.span.path,
                                "start_line": chunk.hit.span.start_line,
                                "end_line": chunk.hit.span.end_line,
                                "score": chunk.score,
                                "retrieval_score": chunk.hit.score,
                                "raw_score": chunk.raw_score,
                                "probability_score": chunk.probability_score,
                                "source_mode": chunk.source_mode.value,
                            }
                            for rank, chunk in enumerate(result.chunks, start=1)
                        ],
                        "metrics": metrics,
                        "latency_ms": {
                            name: result.stage_timings_ms[name] for name in _STAGE_NAMES
                        },
                    }
                )
            if answerable_count == 0:
                raise ABBenchmarkError(f"split {split!r} contains no answerable questions")
            metric_names = (
                *(f"recall@{cutoff}" for cutoff in _METRIC_CUTOFFS),
                "mrr",
                "ndcg@10",
            )
            averaged_metrics = {
                name: sum(item[name] for item in per_query_metrics) / answerable_count
                for name in metric_names
            }
            comparison_results.append(
                {
                    "split": split,
                    "mode": mode.value,
                    "question_count": len(questions),
                    "answerable_question_count": answerable_count,
                    "excluded_unanswerable_question_count": len(questions) - answerable_count,
                    "metrics": averaged_metrics,
                    "latency_ms": {
                        stage: {
                            "p50": _percentile(latency_samples[stage], 50.0),
                            "p95": _percentile(latency_samples[stage], 95.0),
                        }
                        for stage in _STAGE_NAMES
                    },
                    "raw_candidate_count": {
                        "mean": sum(candidate_counts) / len(candidate_counts),
                        "min": min(candidate_counts),
                        "max": max(candidate_counts),
                    },
                    "questions": question_reports,
                }
            )

    return {
        "schema_version": 2,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "version": dataset.dataset_id,
            "schema_version": dataset.schema_version,
            "sha256": dataset_sha256,
            "fixture_repo_id": dataset.fixture_repo_id,
            "fixture_commit": dataset.fixture_commit,
        },
        "code": {"sha256": code_sha256, "git_commit": git_commit},
        "hardware": {
            "platform": platform.system(),
            "platform_release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
        },
        "config": {
            "modes": [mode.value for mode in modes],
            "splits": list(splits),
            "exact_search": True,
            "cache_enabled": False,
            "retrieve_k": retrieve_k,
            "final_k": final_k,
            "collection_name": collection_name,
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
            "metric_cutoffs": list(_METRIC_CUTOFFS),
            "query_rewrite_enabled": False,
        },
        "results": comparison_results,
    }


def _validate_pipeline_result(
    result: RetrievalResult,
    requested_mode: RetrievalMode,
    repo_id: str,
    commit_sha: str,
) -> None:
    """Reject mode, tenant, commit, or candidate-count mismatches before scoring."""
    if result.mode is not requested_mode:
        raise ABBenchmarkError("pipeline returned a result for a different retrieval mode")
    if result.raw_candidate_count < len(result.chunks):
        raise ABBenchmarkError("raw candidate count is smaller than returned chunk count")
    for chunk in result.chunks:
        if chunk.hit.repo_id != repo_id:
            raise ABBenchmarkError("retrieval result escaped the fixture repository filter")
        if chunk.hit.commit_sha != commit_sha:
            raise ABBenchmarkError(
                "retrieval result was not indexed from the pinned fixture commit"
            )


def _validate_digest(value: str, length: int, name: str) -> None:
    """Require a lowercase hexadecimal digest of the requested length."""
    if len(value) != length or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{name} must be lowercase hexadecimal with {length} characters")


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Calculate a linearly interpolated latency percentile."""
    if not values or not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile requires data and a value between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def render_markdown_report(report: dict[str, object]) -> str:
    """Render a comparison solely from a report object loaded from saved JSON."""
    results = report.get("results")
    if not isinstance(results, list):
        raise ValueError("saved benchmark JSON has no results list")
    dataset = report.get("dataset")
    code = report.get("code")
    hardware = report.get("hardware")
    config = report.get("config")
    if (
        not isinstance(dataset, dict)
        or not isinstance(code, dict)
        or not isinstance(hardware, dict)
        or not isinstance(config, dict)
    ):
        raise ValueError("saved benchmark JSON is missing dataset/code/hardware/config metadata")
    dataset_id = dataset.get("dataset_id")
    dataset_version = dataset.get("version")
    dataset_sha = dataset.get("sha256")
    platform_name = hardware.get("platform")
    machine = hardware.get("machine")
    processor = hardware.get("processor")
    logical_cpus = hardware.get("logical_cpu_count")
    if not all(
        isinstance(value, str) and value for value in (dataset_id, dataset_version, dataset_sha)
    ):
        raise ValueError("saved benchmark JSON is missing dataset version provenance")
    if not all(isinstance(value, str) and value for value in (platform_name, machine)):
        raise ValueError("saved benchmark JSON is missing hardware provenance")
    if processor is not None and not isinstance(processor, str):
        raise ValueError("saved benchmark JSON has invalid processor provenance")
    if logical_cpus is not None and (
        isinstance(logical_cpus, bool) or not isinstance(logical_cpus, int) or logical_cpus < 1
    ):
        raise ValueError("saved benchmark JSON has invalid logical CPU count")
    lines = [
        "# Retrieval A/B evaluation report",
        "",
        f"- Dataset: `{dataset_id}` (version `{dataset_version}`)",
        f"- Dataset SHA-256: `{dataset_sha}`",
        f"- Fixture commit: `{dataset.get('fixture_commit', 'unknown')}`",
        f"- Code commit: `{code.get('git_commit', 'unknown')}`",
        "- Hardware: "
        f"`{platform_name} {hardware.get('platform_release', '')} / {machine} / "
        f"{processor or 'processor not reported'} / "
        f"{logical_cpus if logical_cpus is not None else 'CPU count not reported'} logical CPUs`",
        f"- Exact search: `{str(config.get('exact_search')).lower()}`",
        f"- Cache enabled: `{str(config.get('cache_enabled')).lower()}`",
        "- Metrics exclude unanswerable questions; all values come from the saved JSON report.",
        "",
        "| Split | Mode | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | "
        "nDCG@10 | Total p50 ms | Total p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for raw_result in results:
        if not isinstance(raw_result, dict):
            raise ValueError("saved benchmark JSON contains a malformed result row")
        metrics = raw_result.get("metrics")
        latency = raw_result.get("latency_ms")
        if not isinstance(metrics, dict) or not isinstance(latency, dict):
            raise ValueError("saved benchmark JSON contains missing metrics/latencies")
        total_latency = latency.get("total")
        if not isinstance(total_latency, dict):
            raise ValueError("saved benchmark JSON contains missing total latency")
        values = [
            raw_result.get("split"),
            raw_result.get("mode"),
            raw_result.get("question_count"),
            metrics.get("recall@1"),
            metrics.get("recall@3"),
            metrics.get("recall@5"),
            metrics.get("recall@10"),
            metrics.get("mrr"),
            metrics.get("ndcg@10"),
            total_latency.get("p50"),
            total_latency.get("p95"),
        ]
        formatted = [
            _format_metric(value)
            if isinstance(value, int | float) and not isinstance(value, bool)
            else str(value)
            for value in values
        ]
        lines.append("| " + " | ".join(formatted) + " |")
    lines.append("")
    lines.append(
        "Per-stage p50/p95 latency, raw candidate counts, and per-question rankings "
        "are in the JSON report."
    )
    lines.append("")
    return "\n".join(lines)


def _format_metric(value: float | int) -> str:
    """Format numeric report cells deterministically."""
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _write_json_atomically(path: Path, report: dict[str, object]) -> None:
    """Durably save one JSON report before any Markdown is generated from it."""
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
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(
                report,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (OSError, TypeError, ValueError) as exc:
        LOGGER.exception("Could not atomically save A/B JSON report")
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise ABBenchmarkError("could not save A/B JSON report") from exc


def write_markdown_from_saved_json(json_path: Path, markdown_path: Path) -> str:
    """Reload a completed JSON report and write Markdown using only saved values."""
    try:
        report = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ABBenchmarkError(
            "saved JSON report could not be loaded for Markdown rendering"
        ) from exc
    if not isinstance(report, dict):
        raise ABBenchmarkError("saved JSON report root must be an object")
    markdown = render_markdown_report(report)
    try:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown, encoding="utf-8", newline="\n")
    except OSError as exc:
        LOGGER.exception("Could not write Markdown evaluation report")
        raise ABBenchmarkError("could not write Markdown evaluation report") from exc
    return markdown


def _parse_csv_values(raw: str, allowed: Sequence[str], name: str) -> tuple[str, ...]:
    """Parse a comma-separated list, rejecting empty, duplicate, or unknown values."""
    values = tuple(part.strip() for part in raw.split(","))
    if not values or any(not value for value in values):
        raise argparse.ArgumentTypeError(f"{name} must be a comma-separated list")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} must not contain duplicates")
    invalid = sorted(set(values) - set(allowed))
    if invalid:
        raise argparse.ArgumentTypeError(f"unsupported {name}: {', '.join(invalid)}")
    return values


def _build_parser() -> argparse.ArgumentParser:
    """Build the fixed exact-search comparison command."""
    parser = argparse.ArgumentParser(
        prog="scripts/run_benchmark.py",
        description="Compare exact dense, hybrid, and hybrid-rerank retrieval without tuning.",
    )
    parser.add_argument(
        "--modes",
        default="dense,hybrid,hybrid_rerank",
        help="comma-separated retrieval modes (default: all three)",
    )
    parser.add_argument(
        "--splits",
        default="dev,test",
        help="comma-separated golden dataset splits (default: dev,test)",
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--repo-root", type=Path, default=_REPOSITORY_ROOT)
    parser.add_argument("--output", type=Path, default=_DEFAULT_JSON)
    parser.add_argument("--markdown-output", type=Path, default=_DEFAULT_MARKDOWN)
    return parser


async def _run_live(args: argparse.Namespace) -> dict[str, object]:
    """Load the fixed resources, run all selected cells, and close service clients."""
    modes_raw = _parse_csv_values(args.modes, _ALLOWED_MODES, "modes")
    modes = tuple(RetrievalMode(value) for value in modes_raw)
    splits_raw = _parse_csv_values(args.splits, ("dev", "test"), "splits")
    splits = cast(tuple[Literal["dev", "test"], ...], splits_raw)
    dataset, dataset_sha256 = load_golden_dataset(args.dataset)
    validate_fixture_spans(dataset, args.repo_root)
    settings: Settings = get_settings()
    if settings.RETRIEVE_K < 10:
        raise ABBenchmarkError("RETRIEVE_K must be at least 10 for requested top-10 metrics")
    benchmark_final_k = 10
    if RetrievalMode.HYBRID_RERANK in modes and not settings.RERANKER_ENABLED:
        raise RerankerDisabledError("hybrid_rerank mode is disabled by configuration")

    collection_name = collection_name_for_model(settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM)
    qdrant_client = create_qdrant_client(settings)
    reranker: Reranker | None = None
    try:
        try:
            exists = await qdrant_client.collection_exists(collection_name)
        except Exception as exc:
            LOGGER.error("Qdrant collection check failed error_type=%s", type(exc).__name__)
            raise ABBenchmarkError("Qdrant collection availability check failed") from exc
        if not exists:
            raise ABBenchmarkError(f"Qdrant collection {collection_name!r} does not exist")
        embedder = await Embedder.from_settings(settings)
        dense_searcher = DenseSearcher(
            qdrant_client,
            collection_name=collection_name,
            vector_name="dense",
            default_limit=settings.RETRIEVE_K,
            exact_search=True,
        )
        hybrid_searcher = HybridSearcher(
            qdrant_client,
            collection_name,
            retrieve_k=settings.RETRIEVE_K,
            exact_search=True,
        )
        if RetrievalMode.HYBRID_RERANK in modes:
            reranker = await Reranker.from_settings(settings)
        pipeline = RetrievalPipeline(
            embedder=embedder,
            dense_searcher=dense_searcher,
            hybrid_searcher=hybrid_searcher,
            reranker=reranker,
            retrieve_k=settings.RETRIEVE_K,
            final_k=benchmark_final_k,
            query_rewrite_enabled=False,
        )
        return await run_ab_benchmark(
            dataset,
            dataset_sha256,
            pipeline,
            modes=modes,
            splits=splits,
            code_sha256=evaluation_code_sha256(args.repo_root),
            git_commit=git_revision(args.repo_root),
            retrieve_k=settings.RETRIEVE_K,
            final_k=benchmark_final_k,
            collection_name=collection_name,
            embedding_model=settings.EMBEDDING_MODEL,
            embedding_dimension=settings.EMBEDDING_DIM,
        )
    finally:
        if reranker is not None:
            await reranker.aclose()
        await qdrant_client.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fixed benchmark, persist JSON, then derive Markdown from that JSON."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        report = asyncio.run(_run_live(args))
        _write_json_atomically(args.output, report)
        markdown = write_markdown_from_saved_json(args.output, args.markdown_output)
        sys.stdout.write(markdown)
        sys.stdout.flush()
        return 0
    except (
        argparse.ArgumentTypeError,
        DatasetValidationError,
        ABBenchmarkError,
        RerankerDisabledError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:
        LOGGER.error("A/B benchmark failed error_type=%s message=%s", type(exc).__name__, exc)
        sys.stderr.write(f"A/B benchmark failed: {type(exc).__name__}: {exc}\n")
        return 1
    except Exception as exc:
        LOGGER.error("Unexpected A/B benchmark failure error_type=%s", type(exc).__name__)
        sys.stderr.write("A/B benchmark failed unexpectedly; see stderr logs.\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
