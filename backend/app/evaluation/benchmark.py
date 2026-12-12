"""Reproducible async benchmark orchestration and JSON result construction."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlsplit

from app.evaluation.dataset import GoldenDataset, canonical_dataset_sha256
from app.evaluation.metrics import (
    RetrievalMetrics,
    SourceSpan,
    aggregate_answerable_metrics,
    compute_retrieval_metrics,
)
from app.retrieval.dense_search import DenseSearchHit

LOGGER = logging.getLogger(__name__)

EVALUATION_CODE_PATHS: tuple[str, ...] = (
    "backend/app/evaluation/ab_benchmark.py",
    "backend/app/evaluation/benchmark.py",
    "backend/app/evaluation/dataset.py",
    "backend/app/evaluation/metrics.py",
    "backend/app/evaluation/ragas_judge.py",
    "backend/app/evaluation/runner.py",
    "backend/app/evaluation/worker.py",
    "backend/app/evaluation/cli.py",
    "backend/app/api/routes/evaluations.py",
    "backend/app/schemas/evaluation.py",
    "backend/app/db/models.py",
    "backend/app/db/repositories.py",
    "backend/app/generation/service.py",
    "backend/app/generation/guardrails.py",
    "backend/app/generation/prompts.py",
    "backend/app/retrieval/context_builder.py",
    "backend/app/clients/llm.py",
    "backend/app/workers/arq_worker.py",
    "backend/migrations/versions/0003_phase7_evaluation_runs.py",
    "backend/app/retrieval/dense_search.py",
    "backend/app/retrieval/filters.py",
    "backend/app/retrieval/hybrid_search.py",
    "backend/app/retrieval/pipeline.py",
    "backend/app/retrieval/query_analysis.py",
    "backend/app/retrieval/query_rewriter.py",
    "backend/app/retrieval/reranker.py",
    "backend/app/ingestion/chunker/__init__.py",
    "backend/app/ingestion/chunker/ast_chunker.py",
    "backend/app/ingestion/chunker/fallback.py",
    "backend/app/ingestion/chunker/languages.py",
    "backend/app/ingestion/chunker/markdown_chunker.py",
    "backend/app/ingestion/chunker/models.py",
    "backend/app/ingestion/cli.py",
    "backend/app/ingestion/embedder.py",
    "backend/app/ingestion/file_filter.py",
    "backend/app/ingestion/git_loader.py",
    "backend/app/ingestion/indexer.py",
    "backend/app/ingestion/pipeline.py",
    "backend/app/ingestion/sparse.py",
    "backend/app/ingestion/url_validator.py",
    "backend/app/core/config.py",
    "backend/app/core/enums.py",
    "backend/app/core/errors.py",
    "backend/app/clients/qdrant.py",
    "scripts/run_benchmark.py",
    "scripts/validate_dataset.py",
    "scripts/ingest_pinned_dataset.py",
    "backend/pyproject.toml",
    "backend/uv.lock",
)


class BenchmarkError(RuntimeError):
    """Raised when a benchmark cannot produce a complete, valid result."""


class QueryEmbedder(Protocol):
    """Minimal query-embedding interface used by the benchmark runner."""

    async def embed_query(self, text: str, *, repo_id: str) -> list[float]:
        """Encode one question using the configured query instruction."""
        raise NotImplementedError


class DenseSearchAdapter(Protocol):
    """Minimal dense-search interface used by the benchmark runner."""

    async def search(
        self, repo_id: str, query_vector: Sequence[float], limit: int | None = None
    ) -> list[DenseSearchHit]:
        """Return ranked, repository-scoped dense hits."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Settings that define one benchmark run without any parameter sweep."""

    split: Literal["dev", "test", "all"]
    k: int
    limit: int
    exact_search: bool
    collection_name: str
    vector_name: str
    embedding_model: str
    embedding_dimension: int
    embedding_batch_size: int
    embedding_device: str
    query_prefix: str
    qdrant_endpoint: str
    score_threshold: float | None

    def __post_init__(self) -> None:
        """Reject ambiguous or inconsistent run settings before search begins."""
        if self.split not in {"dev", "test", "all"}:
            raise ValueError("split must be dev, test, or all")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 1:
            raise ValueError("limit must be a positive integer")
        if self.k > self.limit:
            raise ValueError("k must not exceed the Qdrant search limit")
        if not isinstance(self.exact_search, bool):
            raise ValueError("exact_search must be a boolean")
        for field_name in ("collection_name", "vector_name", "embedding_model"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        if (
            isinstance(self.embedding_dimension, bool)
            or not isinstance(self.embedding_dimension, int)
            or self.embedding_dimension < 1
        ):
            raise ValueError("embedding_dimension must be a positive integer")
        if (
            isinstance(self.embedding_batch_size, bool)
            or not isinstance(self.embedding_batch_size, int)
            or self.embedding_batch_size < 1
        ):
            raise ValueError("embedding_batch_size must be a positive integer")
        if not self.embedding_device.strip():
            raise ValueError("embedding_device must not be empty")
        if not isinstance(self.query_prefix, str):
            raise ValueError("query_prefix must be a string")
        if not self.qdrant_endpoint.strip():
            raise ValueError("qdrant_endpoint must not be empty")
        if self.score_threshold is not None and (
            isinstance(self.score_threshold, bool)
            or not isinstance(self.score_threshold, int | float)
            or not math.isfinite(self.score_threshold)
            or not -1.0 <= self.score_threshold <= 1.0
        ):
            raise ValueError("score_threshold must be finite and between -1 and 1")


def evaluation_code_sha256(repository_root: str | Path) -> str:
    """Hash the benchmark, retrieval, query embedding, and collection code by path and bytes."""
    root = Path(repository_root)
    digest = hashlib.sha256()
    for relative_path in sorted(EVALUATION_CODE_PATHS):
        path = root / relative_path
        try:
            content = path.read_bytes()
        except OSError as exc:
            LOGGER.exception("Could not read evaluation code file %s", relative_path)
            raise BenchmarkError(f"cannot hash evaluation code file {relative_path!r}") from exc
        path_bytes = relative_path.encode("utf-8")
        digest.update(len(path_bytes).to_bytes(4, "big"))
        digest.update(path_bytes)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def git_revision(repository_root: str | Path) -> str:
    """Return the full checked-out commit SHA without incorporating dirty files."""
    try:
        revision = subprocess.run(
            ["git", "-C", str(repository_root), "rev-parse", "--verify", "HEAD^{commit}"],
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="strict",
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        LOGGER.exception("Could not determine benchmark Git revision")
        raise BenchmarkError("cannot determine benchmark Git revision") from exc
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise BenchmarkError("Git returned a malformed benchmark revision")
    return revision


def sanitize_endpoint(endpoint: str) -> str:
    """Return only the scheme, host, and port; omit URL credentials and query values."""
    try:
        parsed = urlsplit(endpoint)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return "configured"
    if not parsed.scheme or hostname is None:
        return "configured"
    formatted_host = f"[{hostname}]" if ":" in hostname else hostname
    port_suffix = f":{port}" if port is not None else ""
    return f"{parsed.scheme}://{formatted_host}{port_suffix}"


def _metric_payload(metrics: RetrievalMetrics, k: int) -> dict[str, float]:
    """Serialize metrics with the cutoff encoded in each key."""
    return {
        f"hit@{k}": metrics.hit_at_k,
        f"file_recall@{k}": metrics.file_recall_at_k,
        "mrr": metrics.mrr,
        f"ndcg@{k}": metrics.ndcg_at_k,
    }


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Calculate a linearly interpolated percentile over finite millisecond values."""
    if not values:
        raise ValueError("percentiles require at least one value")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if any(not math.isfinite(value) or value < 0.0 for value in ordered):
        raise ValueError("latency values must be finite and non-negative")
    position = (len(ordered) - 1) * percentile / 100.0
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] * (1.0 - fraction) + ordered[upper_index] * fraction


def _metric_model_payload(metrics: RetrievalMetrics | None, k: int) -> dict[str, float] | None:
    """Return no retrieval metrics for unanswerable questions."""
    return None if metrics is None else _metric_payload(metrics, k)


async def run_benchmark(
    dataset: GoldenDataset,
    dataset_sha256: str,
    embedder: QueryEmbedder,
    searcher: DenseSearchAdapter,
    *,
    config: BenchmarkConfig,
    code_sha256: str,
    git_commit: str,
) -> dict[str, object]:
    """Run one fixed-config retrieval pass and return a fully serializable report."""
    if len(dataset_sha256) != 64 or any(c not in "0123456789abcdef" for c in dataset_sha256):
        raise ValueError("dataset_sha256 must be a lowercase SHA-256 hex digest")
    if len(code_sha256) != 64 or any(c not in "0123456789abcdef" for c in code_sha256):
        raise ValueError("code_sha256 must be a lowercase SHA-256 hex digest")
    if len(git_commit) != 40 or any(c not in "0123456789abcdef" for c in git_commit):
        raise ValueError("git_commit must be a full lowercase SHA-1")
    if dataset_sha256 != canonical_dataset_sha256(dataset):
        raise ValueError("dataset_sha256 does not match canonical dataset JSON")

    questions = [
        question
        for question in dataset.questions
        if config.split == "all" or question.split == config.split
    ]
    if not questions:
        raise BenchmarkError(f"dataset contains no questions for split {config.split!r}")

    question_results: list[dict[str, object]] = []
    metric_pairs: list[tuple[bool, RetrievalMetrics]] = []
    total_latencies: list[float] = []
    answerable_count = 0
    for question in questions:
        total_started = time.perf_counter()
        embedding_started = time.perf_counter()
        try:
            query_vector = await embedder.embed_query(
                question.question,
                repo_id=dataset.fixture_repo_id,
            )
        except Exception as exc:
            LOGGER.error(
                "Query embedding failed for question_id=%s error_type=%s",
                question.question_id,
                type(exc).__name__,
            )
            raise BenchmarkError(
                f"query embedding failed for question {question.question_id!r}"
            ) from exc
        embedding_ms = (time.perf_counter() - embedding_started) * 1000.0

        search_started = time.perf_counter()
        try:
            hits = await searcher.search(
                dataset.fixture_repo_id,
                query_vector,
                limit=config.limit,
            )
        except Exception as exc:
            LOGGER.error(
                "Dense retrieval failed for question_id=%s error_type=%s",
                question.question_id,
                type(exc).__name__,
            )
            raise BenchmarkError(
                f"dense retrieval failed for question {question.question_id!r}"
            ) from exc
        search_ms = (time.perf_counter() - search_started) * 1000.0
        total_ms = (time.perf_counter() - total_started) * 1000.0
        if any(hit.repo_id != dataset.fixture_repo_id for hit in hits):
            raise BenchmarkError(
                f"search adapter returned a result outside the dataset repository for "
                f"{question.question_id!r}"
            )
        if any(hit.commit_sha != dataset.fixture_commit for hit in hits):
            raise BenchmarkError(
                f"search results were not indexed from the pinned fixture commit for "
                f"{question.question_id!r}"
            )

        retrieved_spans = [hit.span for hit in hits]
        metrics: RetrievalMetrics | None = None
        if question.answerable:
            answerable_count += 1
            metrics = compute_retrieval_metrics(
                retrieved_spans,
                [
                    SourceSpan(span.path, span.start_line, span.end_line)
                    for span in question.gold_spans
                ],
                config.k,
            )
            metric_pairs.append((True, metrics))
        else:
            metric_pairs.append((False, RetrievalMetrics(0.0, 0.0, 0.0, 0.0)))

        total_latencies.append(total_ms)
        question_results.append(
            {
                "question_id": question.question_id,
                "split": question.split,
                "question": question.question,
                "answerable": question.answerable,
                "gold_spans": [
                    {
                        "path": span.path,
                        "start_line": span.start_line,
                        "end_line": span.end_line,
                    }
                    for span in question.gold_spans
                ],
                "retrieved": [
                    {
                        "rank": rank,
                        "point_id": hit.point_id,
                        "path": hit.span.path,
                        "start_line": hit.span.start_line,
                        "end_line": hit.span.end_line,
                        "score": round(hit.score, 8),
                    }
                    for rank, hit in enumerate(hits[: config.limit], start=1)
                ],
                "metrics": _metric_model_payload(metrics, config.k),
                "latency_ms": {
                    "embedding": round(embedding_ms, 3),
                    "search": round(search_ms, 3),
                    "total": round(total_ms, 3),
                },
            }
        )

    aggregate_metrics = aggregate_answerable_metrics(metric_pairs)
    aggregates: dict[str, object] = {
        "answerable_question_count": answerable_count,
        "excluded_unanswerable_question_count": len(questions) - answerable_count,
        **{name: value for name, value in aggregate_metrics.items()},
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "dataset": {
            "dataset_id": dataset.dataset_id,
            "sha256": dataset_sha256,
            "fixture_commit": dataset.fixture_commit,
            "fixture_repo_id": dataset.fixture_repo_id,
        },
        "code": {"sha256": code_sha256, "git_revision": git_commit},
        "config": {
            "split": config.split,
            "k": config.k,
            "limit": config.limit,
            "exact_search": config.exact_search,
            "vector_name": config.vector_name,
            "collection_name": config.collection_name,
            "embedding_model": config.embedding_model,
            "embedding_dimension": config.embedding_dimension,
            "embedding_batch_size": config.embedding_batch_size,
            "embedding_device": config.embedding_device,
            "query_prefix": config.query_prefix,
            "score_threshold": config.score_threshold,
            "qdrant_endpoint": sanitize_endpoint(config.qdrant_endpoint),
            "repo_id_filter": dataset.fixture_repo_id,
            "relevance": "exact path, start_line, and end_line match",
            "unanswerable_policy": "excluded from all retrieval-metric aggregates",
        },
        "results": question_results,
        "aggregates": aggregates,
        "latency_ms": {
            "question_count": len(total_latencies),
            "p50_total": round(_percentile(total_latencies, 50.0), 3),
            "p95_total": round(_percentile(total_latencies, 95.0), 3),
            "percentile_method": "linear interpolation over sorted per-question total latency",
        },
    }
    LOGGER.info(
        "Retrieval benchmark completed: split=%s questions=%d answerable=%d",
        config.split,
        len(questions),
        answerable_count,
    )
    return report


def reproducibility_projection(report: dict[str, object]) -> str:
    """Serialize stable dataset, code, config, ranking, and metric fields only."""
    results_value = report.get("results")
    if not isinstance(results_value, list):
        raise ValueError("benchmark report results must be a list")
    stable_results: list[dict[str, object]] = []
    for result in results_value:
        if not isinstance(result, dict):
            raise ValueError("each benchmark question result must be an object")
        stable_results.append(
            {
                key: result.get(key)
                for key in (
                    "question_id",
                    "split",
                    "answerable",
                    "gold_spans",
                    "retrieved",
                    "metrics",
                )
            }
        )
    projection = {
        key: report.get(key)
        for key in ("schema_version", "dataset", "code", "config", "aggregates")
    }
    projection["results"] = stable_results
    try:
        return json.dumps(
            projection,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("benchmark report contains non-canonical deterministic fields") from exc


def reports_are_reproducible(first: dict[str, object], second: dict[str, object]) -> bool:
    """Compare deterministic benchmark outputs while ignoring elapsed-time fields."""
    return reproducibility_projection(first) == reproducibility_projection(second)
