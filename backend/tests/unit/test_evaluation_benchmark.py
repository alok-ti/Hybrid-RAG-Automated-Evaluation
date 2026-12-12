"""Tests for benchmark reporting, latency percentiles, and reproducibility checks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from app.evaluation import benchmark
from app.evaluation.benchmark import (
    EVALUATION_CODE_PATHS,
    BenchmarkConfig,
    BenchmarkError,
    evaluation_code_sha256,
    reports_are_reproducible,
    run_benchmark,
    sanitize_endpoint,
)
from app.evaluation.dataset import load_golden_dataset
from app.evaluation.metrics import SourceSpan
from app.retrieval.dense_search import DenseSearchHit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPOSITORY_ROOT / "evals" / "golden_dataset.json"


class FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[tuple[str, str]] = []

    async def embed_query(self, text: str, *, repo_id: str) -> list[float]:
        self.queries.append((text, repo_id))
        return [1.0, 0.0, 0.0]


class EmptySearcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[float], int | None]] = []

    async def search(
        self, repo_id: str, query_vector: Sequence[float], limit: int | None = None
    ) -> list[DenseSearchHit]:
        self.calls.append((repo_id, list(query_vector), limit))
        return []


def _config(split: str = "test") -> BenchmarkConfig:
    return BenchmarkConfig(
        split=split,  # type: ignore[arg-type]
        k=5,
        limit=10,
        exact_search=True,
        collection_name="chunks_bge_384",
        vector_name="dense",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
        embedding_batch_size=32,
        embedding_device="cpu",
        query_prefix="Represent this sentence for searching relevant passages: ",
        qdrant_endpoint="https://user:secret@qdrant.example:6333/path?api_key=hidden",
        score_threshold=None,
    )


@pytest.mark.asyncio
async def test_benchmark_reports_hashes_results_and_answerable_only_metrics() -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)
    embedder = FakeEmbedder()
    searcher = EmptySearcher()

    report = await run_benchmark(
        dataset,
        dataset_sha256,
        embedder,
        searcher,
        config=_config(),
        code_sha256="a" * 64,
        git_commit=dataset.fixture_commit,
    )

    assert report["dataset"]["sha256"] == dataset_sha256  # type: ignore[index]
    assert report["code"]["sha256"] == "a" * 64  # type: ignore[index]
    assert report["config"]["qdrant_endpoint"] == "https://qdrant.example:6333"  # type: ignore[index]
    assert len(report["results"]) == 20  # type: ignore[arg-type]
    assert len(embedder.queries) == len(searcher.calls) == 20
    assert all(repo_id == dataset.fixture_repo_id for _text, repo_id in embedder.queries)
    assert all(call[0] == dataset.fixture_repo_id and call[2] == 10 for call in searcher.calls)

    aggregates = report["aggregates"]
    assert aggregates["answerable_question_count"] == 16  # type: ignore[index]
    assert aggregates["excluded_unanswerable_question_count"] == 4  # type: ignore[index]
    assert aggregates["mrr"] == 0.0  # type: ignore[index]
    results = report["results"]
    unanswerable = next(item for item in results if not item["answerable"])  # type: ignore[union-attr]
    assert unanswerable["metrics"] is None  # type: ignore[index]
    assert report["latency_ms"]["question_count"] == 20  # type: ignore[index]


@pytest.mark.asyncio
async def test_benchmark_rejects_results_from_a_different_indexed_commit() -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)

    class StaleCommitSearcher:
        async def search(
            self, repo_id: str, query_vector: Sequence[float], limit: int | None = None
        ) -> list[DenseSearchHit]:
            return [
                DenseSearchHit(
                    point_id="stale-point",
                    score=1.0,
                    repo_id=repo_id,
                    commit_sha="0" * 40,
                    span=SourceSpan("src/auth.py", 1, 1),
                    text=None,
                )
            ]

    with pytest.raises(BenchmarkError, match="pinned fixture commit"):
        await run_benchmark(
            dataset,
            dataset_sha256,
            FakeEmbedder(),
            StaleCommitSearcher(),
            config=_config("dev"),
            code_sha256="a" * 64,
            git_commit=dataset.fixture_commit,
        )


def test_benchmark_rejects_a_noncanonical_dataset_hash() -> None:
    dataset, _ = load_golden_dataset(DATASET_PATH)

    with pytest.raises(ValueError, match="does not match canonical"):
        import asyncio

        asyncio.run(
            run_benchmark(
                dataset,
                "0" * 64,
                FakeEmbedder(),
                EmptySearcher(),
                config=_config(),
                code_sha256="a" * 64,
                git_commit=dataset.fixture_commit,
            )
        )


@pytest.mark.asyncio
async def test_reproducibility_ignores_latency_but_detects_rank_changes() -> None:
    dataset, dataset_sha256 = load_golden_dataset(DATASET_PATH)
    first = await run_benchmark(
        dataset,
        dataset_sha256,
        FakeEmbedder(),
        EmptySearcher(),
        config=_config("dev"),
        code_sha256="b" * 64,
        git_commit=dataset.fixture_commit,
    )
    second = await run_benchmark(
        dataset,
        dataset_sha256,
        FakeEmbedder(),
        EmptySearcher(),
        config=_config("dev"),
        code_sha256="b" * 64,
        git_commit=dataset.fixture_commit,
    )
    first["latency_ms"]["p50_total"] = 1000.0  # type: ignore[index]
    second["latency_ms"]["p50_total"] = 2000.0  # type: ignore[index]

    assert reports_are_reproducible(first, second)
    second["results"][0]["retrieved"].append(  # type: ignore[index,union-attr]
        {"rank": 1, "point_id": "changed", "path": "src/a.py", "start_line": 1, "end_line": 1}
    )
    assert not reports_are_reproducible(first, second)


def test_percentile_interpolates_and_rejects_empty_latency_samples() -> None:
    assert benchmark._percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert benchmark._percentile([10.0, 20.0, 30.0, 40.0], 95.0) == pytest.approx(38.5)
    with pytest.raises(ValueError, match="at least one value"):
        benchmark._percentile([], 50.0)


def test_code_hash_is_repeatable_and_endpoint_sanitization_redacts_secrets() -> None:
    first_hash = evaluation_code_sha256(REPOSITORY_ROOT)
    second_hash = evaluation_code_sha256(REPOSITORY_ROOT)

    assert first_hash == second_hash
    assert len(first_hash) == 64
    assert sanitize_endpoint("https://user:secret@qdrant.example:6333/path?api_key=hidden") == (
        "https://qdrant.example:6333"
    )
    assert sanitize_endpoint("not a url") == "configured"


def test_code_hash_changes_when_the_ingestion_chunker_changes(tmp_path: Path) -> None:
    for relative_path in EVALUATION_CODE_PATHS:
        source_path = tmp_path / relative_path
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(b"initial content")

    initial_hash = evaluation_code_sha256(tmp_path)
    chunker_path = tmp_path / "backend/app/ingestion/chunker/ast_chunker.py"
    chunker_path.write_bytes(b"updated chunking behavior")

    assert evaluation_code_sha256(tmp_path) != initial_hash


def test_benchmark_config_rejects_cutoff_larger_than_search_limit() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        BenchmarkConfig(
            split="dev",
            k=11,
            limit=10,
            exact_search=True,
            collection_name="chunks",
            vector_name="dense",
            embedding_model="model",
            embedding_dimension=384,
            embedding_batch_size=1,
            embedding_device="cpu",
            query_prefix="",
            qdrant_endpoint="configured",
            score_threshold=None,
        )


def test_git_hash_failure_is_typed(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkError, match="cannot determine"):
        benchmark.git_revision(tmp_path)
