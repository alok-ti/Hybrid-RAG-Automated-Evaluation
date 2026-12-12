"""Fixed-split A/B aggregation and saved-JSON Markdown rendering tests."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.core.enums import RetrievalMode
from app.evaluation.ab_benchmark import (
    _parse_csv_values,
    _write_json_atomically,
    run_ab_benchmark,
    write_markdown_from_saved_json,
)
from app.evaluation.dataset import GoldenDataset, load_golden_dataset
from app.evaluation.metrics import SourceSpan
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import PipelineChunk, RetrievalResult

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class FakePipeline:
    def __init__(self, dataset: GoldenDataset) -> None:
        self.questions = {question.question: question for question in dataset.questions}
        self.commit_sha = dataset.fixture_commit

    async def retrieve(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> RetrievalResult:
        del history
        selected_mode = RetrievalMode(mode)
        question = self.questions[query]
        spans = (
            [SourceSpan(span.path, span.start_line, span.end_line) for span in question.gold_spans]
            if question.gold_spans
            else [SourceSpan("src/unrelated.py", 1, 2)]
        )
        source_mode = (
            RetrievalMode.DENSE if selected_mode is RetrievalMode.DENSE else RetrievalMode.HYBRID
        )
        chunks = tuple(
            PipelineChunk(
                hit=DenseSearchHit(
                    point_id=f"{question.question_id}-point-{index}",
                    score=0.8 - index * 0.01,
                    repo_id=repo_id,
                    commit_sha=self.commit_sha,
                    span=span,
                    text="def answer(): pass",
                    header="# src/answer.py | def answer",
                ),
                score=0.8 - index * 0.01,
                raw_score=0.8 - index * 0.01,
                probability_score=(
                    0.8 - index * 0.01 if selected_mode is RetrievalMode.HYBRID_RERANK else None
                ),
                source_mode=source_mode,
            )
            for index, span in enumerate(spans)
        )
        return RetrievalResult(
            mode=selected_mode,
            source_mode=source_mode,
            query=query,
            clean_query=query,
            chunks=chunks,
            stage_timings_ms={
                "analysis": 0.1,
                "rewrite": 0.0,
                "query_embedding": 0.2,
                "retrieval": 0.3,
                "rerank": 0.0 if selected_mode is not RetrievalMode.HYBRID_RERANK else 0.4,
                "total": 1.0,
            },
            raw_candidate_count=12,
            top_dense_score=0.82,
        )


@pytest.mark.asyncio
async def test_a_b_runner_uses_same_splits_and_all_retrieval_modes(tmp_path: Path) -> None:
    dataset, dataset_sha256 = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")
    pipeline = FakePipeline(dataset)
    modes = tuple(RetrievalMode)
    report = await run_ab_benchmark(
        dataset,
        dataset_sha256,
        pipeline,
        modes=modes,
        splits=("dev", "test"),
        code_sha256="b" * 64,
        git_commit="c" * 40,
        retrieve_k=50,
        final_k=10,
        collection_name="code_chunks_fixture_384",
        embedding_model="fixture-model",
        embedding_dimension=384,
    )

    assert report["schema_version"] == 2
    assert report["dataset"]["version"] == dataset.dataset_id
    assert report["hardware"]["platform"]
    assert report["hardware"]["machine"]
    assert report["config"] == {
        "modes": ["dense", "hybrid", "hybrid_rerank"],
        "splits": ["dev", "test"],
        "exact_search": True,
        "cache_enabled": False,
        "retrieve_k": 50,
        "final_k": 10,
        "collection_name": "code_chunks_fixture_384",
        "embedding_model": "fixture-model",
        "embedding_dimension": 384,
        "metric_cutoffs": [1, 3, 5, 10],
        "query_rewrite_enabled": False,
    }
    results = report["results"]
    assert isinstance(results, list)
    assert len(results) == 6
    dev_rows = [row for row in results if row["split"] == "dev"]
    test_rows = [row for row in results if row["split"] == "test"]
    assert all(row["question_count"] == 30 for row in dev_rows)
    assert all(row["question_count"] == 20 for row in test_rows)
    assert all(row["answerable_question_count"] == 24 for row in dev_rows)
    assert all(row["answerable_question_count"] == 16 for row in test_rows)
    assert all(row["excluded_unanswerable_question_count"] == 4 for row in test_rows)
    assert all(row["metrics"]["recall@10"] == 1.0 for row in results)
    assert all(row["metrics"]["mrr"] == 1.0 for row in results)
    assert all(row["latency_ms"]["retrieval"]["p50"] == pytest.approx(0.3) for row in results)
    assert all(row["raw_candidate_count"]["mean"] == 12.0 for row in results)
    ranked_chunk = results[0]["questions"][0]["retrieved"][0]
    assert ranked_chunk["retrieval_score"] == pytest.approx(0.8)
    assert ranked_chunk["raw_score"] == pytest.approx(0.8)
    assert ranked_chunk["probability_score"] is None
    assert results[0]["questions"][0]["top_dense_score"] == pytest.approx(0.82)

    json_path = tmp_path / "saved-report.json"
    markdown_path = tmp_path / "saved-report.md"
    _write_json_atomically(json_path, report)
    markdown = write_markdown_from_saved_json(json_path, markdown_path)

    assert markdown_path.read_text(encoding="utf-8") == markdown
    assert "| dev | dense | 30 |" in markdown
    assert "| test | hybrid_rerank | 20 |" in markdown
    assert "Recall@10" in markdown
    assert "version `phase7-flask-v1`" in markdown
    assert "Hardware:" in markdown
    assert "Code commit:" in markdown


@pytest.mark.asyncio
async def test_a_b_runner_enforces_a_fixed_top_ten_output_window() -> None:
    dataset, dataset_sha256 = load_golden_dataset(_REPOSITORY_ROOT / "evals/golden_dataset.json")

    with pytest.raises(ValueError, match="final_k exactly 10"):
        await run_ab_benchmark(
            dataset,
            dataset_sha256,
            FakePipeline(dataset),
            modes=(RetrievalMode.DENSE,),
            splits=("dev",),
            code_sha256="b" * 64,
            git_commit="c" * 40,
            retrieve_k=50,
            final_k=11,
            collection_name="code_chunks_fixture_384",
            embedding_model="fixture-model",
            embedding_dimension=384,
        )


def test_csv_mode_validation_rejects_unknown_and_duplicate_modes() -> None:
    assert _parse_csv_values("dense,hybrid", ("dense", "hybrid"), "modes") == (
        "dense",
        "hybrid",
    )
    for value in ("dense,dense", "dense,unknown", "dense,"):
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_csv_values(value, ("dense", "hybrid"), "modes")
