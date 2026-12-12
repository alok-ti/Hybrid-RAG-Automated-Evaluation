"""Retrieval mode validation, query analysis, rewriting, and FINAL_K tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from app.core.enums import RetrievalMode
from app.core.errors import BadRequestError, RerankerDisabledError
from app.evaluation.metrics import SourceSpan
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.pipeline import RetrievalPipeline
from app.retrieval.query_analysis import analyze_query, rewrite_query
from app.retrieval.reranker import Reranker


def _hit(index: int) -> DenseSearchHit:
    return DenseSearchHit(
        point_id=f"point-{index}",
        score=1.0 / (index + 1),
        repo_id="repo-a",
        commit_sha="a" * 40,
        span=SourceSpan(f"src/file_{index}.py", index + 1, index + 2),
        text=f"def function_{index}(): return {index}",
        header=f"# src/file_{index}.py | def function_{index}",
    )


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def embed_query(self, text: str, *, repo_id: str) -> list[float]:
        self.calls.append((text, repo_id))
        return [0.1, 0.2, 0.3]


class FakeDenseSearcher:
    def __init__(self, hits: list[DenseSearchHit]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        repo_id: str,
        query_vector: Sequence[float],
        limit: int | None = None,
        *,
        language: str | None = None,
    ) -> list[DenseSearchHit]:
        self.calls.append(
            {"repo_id": repo_id, "vector": list(query_vector), "limit": limit, "language": language}
        )
        return self.hits


class FakeHybridSearcher:
    def __init__(self, hits: list[DenseSearchHit]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        repo_id: str,
        query_vector: Sequence[float],
        sparse_query: str,
        limit: int | None = None,
        *,
        additional_sparse_tokens: Sequence[str] = (),
        language: str | None = None,
    ) -> list[DenseSearchHit]:
        self.calls.append(
            {
                "repo_id": repo_id,
                "vector": list(query_vector),
                "sparse_query": sparse_query,
                "limit": limit,
                "additional_sparse_tokens": tuple(additional_sparse_tokens),
                "language": language,
            }
        )
        return self.hits


class FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def predict(self, _sentences: object, **_kwargs: object) -> list[float]:
        return self.scores


class FakeCondensor:
    def __init__(self, result: str) -> None:
        self.result = result
        self.calls: list[tuple[str, Sequence[tuple[str, str]]]] = []

    async def condense(self, query: str, history: Sequence[tuple[str, str]]) -> str:
        self.calls.append((query, tuple(history)))
        return self.result


@pytest.mark.parametrize(
    ("query", "clean", "language", "symbols", "paths"),
    [
        (
            "\tWhere is authenticate_user?\n",
            "Where is authenticate_user?",
            None,
            ("authenticate_user",),
            (),
        ),
        (
            "Find getUserById in TypeScript at src/auth/login.ts",
            "Find getUserById in TypeScript at src/auth/login.ts",
            "typescript",
            ("getUserById",),
            ("src/auth/login.ts",),
        ),
        ("What does the Python parser do?", "What does the Python parser do?", None, (), ()),
        (
            "Locate the resolver in C++ at src/compiler/parser.cc",
            "Locate the resolver in C++ at src/compiler/parser.cc",
            "cpp",
            (),
            ("src/compiler/parser.cc",),
        ),
        ("Check src/auth.py", "Check src/auth.py", None, (), ("src/auth.py",)),
        ("Use parse_token in python", "Use parse_token in python", "python", ("parse_token",), ()),
        ("\x00  Find\r\nreadConfig()  ", "Find readConfig()", None, ("readConfig()",), ()),
    ],
)
def test_query_analysis_table(
    query: str,
    clean: str,
    language: str | None,
    symbols: tuple[str, ...],
    paths: tuple[str, ...],
) -> None:
    analysis = analyze_query(query)

    assert analysis.clean_query == clean
    assert analysis.language == language
    assert analysis.symbols == symbols
    assert analysis.paths == paths
    assert set(analysis.sparse_tokens).issuperset(
        set(token for symbol in symbols for token in symbol.lower().replace("()", "").split("_"))
    )


@pytest.mark.asyncio
async def test_rewriter_runs_only_for_enabled_history_and_is_off_by_default() -> None:
    condensor = FakeCondensor("What resolves getUserById in TypeScript?")
    query = "  What does getUserById do?  "

    unchanged = await rewrite_query(
        query, [("old question", "old answer")], enabled=False, condensor=condensor
    )
    no_history = await rewrite_query(query, [], enabled=True, condensor=condensor)
    rewritten = await rewrite_query(
        query,
        [("Where is the user lookup?", "It is in the auth service.")],
        enabled=True,
        condensor=condensor,
    )

    assert unchanged == "What does getUserById do?"
    assert no_history == "What does getUserById do?"
    assert rewritten == "What resolves getUserById in TypeScript?"
    assert len(condensor.calls) == 1
    assert condensor.calls[0][1] == (("Where is the user lookup?", "It is in the auth service."),)


@pytest.mark.asyncio
async def test_dense_and_hybrid_modes_embed_once_filter_language_and_trim_final_k() -> None:
    candidates = [_hit(index) for index in range(5)]
    embedder = FakeEmbedder()
    dense = FakeDenseSearcher(candidates)
    hybrid = FakeHybridSearcher(candidates)
    pipeline = RetrievalPipeline(
        embedder=embedder,
        dense_searcher=dense,
        hybrid_searcher=hybrid,
        reranker=None,
        retrieve_k=5,
        final_k=2,
    )
    query = "Find getUserById in TypeScript at src/auth/login.ts"

    dense_result = await pipeline.retrieve("repo-a", query, mode="dense")
    hybrid_result = await pipeline.retrieve("repo-a", query, mode="hybrid")

    assert dense_result.mode is RetrievalMode.DENSE
    assert dense_result.source_mode is RetrievalMode.DENSE
    assert len(dense_result.chunks) == 2
    assert dense_result.raw_candidate_count == 5
    assert dense.calls[0]["limit"] == 5
    assert dense.calls[0]["language"] == "typescript"
    assert hybrid_result.mode is RetrievalMode.HYBRID
    assert hybrid_result.source_mode is RetrievalMode.HYBRID
    assert len(hybrid_result.chunks) == 2
    assert hybrid.calls[0]["limit"] == 5
    assert hybrid.calls[0]["language"] == "typescript"
    assert hybrid.calls[0]["sparse_query"] == query
    assert "getUserById" in hybrid.calls[0]["additional_sparse_tokens"]
    assert "src/auth/login.ts" not in hybrid.calls[0]["additional_sparse_tokens"]
    assert len(embedder.calls) == 2
    assert dense_result.stage_timings_ms.keys() == {
        "analysis",
        "rewrite",
        "query_embedding",
        "retrieval",
        "rerank",
        "total",
    }


@pytest.mark.asyncio
async def test_request_top_k_overrides_final_k_within_retrieve_limit() -> None:
    candidates = [_hit(index) for index in range(5)]
    dense = FakeDenseSearcher(candidates)
    pipeline = RetrievalPipeline(
        embedder=FakeEmbedder(),
        dense_searcher=dense,
        hybrid_searcher=FakeHybridSearcher(candidates),
        reranker=None,
        retrieve_k=5,
        final_k=2,
    )

    result = await pipeline.retrieve("repo-a", "question", top_k=4)

    assert len(result.chunks) == 4
    assert dense.calls[0]["limit"] == 5
    with pytest.raises(BadRequestError, match="top_k must be positive"):
        await pipeline.retrieve("repo-a", "question", top_k=6)


@pytest.mark.asyncio
async def test_hybrid_rerank_sorts_by_probability_and_keeps_source_mode() -> None:
    candidates = [_hit(index) for index in range(3)]
    embedder = FakeEmbedder()
    dense = FakeDenseSearcher([])
    hybrid = FakeHybridSearcher(candidates)
    reranker = Reranker(
        enabled=True,
        provider="cross_encoder",
        model_name="fake-cross-encoder",
        cross_encoder=FakeCrossEncoder([0.1, 0.95, 0.5]),
    )
    pipeline = RetrievalPipeline(
        embedder=embedder,
        dense_searcher=dense,
        hybrid_searcher=hybrid,
        reranker=reranker,
        retrieve_k=3,
        final_k=2,
    )

    result = await pipeline.retrieve("repo-a", "find function", mode="hybrid_rerank")

    assert result.mode is RetrievalMode.HYBRID_RERANK
    assert result.source_mode is RetrievalMode.HYBRID
    assert result.raw_candidate_count == 3
    assert [chunk.hit.point_id for chunk in result.chunks] == ["point-1", "point-2"]
    assert [chunk.score for chunk in result.chunks] == [0.95, 0.5]
    assert [chunk.raw_score for chunk in result.chunks] == [0.95, 0.5]
    assert all(chunk.probability_score is not None for chunk in result.chunks)
    assert all(chunk.source_mode is RetrievalMode.HYBRID for chunk in result.chunks)
    assert result.stage_timings_ms["rerank"] >= 0.0


@pytest.mark.asyncio
async def test_invalid_mode_and_disabled_hybrid_rerank_fail_without_fallback() -> None:
    embedder = FakeEmbedder()
    dense = FakeDenseSearcher([_hit(0)])
    hybrid = FakeHybridSearcher([_hit(0)])
    disabled = Reranker(enabled=False, provider="cross_encoder", model_name="disabled")
    pipeline = RetrievalPipeline(
        embedder=embedder,
        dense_searcher=dense,
        hybrid_searcher=hybrid,
        reranker=disabled,
    )

    with pytest.raises(BadRequestError) as invalid_mode:
        await pipeline.retrieve("repo-a", "question", mode="lexical")
    assert invalid_mode.value.code == "invalid_retrieval_mode"

    with pytest.raises(RerankerDisabledError) as disabled_error:
        await pipeline.retrieve("repo-a", "question", mode="hybrid_rerank")
    assert disabled_error.value.code == "reranker_disabled"
    assert disabled_error.value.http_status == 400
    assert embedder.calls == []
    assert dense.calls == []
    assert hybrid.calls == []


@pytest.mark.asyncio
async def test_pipeline_uses_fake_condensor_only_for_multi_turn_history() -> None:
    condensor = FakeCondensor("Find authenticate_user in Python")
    candidates = [_hit(0)]
    pipeline = RetrievalPipeline(
        embedder=FakeEmbedder(),
        dense_searcher=FakeDenseSearcher(candidates),
        hybrid_searcher=FakeHybridSearcher(candidates),
        reranker=None,
        query_rewrite_enabled=True,
        condensor=condensor,
    )

    result = await pipeline.retrieve(
        "repo-a",
        "Where is it?",
        mode=RetrievalMode.DENSE,
        history=[
            ("Where is auth?", "It is in the service."),
            ("How is it named?", "authenticate_user"),
        ],
    )

    assert result.clean_query == "Find authenticate_user in Python"
    assert len(condensor.calls) == 1
    assert pipeline.dense_searcher.calls[0]["language"] is None
