"""Single-query dense, hybrid, and explicit hybrid-rerank orchestration."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.core.enums import RetrievalMode
from app.core.errors import BadRequestError, QueryRewriteError, RerankerDisabledError
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.query_analysis import (
    HistoryCondensor,
    QueryAnalysis,
    analyze_query,
    rewrite_query,
    validate_history,
)
from app.retrieval.reranker import RerankedCandidate, Reranker

LOGGER = logging.getLogger(__name__)


class QueryEmbedder(Protocol):
    """Minimal async interface for one query embedding."""

    async def embed_query(self, text: str, *, repo_id: str) -> list[float]:
        """Return one normalized query embedding."""


class DenseSearcher(Protocol):
    """Dense backend interface used by the orchestration pipeline."""

    async def search(
        self,
        repo_id: str,
        query_vector: Sequence[float],
        limit: int | None = None,
        *,
        language: str | None = None,
    ) -> list[DenseSearchHit]:
        """Return ranked tenant-filtered candidates."""


class HybridSearcher(Protocol):
    """Dense-sparse backend interface used by the orchestration pipeline."""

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
        """Return ranked dense-sparse fused candidates."""


@dataclass(frozen=True, slots=True)
class PreparedQuery:
    """Validated request data and its single embedding, ready for cache lookup."""

    repo_id: str
    query: str
    mode: RetrievalMode
    history: tuple[tuple[str, str], ...]
    top_k: int
    analysis: QueryAnalysis
    query_vector: tuple[float, ...]
    analysis_ms: float
    embedding_ms: float
    started_at: float


@dataclass(frozen=True, slots=True)
class PipelineChunk:
    """One retrieved chunk and the score fields from its last pipeline stage."""

    hit: DenseSearchHit
    score: float
    raw_score: float
    probability_score: float | None
    source_mode: RetrievalMode


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Ranked chunks, provenance, candidate count, dense confidence, and timing."""

    mode: RetrievalMode
    source_mode: RetrievalMode
    query: str
    clean_query: str
    chunks: tuple[PipelineChunk, ...]
    stage_timings_ms: dict[str, float]
    raw_candidate_count: int
    top_dense_score: float | None = None


class RetrievalPipeline:
    """Validate and embed once, then retrieve and optionally rerank evidence."""

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        dense_searcher: DenseSearcher,
        hybrid_searcher: HybridSearcher,
        reranker: Reranker | None,
        retrieve_k: int = 50,
        final_k: int = 8,
        query_rewrite_enabled: bool = False,
        condensor: HistoryCondensor | None = None,
    ) -> None:
        """Validate limits and retain shared lifespan-owned retrieval dependencies."""
        if isinstance(retrieve_k, bool) or not isinstance(retrieve_k, int) or retrieve_k < 1:
            raise ValueError("retrieve_k must be a positive integer")
        if (
            isinstance(final_k, bool)
            or not isinstance(final_k, int)
            or not 1 <= final_k <= retrieve_k
        ):
            raise ValueError("final_k must be positive and no greater than retrieve_k")
        if not isinstance(query_rewrite_enabled, bool):
            raise ValueError("query_rewrite_enabled must be a boolean")
        self.embedder = embedder
        self.dense_searcher = dense_searcher
        self.hybrid_searcher = hybrid_searcher
        self.reranker = reranker
        self.retrieve_k = retrieve_k
        self.final_k = final_k
        self.query_rewrite_enabled = query_rewrite_enabled
        self.condensor = condensor

    async def prepare(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str = RetrievalMode.DENSE,
        history: Sequence[tuple[str, str]] | None = None,
        top_k: int | None = None,
    ) -> PreparedQuery:
        """Validate and embed the original query once, before a semantic-cache lookup."""
        selected_mode = _parse_mode(mode)
        resolved_final_k = self.final_k if top_k is None else top_k
        if (
            isinstance(resolved_final_k, bool)
            or not isinstance(resolved_final_k, int)
            or not 1 <= resolved_final_k <= self.retrieve_k
        ):
            raise BadRequestError("top_k must be positive and no greater than RETRIEVE_K")
        if not isinstance(repo_id, str) or not repo_id.strip() or repo_id != repo_id.strip():
            raise BadRequestError("repo_id must be non-empty and trimmed")
        if not isinstance(query, str):
            raise BadRequestError("query must be a string")
        if selected_mode is RetrievalMode.HYBRID_RERANK:
            if self.reranker is None:
                raise RerankerDisabledError("hybrid_rerank mode is disabled by configuration")
            self.reranker.require_enabled()

        started_at = time.perf_counter()
        analysis_started = time.perf_counter()
        analysis = analyze_query(query)
        if not analysis.clean_query:
            raise BadRequestError("query must contain searchable text")
        try:
            turns = validate_history(history)
        except (TypeError, ValueError) as exc:
            raise BadRequestError(
                "history must contain non-empty user/assistant message pairs"
            ) from exc
        analysis_ms = _elapsed_ms(analysis_started)

        embedding_started = time.perf_counter()
        query_vector = await self.embedder.embed_query(analysis.clean_query, repo_id=repo_id)
        embedding_ms = _elapsed_ms(embedding_started)
        validated_vector = _validate_embedding(query_vector)
        return PreparedQuery(
            repo_id=repo_id,
            query=query,
            mode=selected_mode,
            history=tuple(turns),
            top_k=resolved_final_k,
            analysis=analysis,
            query_vector=validated_vector,
            analysis_ms=analysis_ms,
            embedding_ms=embedding_ms,
            started_at=started_at,
        )

    async def retrieve_prepared(self, prepared: PreparedQuery) -> RetrievalResult:
        """On a cache miss, rewrite, retrieve, rerank, and trim without re-embedding."""
        if not isinstance(prepared, PreparedQuery):
            raise TypeError("prepared must be a PreparedQuery")
        if prepared.top_k < 1 or prepared.top_k > self.retrieve_k:
            raise BadRequestError("top_k must be positive and no greater than RETRIEVE_K")
        if prepared.mode is RetrievalMode.HYBRID_RERANK:
            if self.reranker is None:
                raise RerankerDisabledError("hybrid_rerank mode is disabled by configuration")
            self.reranker.require_enabled()

        rewrite_started = time.perf_counter()
        try:
            rewritten_query = await rewrite_query(
                prepared.analysis.clean_query,
                prepared.history,
                enabled=self.query_rewrite_enabled,
                condensor=self.condensor,
            )
        except Exception as exc:
            if isinstance(exc, QueryRewriteError):
                raise
            raise QueryRewriteError("Query history could not be condensed") from exc
        rewrite_ms = _elapsed_ms(rewrite_started)
        rewritten_analysis = analyze_query(rewritten_query)
        if not rewritten_analysis.clean_query:
            raise BadRequestError("query must contain searchable text")
        sparse_tokens = tuple(
            dict.fromkeys((*prepared.analysis.symbols, *rewritten_analysis.symbols))
        )

        retrieval_started = time.perf_counter()
        source_mode = (
            RetrievalMode.DENSE if prepared.mode is RetrievalMode.DENSE else RetrievalMode.HYBRID
        )
        top_dense_score: float | None = None
        if source_mode is RetrievalMode.DENSE:
            candidates = await self.dense_searcher.search(
                prepared.repo_id,
                prepared.query_vector,
                limit=self.retrieve_k,
                language=prepared.analysis.language,
            )
            if candidates:
                top_dense_score = candidates[0].score
        else:
            hybrid_outcome, dense_outcome = await asyncio.gather(
                self.hybrid_searcher.search(
                    prepared.repo_id,
                    prepared.query_vector,
                    rewritten_analysis.clean_query,
                    limit=self.retrieve_k,
                    additional_sparse_tokens=sparse_tokens,
                    language=prepared.analysis.language,
                ),
                self.dense_searcher.search(
                    prepared.repo_id,
                    prepared.query_vector,
                    limit=1,
                    language=prepared.analysis.language,
                ),
                return_exceptions=True,
            )
            if isinstance(hybrid_outcome, BaseException):
                raise hybrid_outcome
            candidates = hybrid_outcome
            if isinstance(dense_outcome, BaseException):
                if isinstance(dense_outcome, Exception):
                    LOGGER.error(
                        "Hybrid dense-confidence search failed repo_id=%s error_type=%s",
                        prepared.repo_id,
                        type(dense_outcome).__name__,
                    )
                else:
                    raise dense_outcome
            elif dense_outcome:
                top_dense_score = dense_outcome[0].score
        retrieval_ms = _elapsed_ms(retrieval_started)
        raw_candidate_count = len(candidates)

        rerank_ms = 0.0
        if prepared.mode is RetrievalMode.HYBRID_RERANK:
            assert self.reranker is not None
            rerank_started = time.perf_counter()
            ranked = await self.reranker.rerank(rewritten_analysis.clean_query, candidates)
            rerank_ms = _elapsed_ms(rerank_started)
            chunks = tuple(_reranked_chunk(item, source_mode) for item in ranked[: prepared.top_k])
        else:
            chunks = tuple(
                PipelineChunk(
                    hit=hit,
                    score=hit.score,
                    raw_score=hit.score,
                    probability_score=None,
                    source_mode=source_mode,
                )
                for hit in candidates[: prepared.top_k]
            )

        stage_timings_ms = {
            "analysis": prepared.analysis_ms,
            "rewrite": rewrite_ms,
            "query_embedding": prepared.embedding_ms,
            "retrieval": retrieval_ms,
            "rerank": rerank_ms,
            "total": _elapsed_ms(prepared.started_at),
        }
        return RetrievalResult(
            mode=prepared.mode,
            source_mode=source_mode,
            query=prepared.query,
            clean_query=rewritten_analysis.clean_query,
            chunks=chunks,
            stage_timings_ms=stage_timings_ms,
            raw_candidate_count=raw_candidate_count,
            top_dense_score=top_dense_score,
        )

    async def retrieve(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str = RetrievalMode.DENSE,
        history: Sequence[tuple[str, str]] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Run the complete retrieval path without cache interception."""
        prepared = await self.prepare(
            repo_id,
            query,
            mode=mode,
            history=history,
            top_k=top_k,
        )
        return await self.retrieve_prepared(prepared)


def _validate_embedding(values: Sequence[float]) -> tuple[float, ...]:
    """Freeze and validate one normalized embedding before sharing it with cache/search."""
    if not isinstance(values, Sequence) or isinstance(values, str | bytes) or not values:
        raise ValueError("query embedding must contain at least one numeric value")
    vector: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("query embedding values must be numeric and not boolean")
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError("query embedding values must be finite")
        vector.append(converted)
    return tuple(vector)


def _parse_mode(mode: RetrievalMode | str) -> RetrievalMode:
    """Convert user mode strings into the fixed, supported retrieval enum."""
    try:
        return RetrievalMode(mode)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(
            "mode must be one of: dense, hybrid, hybrid_rerank",
            code="invalid_retrieval_mode",
        ) from exc


def _reranked_chunk(candidate: RerankedCandidate, source_mode: RetrievalMode) -> PipelineChunk:
    """Preserve raw model and probability outputs alongside final sort score."""
    return PipelineChunk(
        hit=candidate.hit,
        score=candidate.probability_score,
        raw_score=candidate.raw_score,
        probability_score=candidate.probability_score,
        source_mode=source_mode,
    )


def _elapsed_ms(started: float) -> float:
    """Return a finite monotonic elapsed duration in milliseconds."""
    return max(0.0, (time.perf_counter() - started) * 1000.0)
