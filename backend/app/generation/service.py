"""Shared grounded-answer orchestration for HTTP, cache, and evaluation callers."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol
from uuid import uuid4

from app.cache.models import CachedAnswer, CacheDimensions
from app.clients.llm import ChatMessage, LLMStream
from app.core.config import INSUFFICIENT_SOURCES_MESSAGE, Settings
from app.core.enums import RetrievalMode
from app.core.errors import AppError, ConflictError, NotFoundError
from app.core.logging import get_logger, get_request_id
from app.db.registry import RepoRecord, RepoRegistry
from app.generation.citations import StreamingCitationParser
from app.generation.guardrails import GuardrailDecision, GuardrailPolicy
from app.generation.prompts import AnswerPrompt
from app.observability.metrics import CacheResult, MetricRegistry, QueryOutcome
from app.observability.timing import QueryTimings
from app.retrieval.context_builder import ContextBuilder, ContextBundle
from app.retrieval.pipeline import PreparedQuery, RetrievalResult
from app.schemas.query import QueryRequest

LOGGER = get_logger(__name__)
EventName = Literal["meta", "token", "citations", "telemetry", "done", "error"]
RetrievalObserver = Callable[[RetrievalResult, ContextBundle], Awaitable[None]]
_CITATION_MARKER_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


@dataclass(frozen=True, slots=True)
class QueryEvent:
    """One domain event, independent of its later HTTP/SSE representation."""

    name: EventName
    data: object


@dataclass(frozen=True, slots=True)
class GenerationAttempt:
    """A fully collected model attempt that has not yet been exposed to the client."""

    text_chunks: tuple[str, ...]
    answer: str
    parser: StreamingCitationParser
    usage: dict[str, int | None] | None
    grounded: bool


class AnswerCache(Protocol):
    """Semantic cache boundary keyed by one query vector and all C8 tags."""

    async def get(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
    ) -> CachedAnswer | None:
        """Return a same-contract, sufficiently close answer or a cache miss."""
        raise NotImplementedError

    async def put(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
        answer: CachedAnswer,
    ) -> bool:
        """Store a completed grounded standalone answer and report success."""
        raise NotImplementedError


class NoAnswerCache:
    """Cache adapter used when caching is disabled or not configured."""

    async def get(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
    ) -> CachedAnswer | None:
        del query_text, query_vector, dimensions
        return None

    async def put(
        self,
        query_text: str,
        query_vector: Sequence[float],
        dimensions: CacheDimensions,
        answer: CachedAnswer,
    ) -> bool:
        del query_text, query_vector, dimensions, answer
        return False


class Guardrail(Protocol):
    """Confidence policy evaluated after retrieval and before answer generation."""

    def decide(
        self,
        mode: RetrievalMode | str,
        retrieval_result: RetrievalResult,
    ) -> GuardrailDecision:
        """Return an allow/refuse decision from the mode-specific confidence score."""
        raise NotImplementedError


class QueryLogger(Protocol):
    """Storage boundary for terminal and partial query records."""

    async def record_completed(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: Literal["completed", "refused"],
        stage: str,
        emitted_characters: int,
        duration_ms: float,
        cache_hit: bool,
    ) -> None:
        """Record a completed or refused answer at the terminal stream boundary."""
        raise NotImplementedError

    async def record_partial(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        stage: str,
        emitted_characters: int,
    ) -> None:
        """Record a query whose client disconnected before completion."""
        raise NotImplementedError


class NoopQueryLogger:
    """No-op logger adapter; structured query logging remains enabled."""

    async def record_completed(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: Literal["completed", "refused"],
        stage: str,
        emitted_characters: int,
        duration_ms: float,
        cache_hit: bool,
    ) -> None:
        """Discard a terminal record when persistence was not configured."""
        del (
            query_id,
            request_id,
            repo_id,
            query,
            mode,
            commit_sha,
            outcome,
            stage,
            emitted_characters,
            duration_ms,
            cache_hit,
        )

    async def record_partial(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        stage: str,
        emitted_characters: int,
    ) -> None:
        del query_id, request_id, repo_id, query, mode, commit_sha, stage, emitted_characters


class QueryLogFailureMetric(Protocol):
    """Counter incremented when a query-log write fails at the service boundary."""

    def increment_query_log_failure(self) -> None:
        """Record one failed persistence attempt."""
        raise NotImplementedError


class LLMClient(Protocol):
    """Streaming model interface injected into the RAG service."""

    def stream(self, messages: Sequence[ChatMessage]) -> LLMStream:
        """Return a single-use asynchronous stream of answer text deltas."""
        raise NotImplementedError


class RetrievalService(Protocol):
    """Pipeline interface that exposes prepare/cache/retrieve ordering."""

    async def prepare(
        self,
        repo_id: str,
        query: str,
        *,
        mode: RetrievalMode | str,
        history: Sequence[tuple[str, str]] | None = None,
        top_k: int | None = None,
    ) -> PreparedQuery:
        """Validate and embed once before semantic-cache lookup."""
        raise NotImplementedError

    async def retrieve_prepared(self, prepared: PreparedQuery) -> RetrievalResult:
        """Rewrite and retrieve using the already-computed query vector."""
        raise NotImplementedError


class RAGService:
    """Retrieve evidence, enforce confidence/citation rules, and stream safe answers."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: RepoRegistry,
        retriever: RetrievalService,
        context_builder: ContextBuilder,
        prompt: AnswerPrompt,
        llm: LLMClient,
        guardrail: Guardrail | None = None,
        answer_cache: AnswerCache | None = None,
        query_logger: QueryLogger | None = None,
        query_log_failure_metric: QueryLogFailureMetric | None = None,
        query_metrics: MetricRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.retriever = retriever
        self.context_builder = context_builder
        self.prompt = prompt
        self.llm = llm
        self.guardrail = guardrail or GuardrailPolicy.from_file(settings.GUARDRAIL_CALIBRATION_PATH)
        self.answer_cache = answer_cache or NoAnswerCache()
        self.query_logger = query_logger or NoopQueryLogger()
        self.query_log_failure_metric = query_log_failure_metric
        self.query_metrics = query_metrics

    async def answer(
        self,
        request: QueryRequest,
        *,
        repo_record: RepoRecord | None = None,
        on_retrieval: RetrievalObserver | None = None,
    ) -> AsyncGenerator[QueryEvent, None]:
        """Yield C9 events and optionally observe the built evidence before generation."""
        query_id = str(uuid4())
        request_id = get_request_id()
        timings = QueryTimings()
        stage = "repository_validation"
        emitted_characters = 0
        repository: RepoRecord | None = repo_record
        interruption: str | None = None
        terminal_outcome: Literal["completed", "refused"] | None = None
        cache_hit = False
        cache_metric_result: CacheResult = "disabled"
        metric_stage_durations: dict[str, float] = {}
        commit_sha = ""
        try:
            if repository is None:
                repository = await self.registry.get(request.repo_id)
            if repository is None:
                raise NotFoundError("Repository is not registered")
            if repository.last_indexed_sha is None:
                raise ConflictError("Repository has not been indexed")
            commit_sha = repository.last_indexed_sha

            stage = "query_validation_and_embedding"
            prepared = await self.retriever.prepare(
                request.repo_id,
                request.query,
                mode=request.mode,
                history=request.history_pairs(),
                top_k=request.top_k or self.settings.FINAL_K,
            )
            timings.embed_ms = prepared.embedding_ms
            metric_stage_durations["embed"] = prepared.embedding_ms / 1000.0
            cache_dimensions = self._cache_dimensions(request, repository, prepared)
            standalone = not prepared.history
            cache_enabled = (
                self.settings.SEMANTIC_CACHE_ENABLED and request.use_cache and standalone
            )
            cached_answer: CachedAnswer | None = None
            if cache_enabled:
                cache_metric_result = "miss"
                stage = "cache_lookup"
                cache_started = time.perf_counter()
                try:
                    cached_answer = await self.answer_cache.get(
                        prepared.analysis.clean_query,
                        prepared.query_vector,
                        cache_dimensions,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    cache_metric_result = "error"
                    LOGGER.warning(
                        "semantic_cache_lookup_failed",
                        request_id=request_id,
                        repo_id=request.repo_id,
                        query_id=query_id,
                        stage="cache_lookup",
                        error_type=type(exc).__name__,
                    )
                timings.cache_ms = _elapsed_ms(cache_started)
                metric_stage_durations["cache"] = timings.cache_ms / 1000.0
                if cached_answer is not None and not _cache_answer_is_usable(cached_answer):
                    LOGGER.warning(
                        "semantic_cache_answer_rejected",
                        request_id=request_id,
                        repo_id=request.repo_id,
                        query_id=query_id,
                        stage="cache_validation",
                    )
                    cached_answer = None

            if cached_answer is not None:
                cache_hit = True
                cache_metric_result = "hit"
                yield QueryEvent(
                    "meta",
                    {
                        "query_id": query_id,
                        "mode": request.mode.value,
                        "cache_hit": True,
                        "commit_sha": commit_sha,
                    },
                )
                timings.mark_first_token()
                emitted_characters += len(cached_answer.answer)
                yield QueryEvent("token", {"t": cached_answer.answer})
                yield QueryEvent(
                    "citations",
                    [dict(citation) for citation in cached_answer.citations],
                )
                yield QueryEvent("telemetry", timings.as_payload())
                terminal_outcome = "completed"
                yield QueryEvent(
                    "done",
                    {
                        "refused": False,
                        "cached": True,
                        "usage": cached_answer.usage,
                    },
                )
                return

            yield QueryEvent(
                "meta",
                {
                    "query_id": query_id,
                    "mode": request.mode.value,
                    "cache_hit": False,
                    "commit_sha": commit_sha,
                },
            )

            stage = "retrieval"
            retrieval = await self.retriever.retrieve_prepared(prepared)
            timings.set_retrieval_stages(retrieval.stage_timings_ms)
            for source_name, metric_name in (
                ("rewrite", "rewrite"),
                ("retrieval", "search"),
                ("rerank", "rerank"),
            ):
                if source_name in retrieval.stage_timings_ms:
                    metric_stage_durations[metric_name] = (
                        retrieval.stage_timings_ms[source_name] / 1000.0
                    )
            stage = "context_build"
            context = await asyncio.to_thread(self.context_builder.build, retrieval.chunks)
            if on_retrieval is not None:
                await on_retrieval(retrieval, context)

            stage = "guardrail"
            decision = self.guardrail.decide(request.mode, retrieval)
            LOGGER.info(
                "confidence_guardrail_decision",
                request_id=request_id,
                repo_id=request.repo_id,
                query_id=query_id,
                mode=decision.mode.value,
                action=decision.action,
                score=decision.score,
                threshold=decision.threshold,
                reason=decision.reason,
            )
            if not decision.allowed:
                yield QueryEvent("citations", [])
                yield QueryEvent("telemetry", timings.as_payload())
                terminal_outcome = "refused"
                yield QueryEvent(
                    "done",
                    {"refused": True, "cached": False, "usage": None},
                )
                return

            messages = self.prompt.messages(
                question=request.query,
                sources=context.prompt_block,
                insufficient_sources_message=INSUFFICIENT_SOURCES_MESSAGE,
            )
            stage = "llm_stream"
            attempt = await self._collect_answer(
                messages,
                source_count=len(context.sources),
                request_id=request_id,
                repo_id=request.repo_id,
                query_id=query_id,
            )
            if not attempt.grounded and self.settings.GUARDRAIL_STRICT_REGENERATION_ENABLED:
                LOGGER.warning(
                    "answer_missing_valid_citations_retrying",
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query_id=query_id,
                    stage="citation_validation",
                )
                strict_messages = self.prompt.messages(
                    question=request.query,
                    sources=context.prompt_block,
                    insufficient_sources_message=INSUFFICIENT_SOURCES_MESSAGE,
                    strict_grounding=True,
                )
                attempt = await self._collect_answer(
                    strict_messages,
                    source_count=len(context.sources),
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query_id=query_id,
                )
            if not attempt.grounded:
                LOGGER.warning(
                    "answer_refused_without_valid_citations",
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query_id=query_id,
                    stage="citation_validation",
                    retry_enabled=self.settings.GUARDRAIL_STRICT_REGENERATION_ENABLED,
                )
                yield QueryEvent("citations", [])
                yield QueryEvent("telemetry", timings.as_payload())
                terminal_outcome = "refused"
                yield QueryEvent(
                    "done",
                    {"refused": True, "cached": False, "usage": attempt.usage},
                )
                return

            if attempt.parser.hallucinated_count:
                LOGGER.warning(
                    "hallucinated_citations_removed",
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query_id=query_id,
                    stage="citation_validation",
                    count=attempt.parser.hallucinated_count,
                )
            citation_payload = _validated_citations(attempt.parser, context)
            if cache_enabled:
                cached_to_store = CachedAnswer(
                    answer=attempt.answer,
                    citations=tuple(dict(citation) for citation in citation_payload),
                    usage=attempt.usage,
                    grounded=True,
                    standalone=True,
                    refused=False,
                )
                try:
                    await self.answer_cache.put(
                        prepared.analysis.clean_query,
                        prepared.query_vector,
                        cache_dimensions,
                        cached_to_store,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    LOGGER.warning(
                        "semantic_cache_store_failed",
                        request_id=request_id,
                        repo_id=request.repo_id,
                        query_id=query_id,
                        stage="cache_store",
                        error_type=type(exc).__name__,
                    )

            for text_chunk in attempt.text_chunks:
                if not text_chunk:
                    continue
                timings.mark_first_token()
                emitted_characters += len(text_chunk)
                yield QueryEvent("token", {"t": text_chunk})
            yield QueryEvent("citations", citation_payload)
            yield QueryEvent("telemetry", timings.as_payload())
            terminal_outcome = "completed"
            yield QueryEvent("done", {"refused": False, "cached": False, "usage": attempt.usage})
        except asyncio.CancelledError:
            interruption = "cancelled"
            raise
        except GeneratorExit:
            interruption = "consumer_closed"
            raise
        except AppError as exc:
            LOGGER.warning(
                "query_stream_failed",
                request_id=request_id,
                repo_id=request.repo_id,
                query_id=query_id,
                stage=stage,
                code=exc.code,
            )
            yield QueryEvent("error", {"code": exc.code, "message": exc.message})
        except Exception as exc:
            LOGGER.exception(
                "query_stream_failed",
                request_id=request_id,
                repo_id=request.repo_id,
                query_id=query_id,
                stage=stage,
                error_type=type(exc).__name__,
            )
            yield QueryEvent(
                "error",
                {"code": "internal_error", "message": "Answer generation failed"},
            )
        finally:
            if self.query_metrics is not None:
                try:
                    final_timings = timings.as_payload()
                    total_ms = final_timings["total_ms"]
                    metric_stage_durations["total"] = float(total_ms or 0.0) / 1000.0
                    ttft_ms = timings.ttft_ms
                    if ttft_ms is not None:
                        metric_stage_durations["ttft"] = ttft_ms / 1000.0
                    if terminal_outcome is not None:
                        metric_outcome: QueryOutcome = terminal_outcome
                    elif interruption is not None:
                        metric_outcome = "partial" if emitted_characters else "cancelled"
                    else:
                        metric_outcome = "error"
                    self.query_metrics.record_query(
                        outcome=metric_outcome,
                        cache_result=cache_metric_result,
                        stage_durations_seconds=metric_stage_durations,
                    )
                except Exception as metrics_exc:
                    LOGGER.warning(
                        "query_metric_record_failed",
                        request_id=request_id,
                        error_type=type(metrics_exc).__name__,
                    )
            if terminal_outcome is not None:
                await self._record_completed_safely(
                    query_id=query_id,
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query=request.query,
                    mode=request.mode.value,
                    commit_sha=commit_sha,
                    outcome=terminal_outcome,
                    stage=stage,
                    emitted_characters=emitted_characters,
                    duration_ms=float(timings.as_payload()["total_ms"] or 0.0),
                    cache_hit=cache_hit,
                )
            elif commit_sha:
                if interruption is not None:
                    LOGGER.info(
                        "query_stream_interrupted",
                        request_id=request_id,
                        repo_id=request.repo_id,
                        query_id=query_id,
                        mode=request.mode.value,
                        commit_sha=commit_sha,
                        stage=stage,
                        emitted_characters=emitted_characters,
                    )
                await self._record_partial_safely(
                    query_id=query_id,
                    request_id=request_id,
                    repo_id=request.repo_id,
                    query=request.query,
                    mode=request.mode.value,
                    commit_sha=commit_sha,
                    stage=stage,
                    emitted_characters=emitted_characters,
                )

    async def _record_partial_safely(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        stage: str,
        emitted_characters: int,
    ) -> None:
        """Swallow partial-log failures only at the terminal stream boundary."""
        try:
            await self.query_logger.record_partial(
                query_id=query_id,
                request_id=request_id,
                repo_id=repo_id,
                query=query,
                mode=mode,
                commit_sha=commit_sha,
                stage=stage,
                emitted_characters=emitted_characters,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._query_log_failed(
                query_id=query_id,
                repo_id=repo_id,
                outcome="partial",
                error=exc,
            )

    async def _record_completed_safely(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: Literal["completed", "refused"],
        stage: str,
        emitted_characters: int,
        duration_ms: float,
        cache_hit: bool,
    ) -> None:
        """Swallow query-log failures only here, after recording a failure metric."""
        try:
            await self.query_logger.record_completed(
                query_id=query_id,
                request_id=request_id,
                repo_id=repo_id,
                query=query,
                mode=mode,
                commit_sha=commit_sha,
                outcome=outcome,
                stage=stage,
                emitted_characters=emitted_characters,
                duration_ms=duration_ms,
                cache_hit=cache_hit,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._query_log_failed(
                query_id=query_id,
                repo_id=repo_id,
                outcome=outcome,
                error=exc,
            )

    def _query_log_failed(
        self,
        *,
        query_id: str,
        repo_id: str,
        outcome: str,
        error: Exception,
    ) -> None:
        """Emit a sanitized failure event and increment the process counter."""
        LOGGER.error(
            "query_log_write_failed",
            query_id=query_id,
            repo_id=repo_id,
            outcome=outcome,
            error_type=type(error).__name__,
        )
        if self.query_log_failure_metric is not None:
            self.query_log_failure_metric.increment_query_log_failure()

    async def _collect_answer(
        self,
        messages: Sequence[ChatMessage],
        *,
        source_count: int,
        request_id: str,
        repo_id: str,
        query_id: str,
    ) -> GenerationAttempt:
        """Consume one upstream stream fully before exposing any answer text."""
        parser = StreamingCitationParser(source_count)
        output_chunks: list[str] = []
        stream = self.llm.stream(messages)
        try:
            async for delta in stream:
                if not delta:
                    continue
                safe_text = parser.feed(delta)
                if safe_text:
                    output_chunks.append(safe_text)
            trailing_text = parser.finish()
            if trailing_text:
                output_chunks.append(trailing_text)
            answer = "".join(output_chunks)
            grounded = _is_grounded_answer(answer, parser, source_count)
            usage = stream.usage.as_payload() if stream.usage is not None else None
            return GenerationAttempt(
                text_chunks=tuple(output_chunks),
                answer=answer,
                parser=parser,
                usage=usage,
                grounded=grounded,
            )
        finally:
            try:
                await stream.aclose()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.exception(
                    "llm_stream_cleanup_failed",
                    request_id=request_id,
                    repo_id=repo_id,
                    query_id=query_id,
                    stage="llm_stream_cleanup",
                    error_type=type(exc).__name__,
                )

    def _cache_dimensions(
        self,
        request: QueryRequest,
        repository: RepoRecord,
        prepared: PreparedQuery,
    ) -> CacheDimensions:
        """Bind cache entries to repo revision, mode, models, prompt, and code language."""
        assert repository.last_indexed_sha is not None
        reranked = request.mode is RetrievalMode.HYBRID_RERANK
        return CacheDimensions(
            repo_id=request.repo_id,
            commit_sha=repository.last_indexed_sha,
            mode=request.mode,
            prompt_version=self.prompt.prompt_version,
            embedding_model=self.settings.EMBEDDING_MODEL,
            embedding_dimension=self.settings.EMBEDDING_DIM,
            llm_model=self.settings.LLM_MODEL,
            reranker_provider=self.settings.RERANKER_PROVIDER if reranked else "none",
            reranker_model=self.settings.RERANKER_MODEL if reranked else "none",
            code_language=prepared.analysis.language or "unspecified",
        )


def _is_grounded_answer(
    answer: str,
    parser: StreamingCitationParser,
    source_count: int,
) -> bool:
    """Require substantive prose and at least one parser-validated source citation."""
    if source_count < 1 or not parser.used_sources:
        return False
    without_citations = _CITATION_MARKER_RE.sub("", answer).strip()
    return any(character.isalnum() for character in without_citations)


def _cache_answer_is_usable(answer: CachedAnswer) -> bool:
    """Reject stale or malformed cache payloads before emitting them to clients."""
    if (
        not answer.answer.strip()
        or not answer.citations
        or not answer.grounded
        or not answer.standalone
        or answer.refused
    ):
        return False
    cited_numbers = {
        int(number)
        for expression in _CITATION_MARKER_RE.findall(answer.answer)
        for number in re.findall(r"\d+", expression)
    }
    return any(
        isinstance(citation.get("n"), int)
        and not isinstance(citation.get("n"), bool)
        and citation.get("n") in cited_numbers
        for citation in answer.citations
    )


def _validated_citations(
    parser: StreamingCitationParser,
    context: ContextBundle,
) -> list[dict[str, object]]:
    """Map each first-used valid source number to its real retrieved chunk."""
    source_map = context.source_map
    citations: list[dict[str, object]] = []
    for number in parser.used_sources:
        source = source_map.get(number)
        if source is None:
            raise ValueError("citation parser returned a source number without context")
        citations.append(
            {
                "n": number,
                "chunk_id": source.chunk_id,
                "path": source.path,
                "start_line": source.start_line,
                "end_line": source.end_line,
                "score": source.score,
            }
        )
    return citations


def _elapsed_ms(started: float) -> float:
    """Return a finite monotonic elapsed duration in milliseconds."""
    return max(0.0, (time.perf_counter() - started) * 1000.0)
