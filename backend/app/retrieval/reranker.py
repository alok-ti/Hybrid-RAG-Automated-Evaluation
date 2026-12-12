"""Async, lifespan-loaded local or Cohere reranking for repository chunks."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from app.core.errors import RerankerDisabledError, RerankerError
from app.retrieval.dense_search import DenseSearchHit

if TYPE_CHECKING:
    from app.core.config import Settings

LOGGER = logging.getLogger(__name__)
RerankerProvider = Literal["cross_encoder", "cohere"]


class CrossEncoderModel(Protocol):
    """The pinned Sentence-Transformers CrossEncoder prediction surface."""

    def predict(
        self,
        sentences: Sequence[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
    ) -> object:
        """Return model prediction scores for each query-document pair."""


class CohereResult(Protocol):
    """One Cohere rerank result carrying the input index and relevance score."""

    index: int
    relevance_score: float


class CohereResponse(Protocol):
    """Minimal result shape shared by the pinned Cohere V2 SDK and test fakes."""

    results: Sequence[CohereResult]


class CohereClient(Protocol):
    """Minimal asynchronous rerank API used by the optional Cohere backend."""

    async def rerank(
        self,
        *,
        model: str,
        query: str,
        documents: Sequence[str],
        top_n: int,
        max_tokens_per_doc: int,
    ) -> CohereResponse:
        """Return indexed relevance scores for input documents."""


@dataclass(frozen=True, slots=True)
class RerankedCandidate:
    """One source chunk with original API score and its probability interpretation."""

    hit: DenseSearchHit
    raw_score: float
    probability_score: float


class Reranker:
    """Use a local CrossEncoder in worker threads or an async Cohere client."""

    def __init__(
        self,
        *,
        enabled: bool,
        provider: RerankerProvider,
        model_name: str,
        max_length: int = 1024,
        batch_size: int = 16,
        concurrency: int = 1,
        cross_encoder: CrossEncoderModel | None = None,
        cohere_client: CohereClient | None = None,
    ) -> None:
        """Validate backend resources and bound simultaneous inference calls."""
        if provider not in {"cross_encoder", "cohere"}:
            raise ValueError("provider must be cross_encoder or cohere")
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or concurrency not in {1, 2}
        ):
            raise ValueError("concurrency must be 1 or 2")
        if enabled and provider == "cross_encoder" and cross_encoder is None:
            raise ValueError("an enabled CrossEncoder reranker requires a loaded model")
        if enabled and provider == "cohere" and cohere_client is None:
            raise ValueError("an enabled Cohere reranker requires a client")
        self.enabled = enabled
        self.provider = provider
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._cross_encoder = cross_encoder
        self._cohere_client = cohere_client
        self._semaphore = asyncio.Semaphore(concurrency)

    @classmethod
    async def from_settings(cls, settings: Settings) -> Reranker:
        """Load configured model weights once, without blocking the lifespan loop."""
        common = {
            "enabled": settings.RERANKER_ENABLED,
            "provider": settings.RERANKER_PROVIDER,
            "model_name": (
                settings.COHERE_RERANKER_MODEL
                if settings.RERANKER_PROVIDER == "cohere"
                else settings.RERANKER_MODEL
            ),
            "max_length": settings.RERANKER_MAX_LENGTH,
            "batch_size": settings.RERANKER_BATCH_SIZE,
            "concurrency": settings.RERANKER_CONCURRENCY,
        }
        if not settings.RERANKER_ENABLED:
            return cls(**common)  # type: ignore[arg-type]

        if settings.RERANKER_PROVIDER == "cross_encoder":
            try:
                model = await asyncio.to_thread(
                    _load_cross_encoder,
                    settings.RERANKER_MODEL,
                    settings.RERANKER_MAX_LENGTH,
                    settings.RERANKER_DEVICE,
                    settings.MODEL_CACHE_DIR,
                )
            except Exception as exc:
                LOGGER.error(
                    "CrossEncoder load failed for model=%s error_type=%s",
                    settings.RERANKER_MODEL,
                    type(exc).__name__,
                )
                raise RerankerError("Configured local reranker could not be loaded") from exc
            return cls(**common, cross_encoder=model)  # type: ignore[arg-type]

        try:
            cohere = import_module("cohere")
            api_key = (
                settings.COHERE_API_KEY.get_secret_value()
                if settings.COHERE_API_KEY is not None
                else ""
            )
            client: CohereClient = cohere.AsyncClientV2(api_key=api_key)
        except Exception as exc:
            LOGGER.error("Cohere client initialization failed (error_type=%s)", type(exc).__name__)
            raise RerankerError("Configured Cohere reranker could not be initialized") from exc
        return cls(**common, cohere_client=client)  # type: ignore[arg-type]

    def require_enabled(self) -> None:
        """Reject explicit rerank mode rather than silently falling back."""
        if not self.enabled:
            raise RerankerDisabledError("hybrid_rerank mode is disabled by configuration")

    async def rerank(
        self,
        query: str,
        candidates: Sequence[DenseSearchHit],
    ) -> list[RerankedCandidate]:
        """Score candidates and stable-sort by descending probability score."""
        self.require_enabled()
        if not query.strip():
            raise ValueError("query must not be empty")
        if not candidates:
            return []
        documents = [_candidate_document(candidate) for candidate in candidates]
        async with self._semaphore:
            try:
                if self.provider == "cross_encoder":
                    if self._cross_encoder is None:
                        raise RerankerError("CrossEncoder model is not available")
                    sentences = [(query, document) for document in documents]
                    raw_predictions = await asyncio.to_thread(
                        self._cross_encoder.predict,
                        sentences,
                        batch_size=self.batch_size,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                    scores = _prediction_scores(raw_predictions, len(candidates))
                else:
                    if self._cohere_client is None:
                        raise RerankerError("Cohere client is not available")
                    response = await self._cohere_client.rerank(
                        model=self.model_name,
                        query=query,
                        documents=documents,
                        top_n=len(candidates),
                        max_tokens_per_doc=self.max_length,
                    )
                    scores = _cohere_scores(response, len(candidates))
            except RerankerError:
                raise
            except Exception as exc:
                LOGGER.error(
                    "Reranker inference failed provider=%s error_type=%s",
                    self.provider,
                    type(exc).__name__,
                )
                raise RerankerError("Reranker inference failed") from exc

        reranked = [
            RerankedCandidate(hit=candidate, raw_score=score, probability_score=score)
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        reranked = [
            item
            for _index, item in sorted(
                enumerate(reranked), key=lambda pair: (-pair[1].probability_score, pair[0])
            )
        ]
        return reranked

    async def aclose(self) -> None:
        """Close the optional remote Cohere client during application shutdown."""
        if self._cohere_client is None:
            return
        close = getattr(self._cohere_client, "aclose", None)
        if not callable(close):
            close = getattr(self._cohere_client, "close", None)
        if callable(close):
            result = close()
        else:
            exit_method = getattr(self._cohere_client, "__aexit__", None)
            if not callable(exit_method):
                return
            result = exit_method(None, None, None)
        if inspect.isawaitable(result):
            await result


def _load_cross_encoder(
    model_name: str,
    max_length: int,
    device: str,
    cache_dir: Path,
) -> CrossEncoderModel:
    """Construct one pinned CrossEncoder with truncation and remote code disabled."""
    from sentence_transformers import CrossEncoder

    model = cast(
        CrossEncoderModel,
        CrossEncoder(
            model_name,
            max_length=max_length,
            device=device,
            cache_dir=str(cache_dir),
            trust_remote_code=False,
        ),
    )
    activation = getattr(model, "default_activation_function", None)
    if type(activation).__name__ != "Sigmoid" or not type(activation).__module__.startswith(
        "torch.nn"
    ):
        raise RerankerError(
            "CrossEncoder API must expose its sigmoid activation; no extra sigmoid is applied"
        )
    probe = model.predict(
        [("reranker output-scale probe", "probe candidate")],
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    _prediction_scores(probe, 1)
    return model


def _candidate_document(hit: DenseSearchHit) -> str:
    """Build the same compact path/symbol-prefixed text indexed for this chunk."""
    if hit.text is None or not hit.text.strip():
        raise RerankerError(f"candidate {hit.point_id!r} has no text for reranking")
    return f"{hit.header}\n{hit.text}" if hit.header else hit.text


def _prediction_scores(value: object, expected_count: int) -> list[float]:
    """Flatten supported CrossEncoder arrays without applying another activation."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Real) and not isinstance(value, bool):
        values: list[object] = [value]
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        values = list(value)
        flattened: list[object] = []
        for row in values:
            if isinstance(row, Sequence) and not isinstance(row, str | bytes):
                row_values = list(row)
                if len(row_values) != 1:
                    raise RerankerError("CrossEncoder must return one score per candidate")
                flattened.append(row_values[0])
            else:
                flattened.append(row)
        values = flattened
    else:
        raise RerankerError("CrossEncoder returned an unsupported prediction shape")
    if len(values) != expected_count:
        raise RerankerError("CrossEncoder returned an unexpected prediction count")
    return [_validated_probability(value, "CrossEncoder") for value in values]


def _cohere_scores(response: CohereResponse, expected_count: int) -> list[float]:
    """Restore Cohere's response order to candidate order while validating indices."""
    try:
        results = response.results
    except (AttributeError, TypeError) as exc:
        raise RerankerError("Cohere returned an invalid response shape") from exc
    if len(results) != expected_count:
        raise RerankerError("Cohere returned an unexpected result count")
    scores: list[float | None] = [None] * expected_count
    for result in results:
        index = result.index
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < expected_count:
            raise RerankerError("Cohere returned an invalid candidate index")
        if scores[index] is not None:
            raise RerankerError("Cohere returned a duplicate candidate index")
        scores[index] = _validated_probability(result.relevance_score, "Cohere")
    if any(score is None for score in scores):
        raise RerankerError("Cohere did not return every candidate")
    return [score for score in scores if score is not None]


def _validated_probability(value: object, provider: str) -> float:
    """Accept only finite probability-scale scores returned by the provider API."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RerankerError(f"{provider} returned a non-numeric score")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise RerankerError(f"{provider} returned a score outside the probability range")
    return score
