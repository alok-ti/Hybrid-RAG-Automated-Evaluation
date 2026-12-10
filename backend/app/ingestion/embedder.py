"""Async local Sentence-Transformers embeddings with strict token checks."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from app.core.config import Settings
from app.core.errors import EmbeddingError
from app.core.logging import get_logger
from app.ingestion.chunker.models import Chunk, TokenCounter

logger = get_logger(__name__)
_MODEL_SLUG_RE = re.compile(r"[^a-z0-9]+")


class Embedder:
    """Load one local model and reuse it for documents and queries."""

    def __init__(
        self,
        *,
        model_name: str,
        expected_dimension: int,
        query_prefix: str,
        batch_size: int,
        device: str,
        model: Any,
    ) -> None:
        if expected_dimension <= 0 or batch_size <= 0:
            raise ValueError("embedding dimension and batch size must be positive")
        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.device = device
        self._model = model
        max_length = getattr(model, "max_seq_length", None)
        if not isinstance(max_length, int) or max_length <= 0:
            raise EmbeddingError("Embedding model does not expose a valid maximum sequence length")
        self.max_seq_length = max_length
        if not hasattr(model, "tokenizer") or not hasattr(model.tokenizer, "encode"):
            raise EmbeddingError("Embedding model does not expose its tokenizer")

    @classmethod
    async def from_settings(cls, settings: Settings) -> Embedder:
        """Load model weights once outside the event loop using configured values."""
        try:
            model = await asyncio.to_thread(
                _load_sentence_transformer,
                settings.EMBEDDING_MODEL,
                settings.MODEL_CACHE_DIR,
                settings.EMBEDDING_DEVICE,
            )
        except Exception as exc:
            logger.exception(
                "embedding_model_load_failed",
                model_name=settings.EMBEDDING_MODEL,
                stage="model_load",
                error_type=type(exc).__name__,
            )
            raise EmbeddingError("Local embedding model could not be loaded") from exc
        return cls(
            model_name=settings.EMBEDDING_MODEL,
            expected_dimension=settings.EMBEDDING_DIM,
            query_prefix=settings.EMBEDDING_QUERY_PREFIX,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            device=settings.EMBEDDING_DEVICE,
            model=model,
        )

    @property
    def model_slug(self) -> str:
        """Return a stable, collection-safe slug derived from the model name."""
        base_name = self.model_name.rstrip("/").split("/")[-1].casefold()
        slug = _MODEL_SLUG_RE.sub("_", base_name).strip("_")
        if not slug:
            raise EmbeddingError("Embedding model name cannot produce a collection slug")
        return slug

    @property
    def token_counter(self) -> TokenCounter:
        """Expose the exact model tokenizer and max sequence length to chunkers."""
        tokenizer = self._model.tokenizer
        return TokenCounter(
            encode=lambda text: tokenizer.encode(text, add_special_tokens=True),
            max_sequence_length=self.max_seq_length,
        )

    async def embed_documents(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        """Embed header plus raw chunk text without a query instruction prefix."""
        inputs = [f"{chunk.header}\n{chunk.text}" for chunk in chunks]
        repo_id = chunks[0].repo_id if chunks else "-"
        await asyncio.to_thread(
            self._validate_inputs, inputs, repo_id=repo_id, stage="embed_documents"
        )
        if not inputs:
            return []
        return await self._encode(inputs, repo_id=repo_id, stage="embed_documents")

    async def embed_query(self, text: str, *, repo_id: str = "-") -> list[float]:
        """Embed one query with the configured BGE query-only instruction."""
        query = f"{self.query_prefix}{text}"
        await asyncio.to_thread(
            self._validate_inputs, [query], repo_id=repo_id, stage="embed_query"
        )
        vectors = await self._encode([query], repo_id=repo_id, stage="embed_query")
        return vectors[0]

    def _validate_inputs(self, inputs: Sequence[str], *, repo_id: str, stage: str) -> None:
        for input_text in inputs:
            count = self.token_counter.count(input_text)
            if count > self.max_seq_length:
                logger.error(
                    "embedding_input_exceeds_model_limit",
                    repo_id=repo_id,
                    stage=stage,
                    token_count=count,
                    token_limit=self.max_seq_length,
                )
                raise EmbeddingError(
                    "Embedding input exceeds the model sequence limit; truncation refused"
                )

    async def _encode(self, inputs: list[str], *, repo_id: str, stage: str) -> list[list[float]]:
        try:
            raw_vectors = await asyncio.to_thread(self._encode_sync, inputs)
            vectors = await asyncio.to_thread(_normalize_vectors, raw_vectors)
        except EmbeddingError:
            raise
        except Exception as exc:
            logger.exception(
                "embedding_model_call_failed",
                repo_id=repo_id,
                stage=stage,
                error_type=type(exc).__name__,
            )
            raise EmbeddingError("Local embedding model failed") from exc

        if len(vectors) != len(inputs):
            logger.error(
                "embedding_batch_size_mismatch",
                repo_id=repo_id,
                stage=stage,
                expected=len(inputs),
                actual=len(vectors),
            )
            raise EmbeddingError("Embedding model returned an unexpected batch size")
        for vector in vectors:
            if len(vector) != self.expected_dimension:
                logger.error(
                    "embedding_dimension_mismatch",
                    repo_id=repo_id,
                    stage=stage,
                    expected=self.expected_dimension,
                    actual=len(vector),
                )
                raise EmbeddingError("Embedding dimension does not match EMBEDDING_DIM")
        return vectors

    def _encode_sync(self, inputs: list[str]) -> Sequence[Sequence[float]]:
        encoded = self._model.encode(
            inputs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if not isinstance(encoded, list):
            raise EmbeddingError("Embedding model returned an unsupported array type")
        if encoded and isinstance(encoded[0], int | float):
            return [cast(list[float], encoded)]
        return cast(list[list[float]], encoded)


def _load_sentence_transformer(model_name: str, cache_dir: Path, device: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_name_or_path=model_name,
        device=device,
        cache_folder=str(cache_dir),
        trust_remote_code=False,
    )


def _normalize_vectors(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    normalized: list[list[float]] = []
    for vector in vectors:
        values = [float(value) for value in vector]
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0.0 or not math.isfinite(norm):
            raise EmbeddingError("Embedding model returned a zero or non-finite vector")
        normalized.append([value / norm for value in values])
    return normalized
