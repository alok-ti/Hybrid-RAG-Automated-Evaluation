"""Typed metadata shared by the semantic answer cache and RAG service."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.enums import RetrievalMode

CACHE_TAG_DIMENSIONS = (
    "repo_id",
    "commit_sha",
    "retrieval_mode",
    "prompt_version",
    "embedding_model",
    "embedding_dimension",
    "llm_model",
    "reranker_provider",
    "reranker_model",
    "code_language",
)


@dataclass(frozen=True, slots=True)
class CacheDimensions:
    """All C8 isolation dimensions that must match for a semantic cache hit."""

    repo_id: str
    commit_sha: str
    mode: RetrievalMode
    prompt_version: str
    embedding_model: str
    embedding_dimension: int
    llm_model: str
    reranker_provider: str
    reranker_model: str
    code_language: str

    def __post_init__(self) -> None:
        """Reject incomplete tag values before they reach RedisVL filters."""
        for field_name in (
            "repo_id",
            "commit_sha",
            "prompt_version",
            "embedding_model",
            "llm_model",
            "reranker_provider",
            "reranker_model",
            "code_language",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{field_name} must be a non-empty trimmed string")
        if (
            isinstance(self.embedding_dimension, bool)
            or not isinstance(self.embedding_dimension, int)
            or self.embedding_dimension < 1
        ):
            raise ValueError("embedding_dimension must be a positive integer")
        if not isinstance(self.mode, RetrievalMode):
            raise ValueError("mode must be a RetrievalMode")

    def tag_values(self) -> dict[str, str]:
        """Return stable string values for every C8 Redis tag dimension."""
        values = {
            "repo_id": self.repo_id,
            "commit_sha": self.commit_sha,
            "retrieval_mode": self.mode.value,
            "prompt_version": self.prompt_version,
            "embedding_model": self.embedding_model,
            "embedding_dimension": str(self.embedding_dimension),
            "llm_model": self.llm_model,
            "reranker_provider": self.reranker_provider,
            "reranker_model": self.reranker_model,
            "code_language": self.code_language,
        }
        if tuple(values) != CACHE_TAG_DIMENSIONS:
            raise RuntimeError("cache tag dimensions do not match the C8 schema")
        return values


@dataclass(frozen=True, slots=True)
class CachedAnswer:
    """A completed answer that passed citation, grounding, and cacheability checks."""

    answer: str
    citations: tuple[dict[str, object], ...]
    usage: dict[str, int | None] | None
    grounded: bool
    standalone: bool
    refused: bool

    def __post_init__(self) -> None:
        """Validate answer payload shape before storage or cache-hit serialization."""
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise ValueError("cached answer must contain non-empty text")
        if not isinstance(self.citations, tuple) or not self.citations:
            raise ValueError("cached answer must contain at least one citation")
        if any(not isinstance(citation, dict) for citation in self.citations):
            raise ValueError("cached citations must be objects")
        if any(
            not isinstance(flag, bool) for flag in (self.grounded, self.standalone, self.refused)
        ):
            raise ValueError("cached answer state flags must be booleans")
        if not self.grounded or not self.standalone or self.refused:
            raise ValueError("only grounded, standalone, non-refused answers may be cached")
        if self.usage is not None and not isinstance(self.usage, dict):
            raise ValueError("cached usage must be an object or null")

    def payload(self) -> dict[str, object]:
        """Return the serializable record fields stored with the vector."""
        return {
            "answer": self.answer,
            "citations": [dict(citation) for citation in self.citations],
            "usage": None if self.usage is None else dict(self.usage),
            "grounded": self.grounded,
            "standalone": self.standalone,
            "refused": self.refused,
        }
