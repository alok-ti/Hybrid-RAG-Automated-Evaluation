"""Validated POST /query request schemas."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.enums import RetrievalMode

MAX_HISTORY_CHARACTERS = 16_000


class QueryHistoryTurn(BaseModel):
    """One bounded user/assistant turn supplied for optional condensation."""

    model_config = ConfigDict(extra="forbid")

    user: str = Field(min_length=1, max_length=4000)
    assistant: str = Field(min_length=1, max_length=4000)

    @field_validator("user", "assistant", mode="before")
    @classmethod
    def _strip_message(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class QueryRequest(BaseModel):
    """One tenant-scoped grounded-answer request."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str
    query: str = Field(min_length=1, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int | None = Field(default=None, ge=1)
    use_cache: bool = True
    history: list[QueryHistoryTurn] | None = Field(default=None, max_length=6)

    @field_validator("repo_id", mode="before")
    @classmethod
    def _canonical_repo_id(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        try:
            return str(UUID(value))
        except ValueError as exc:
            raise ValueError("repo_id must be a UUID") from exc

    @field_validator("query", mode="before")
    @classmethod
    def _strip_query(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("top_k", mode="before")
    @classmethod
    def _reject_boolean_top_k(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("top_k must be an integer")
        return value

    @model_validator(mode="after")
    def _limit_total_history(self) -> QueryRequest:
        if self.history is not None:
            character_count = sum(len(turn.user) + len(turn.assistant) for turn in self.history)
            if character_count > MAX_HISTORY_CHARACTERS:
                raise ValueError(
                    f"history must not exceed {MAX_HISTORY_CHARACTERS} characters in total"
                )
        return self

    def history_pairs(self) -> list[tuple[str, str]] | None:
        """Convert validated history turns to the retrieval-pipeline contract."""
        if self.history is None:
            return None
        return [(turn.user, turn.assistant) for turn in self.history]
