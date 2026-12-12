"""Deterministic fakes shared by backend unit tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

from app.clients.llm import ChatMessage, LLMTokenUsage
from app.db.registry import RepoRecord


class FakeLLMStream:
    """Scripted async text deltas with observable and cancellation-safe closure."""

    def __init__(
        self,
        chunks: Sequence[str],
        *,
        usage: LLMTokenUsage | None = None,
        block_after_chunks: bool = False,
        failure: Exception | None = None,
    ) -> None:
        if any(not isinstance(chunk, str) for chunk in chunks):
            raise TypeError("FakeLLM chunks must all be strings")
        self._chunks = tuple(chunks)
        self._block_after_chunks = block_after_chunks
        self._failure = failure
        self._index = 0
        self._release = asyncio.Event()
        self.waiting = asyncio.Event()
        self.closed_event = asyncio.Event()
        self.usage = usage
        self.closed = False
        self.aclose_calls = 0

    def __aiter__(self) -> AsyncIterator[str]:
        """Return this scripted stream as its own async iterator."""
        return self

    async def __anext__(self) -> str:
        """Yield one scripted delta, then optionally wait until cancelled or closed."""
        if self.closed:
            raise StopAsyncIteration
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            await asyncio.sleep(0)
            return chunk
        if self._failure is not None:
            failure = self._failure
            self._failure = None
            raise failure
        if self._block_after_chunks:
            self.waiting.set()
            await self._release.wait()
            if self.closed:
                raise StopAsyncIteration
        raise StopAsyncIteration

    async def aclose(self) -> None:
        """Record explicit cleanup and release any blocked scripted iterator."""
        self.aclose_calls += 1
        self.closed = True
        self._release.set()
        self.closed_event.set()


class FakeLLM:
    """Scripted model fake supporting arbitrary provider chunk boundaries."""

    def __init__(
        self,
        chunks: Sequence[str],
        *,
        usage: LLMTokenUsage | None = None,
        block_after_chunks: bool = False,
        failure: Exception | None = None,
    ) -> None:
        if any(not isinstance(chunk, str) for chunk in chunks):
            raise TypeError("FakeLLM chunks must all be strings")
        self.chunks = tuple(chunks)
        self.usage = usage
        self.block_after_chunks = block_after_chunks
        self.failure = failure
        self.messages: tuple[ChatMessage, ...] | None = None
        self.streams: list[FakeLLMStream] = []

    def stream(self, messages: Sequence[ChatMessage]) -> FakeLLMStream:
        """Record the complete prompt and open a fresh scripted stream."""
        self.messages = tuple(dict(message) for message in messages)
        stream = FakeLLMStream(
            self.chunks,
            usage=self.usage,
            block_after_chunks=self.block_after_chunks,
            failure=self.failure,
        )
        self.streams.append(stream)
        return stream


class FakeRepoRegistry:
    """In-memory implementation of the Phase 1 repository-registry interface."""

    def __init__(self, records: Sequence[RepoRecord] = ()) -> None:
        self.records = {record.repo_id: record for record in records}
        self.get_calls: list[str] = []

    async def get(self, repo_id: str) -> RepoRecord | None:
        self.get_calls.append(repo_id)
        return self.records.get(repo_id)

    async def upsert(self, record: RepoRecord) -> None:
        self.records[record.repo_id] = record

    async def set_indexed(
        self,
        repo_id: str,
        sha: str,
        embed_model: str,
        chunker_version: str,
    ) -> None:
        previous = self.records[repo_id]
        self.records[repo_id] = RepoRecord(
            repo_id=previous.repo_id,
            canonical_url=previous.canonical_url,
            owner=previous.owner,
            name=previous.name,
            last_indexed_sha=sha,
            embed_model=embed_model,
            chunker_version=chunker_version,
        )

    async def list(self) -> list[RepoRecord]:
        return sorted(self.records.values(), key=lambda record: record.canonical_url)

    async def delete(self, repo_id: str) -> bool:
        return self.records.pop(repo_id, None) is not None


class FakeQueryLogger:
    """Capture terminal/partial query logging requests without external services."""

    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    async def record_completed(
        self,
        *,
        query_id: str,
        request_id: str,
        repo_id: str,
        query: str,
        mode: str,
        commit_sha: str,
        outcome: str,
        stage: str,
        emitted_characters: int,
        duration_ms: float,
        cache_hit: bool,
    ) -> None:
        self.records.append(
            {
                "query_id": query_id,
                "request_id": request_id,
                "repo_id": repo_id,
                "query": query,
                "mode": mode,
                "commit_sha": commit_sha,
                "outcome": outcome,
                "stage": stage,
                "emitted_characters": emitted_characters,
                "duration_ms": duration_ms,
                "cache_hit": cache_hit,
            }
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
        self.records.append(
            {
                "query_id": query_id,
                "request_id": request_id,
                "repo_id": repo_id,
                "query": query,
                "mode": mode,
                "commit_sha": commit_sha,
                "outcome": "partial",
                "stage": stage,
                "emitted_characters": emitted_characters,
            }
        )
