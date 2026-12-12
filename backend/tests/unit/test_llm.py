"""OpenAI-compatible stream setup, usage, retry, and cleanup tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal

import pytest

from app.clients import llm as llm_module
from app.clients.llm import ChatMessage, LLMTokenUsage, OpenAICompatibleClient
from app.core.config import Settings
from app.core.errors import LLMClientError


@dataclass(frozen=True, slots=True)
class FakeDelta:
    content: str | None


@dataclass(frozen=True, slots=True)
class FakeChoice:
    delta: FakeDelta


@dataclass(frozen=True, slots=True)
class FakeChunk:
    choices: Sequence[FakeChoice]
    usage: object | None = None


class FakeUpstream:
    def __init__(
        self,
        chunks: Sequence[FakeChunk],
        *,
        block_after_chunks: bool = False,
        failure: Exception | None = None,
        fail_close: bool = False,
    ) -> None:
        self.chunks = tuple(chunks)
        self.block_after_chunks = block_after_chunks
        self.failure = failure
        self.fail_close = fail_close
        self.closed = False
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()

    def __aiter__(self) -> AsyncIterator[FakeChunk]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[FakeChunk]:
        for chunk in self.chunks:
            await asyncio.sleep(0)
            yield chunk
        if self.failure is not None:
            raise self.failure
        if self.block_after_chunks:
            self.waiting.set()
            await self.release.wait()

    async def aclose(self) -> None:
        self.closed = True
        self.release.set()
        if self.fail_close:
            raise RuntimeError("fake upstream close failure")


class FakeCompletions:
    def __init__(self, results: Sequence[FakeUpstream | Exception]) -> None:
        self.results = list(results)
        self.calls: list[dict[str, object]] = []

    async def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        stream: Literal[True],
        stream_options: dict[str, bool],
    ) -> FakeUpstream:
        self.calls.append(
            {
                "model": model,
                "messages": tuple(messages),
                "stream": stream,
                "stream_options": dict(stream_options),
            }
        )
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeSDKClient:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = type("FakeChat", (), {"completions": completions})()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _client(completions: FakeCompletions, *, retries: int = 0) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        FakeSDKClient(completions),
        model="fake-model",
        timeout_seconds=3.0,
        connect_retries=retries,
    )


@pytest.mark.asyncio
async def test_client_uses_configured_timeout_and_disables_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        DATABASE_URL="postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
        REDIS_URL="redis://localhost:6379/0",
        QDRANT_URL="http://localhost:6333",
        LLM_BASE_URL="http://ollama:11434/v1",
        LLM_MODEL="local-test-model",
        LLM_TIMEOUT_SECONDS=17.5,
        LLM_CONNECT_RETRIES=2,
    )
    sdk_client = FakeSDKClient(FakeCompletions([]))
    arguments: dict[str, object] = {}

    def create_client(**kwargs: object) -> FakeSDKClient:
        arguments.update(kwargs)
        return sdk_client

    monkeypatch.setattr(llm_module, "AsyncOpenAI", create_client)

    client = OpenAICompatibleClient.from_settings(settings)
    await client.aclose()

    assert arguments["base_url"] == "http://ollama:11434/v1"
    assert arguments["timeout"] == 17.5
    assert arguments["max_retries"] == 0
    assert client.connect_retries == 2
    assert sdk_client.closed


@pytest.mark.asyncio
async def test_client_retries_connection_errors_only_while_opening_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeConnectionError(Exception):
        pass

    monkeypatch.setattr(llm_module, "APIConnectionError", FakeConnectionError)
    upstream = FakeUpstream(
        [
            FakeChunk((FakeChoice(FakeDelta("answer")),)),
            FakeChunk((), usage={"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}),
        ]
    )
    completions = FakeCompletions([FakeConnectionError("initial connection failed"), upstream])
    client = _client(completions, retries=1)

    stream = client.stream([{"role": "user", "content": "question"}])
    answer = [delta async for delta in stream]

    assert answer == ["answer"]
    assert len(completions.calls) == 2
    assert completions.calls[1]["stream_options"] == {"include_usage": True}
    assert stream.usage == LLMTokenUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10)
    assert upstream.closed


@pytest.mark.asyncio
async def test_non_connection_setup_failure_is_not_retried() -> None:
    completions = FakeCompletions([ValueError("invalid model"), FakeUpstream([])])
    stream = _client(completions, retries=2).stream([{"role": "user", "content": "question"}])

    with pytest.raises(LLMClientError, match="could not be started"):
        async for _delta in stream:
            pass

    assert len(completions.calls) == 1


@pytest.mark.asyncio
async def test_streaming_connection_failure_is_not_retried() -> None:
    failure = ConnectionError("stream interrupted")
    upstream = FakeUpstream([FakeChunk((FakeChoice(FakeDelta("partial")),))], failure=failure)
    completions = FakeCompletions([upstream, FakeUpstream([])])
    stream = _client(completions, retries=2).stream([{"role": "user", "content": "question"}])

    received: list[str] = []
    with pytest.raises(LLMClientError, match="after the response started"):
        async for delta in stream:
            received.append(delta)

    assert received == ["partial"]
    assert len(completions.calls) == 1
    assert upstream.closed


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_swallow_stream_cancellation() -> None:
    upstream = FakeUpstream(
        [],
        block_after_chunks=True,
        fail_close=True,
    )
    completions = FakeCompletions([upstream])
    stream = _client(completions).stream([{"role": "user", "content": "question"}])

    async def consume() -> None:
        async for _delta in stream:
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(upstream.waiting.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert upstream.closed


@pytest.mark.asyncio
async def test_cancellation_closes_the_open_upstream_stream() -> None:
    upstream = FakeUpstream(
        [FakeChunk((FakeChoice(FakeDelta("partial")),))],
        block_after_chunks=True,
    )
    completions = FakeCompletions([upstream])
    stream = _client(completions).stream([{"role": "user", "content": "question"}])

    async def consume() -> None:
        async for _delta in stream:
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(upstream.waiting.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert upstream.closed
