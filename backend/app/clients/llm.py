"""Async OpenAI-compatible chat streaming with connection-only retries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, cast

from openai import APIConnectionError, AsyncOpenAI

from app.core.errors import LLMClientError
from app.core.logging import get_logger

if TYPE_CHECKING:
    from app.core.config import Settings

LOGGER = get_logger(__name__)


class ChatMessage(TypedDict):
    """One text-only OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMTokenUsage:
    """Token usage reported by the upstream chat-completion stream."""

    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None

    def as_payload(self) -> dict[str, int | None]:
        """Serialize usage without inventing values the provider omitted."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class LLMStream(Protocol):
    """One asynchronously consumed answer stream with explicit cleanup."""

    usage: LLMTokenUsage | None

    def __aiter__(self) -> AsyncIterator[str]:
        """Yield plain text deltas from the provider."""
        raise NotImplementedError

    async def aclose(self) -> None:
        """Close any opened upstream streaming response."""
        raise NotImplementedError


class _Delta(Protocol):
    content: str | None


class _Choice(Protocol):
    delta: _Delta


class _Chunk(Protocol):
    choices: Sequence[_Choice]
    usage: object | None


class _UpstreamStream(Protocol):
    def __aiter__(self) -> AsyncIterator[_Chunk]:
        """Iterate provider response chunks."""
        raise NotImplementedError

    async def aclose(self) -> None:
        """Close the provider response and release its connection."""
        raise NotImplementedError


class _Completions(Protocol):
    def create(
        self,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        stream: Literal[True],
        stream_options: dict[str, bool],
    ) -> Any:
        """Open a streamed chat-completion response."""
        raise NotImplementedError


class _Chat(Protocol):
    completions: _Completions


class _OpenAIClient(Protocol):
    chat: _Chat

    async def close(self) -> None:
        """Close the SDK-owned HTTP client."""
        raise NotImplementedError


class OpenAIStreamSession:
    """Lazy stream wrapper that retries only while creating the upstream stream."""

    def __init__(
        self,
        client: _OpenAIClient,
        *,
        model: str,
        messages: Sequence[ChatMessage],
        connect_retries: int,
        retry_backoff_seconds: float = 0.05,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if isinstance(connect_retries, bool) or not isinstance(connect_retries, int):
            raise ValueError("connect_retries must be an integer")
        if not 0 <= connect_retries <= 3:
            raise ValueError("connect_retries must be between 0 and 3")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must not be negative")
        self._client = client
        self._model = model
        self._messages = tuple(cast(ChatMessage, dict(message)) for message in messages)
        self._connect_retries = connect_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._upstream: _UpstreamStream | None = None
        self._started = False
        self._closed = False
        self.usage: LLMTokenUsage | None = None

    def __aiter__(self) -> AsyncIterator[str]:
        """Return a single-use asynchronous text iterator."""
        if self._started:
            raise RuntimeError("LLM stream sessions can only be iterated once")
        if self._closed:
            raise RuntimeError("LLM stream session is already closed")
        self._started = True
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[str]:
        cancellation_received = False
        try:
            self._upstream = await self._open_upstream()
            async for chunk in self._upstream:
                if chunk.usage is not None:
                    self.usage = _parse_usage(chunk.usage)
                for choice in chunk.choices:
                    text = choice.delta.content
                    if text:
                        yield text
        except asyncio.CancelledError:
            cancellation_received = True
            raise
        except LLMClientError:
            raise
        except Exception as exc:
            LOGGER.error("llm_stream_failed", error_type=type(exc).__name__)
            raise LLMClientError("LLM stream failed after the response started") from exc
        finally:
            try:
                await self.aclose()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.exception("llm_stream_cleanup_failed", error_type=type(exc).__name__)
                if not cancellation_received:
                    raise LLMClientError("LLM stream cleanup failed") from exc

    async def _open_upstream(self) -> _UpstreamStream:
        """Open a stream, retrying only APIConnectionError during setup."""
        for attempt in range(self._connect_retries + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=self._messages,
                    stream=True,
                    stream_options={"include_usage": True},
                )
            except APIConnectionError as exc:
                if attempt < self._connect_retries:
                    LOGGER.warning(
                        "llm_connection_setup_retry",
                        model=self._model,
                        attempt=attempt + 1,
                        error_type=type(exc).__name__,
                    )
                    await asyncio.sleep(self._retry_backoff_seconds * (2**attempt))
                    continue
                LOGGER.error(
                    "llm_connection_setup_failed",
                    model=self._model,
                    attempts=attempt + 1,
                    error_type=type(exc).__name__,
                )
                raise LLMClientError("LLM connection could not be established") from exc
            except Exception as exc:
                LOGGER.error(
                    "llm_stream_setup_failed",
                    model=self._model,
                    error_type=type(exc).__name__,
                )
                raise LLMClientError("LLM stream could not be started") from exc
            return cast(_UpstreamStream, response)
        raise LLMClientError("LLM connection could not be established")

    async def aclose(self) -> None:
        """Close an opened provider stream at most once."""
        if self._closed:
            return
        self._closed = True
        if self._upstream is not None:
            await self._upstream.aclose()


class OpenAICompatibleClient:
    """One lifespan-owned OpenAI-compatible async client."""

    def __init__(
        self,
        client: object,
        *,
        model: str,
        timeout_seconds: float,
        connect_retries: int,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if isinstance(connect_retries, bool) or not isinstance(connect_retries, int):
            raise ValueError("connect_retries must be an integer")
        if not 0 <= connect_retries <= 3:
            raise ValueError("connect_retries must be between 0 and 3")
        self._client = cast(_OpenAIClient, client)
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.connect_retries = connect_retries
        self._closed = False

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAICompatibleClient:
        """Construct the pinned SDK client without making a network request."""
        configured_key = settings.LLM_API_KEY.get_secret_value()
        client = AsyncOpenAI(
            api_key=configured_key or "local-no-key-required",
            base_url=settings.LLM_BASE_URL,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            max_retries=0,
        )
        return cls(
            client,
            model=settings.LLM_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            connect_retries=settings.LLM_CONNECT_RETRIES,
        )

    def stream(self, messages: Sequence[ChatMessage]) -> OpenAIStreamSession:
        """Create a lazy text stream; connection retries stop once iteration starts."""
        if self._closed:
            raise LLMClientError("LLM client is closed")
        if not messages:
            raise ValueError("messages must not be empty")
        for message in messages:
            if message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError("messages contain an unsupported role")
            if not isinstance(message.get("content"), str):
                raise ValueError("messages must contain text content")
        return OpenAIStreamSession(
            self._client,
            model=self.model,
            messages=messages,
            connect_retries=self.connect_retries,
        )

    async def aclose(self) -> None:
        """Close the SDK-owned HTTP client during application shutdown."""
        if self._closed:
            return
        self._closed = True
        await self._client.close()


def _parse_usage(value: object) -> LLMTokenUsage | None:
    """Read usage fields from OpenAI models or OpenAI-compatible mapping chunks."""
    if isinstance(value, Mapping):
        raw_prompt = value.get("prompt_tokens")
        raw_completion = value.get("completion_tokens")
        raw_total = value.get("total_tokens")
    else:
        raw_prompt = getattr(value, "prompt_tokens", None)
        raw_completion = getattr(value, "completion_tokens", None)
        raw_total = getattr(value, "total_tokens", None)
    parsed = tuple(_optional_token_count(item) for item in (raw_prompt, raw_completion, raw_total))
    if all(item is None for item in parsed):
        return None
    return LLMTokenUsage(
        prompt_tokens=parsed[0],
        completion_tokens=parsed[1],
        total_tokens=parsed[2],
    )


def _optional_token_count(value: object) -> int | None:
    """Accept only non-negative integer usage values."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value
