"""Async HTTPX SSE load-test client parses streams without retaining answer text."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import httpx

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "query_load_test.py"
_SPEC = importlib.util.spec_from_file_location("query_load_test", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_run_one = _MODULE._run_one


class FakeSSEStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"event: meta\ndata: {}\n\n"
        await asyncio.sleep(0)
        yield b'event: token\ndata: {"t":"private answer text"}\n\n'
        yield b'event: done\ndata: {"refused":false}\n\n'


async def _ok_response(request: httpx.Request) -> httpx.Response:
    assert request.method == "POST"
    assert request.headers["accept"] == "text/event-stream"
    return httpx.Response(200, stream=FakeSSEStream())


def test_async_load_client_consumes_sse_and_does_not_store_answer_text() -> None:
    async def exercise() -> dict[str, object]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_response)) as client:
            return await _run_one(
                client,
                asyncio.Semaphore(1),
                url="http://test/query",
                payload={"repo_id": "repo", "query": "query", "mode": "dense"},
                api_key="secret-api-key",
            )

    result = asyncio.run(exercise())

    assert result["status_code"] == 200
    assert result["terminal_event"] == "done"
    assert result["ok"] is True
    assert "private answer text" not in repr(result)
    assert "secret-api-key" not in repr(result)
