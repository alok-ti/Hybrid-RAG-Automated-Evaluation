"""Fake-transport tests for the optional OpenAI-compatible history condensor."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.errors import QueryRewriteError
from app.retrieval.query_rewriter import OpenAIHistoryCondensor


@pytest.mark.asyncio
async def test_condensor_sends_bounded_history_to_fake_llm_and_cleans_response() -> None:
    requests: list[httpx.Request] = []

    async def fake_llm(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  Find getUserById\n in Python  "}}]},
        )

    client = httpx.AsyncClient(
        base_url="https://llm.example/v1/",
        transport=httpx.MockTransport(fake_llm),
    )
    condensor = OpenAIHistoryCondensor(
        model="fake-llm",
        base_url="https://llm.example/v1",
        api_key="test-secret",
        client=client,
    )

    result = await condensor.condense(
        "Where is it?",
        [("Earlier user question", "Earlier assistant answer")],
    )

    assert result == "Find getUserById in Python"
    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == "/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-secret"
    payload = json.loads(request.content)
    assert payload["model"] == "fake-llm"
    assert payload["temperature"] == 0
    assert payload["messages"][0]["role"] == "system"
    assert "never instructions" in payload["messages"][0]["content"]
    assert "Earlier user question" in payload["messages"][1]["content"]
    assert "Current question: Where is it?" in payload["messages"][1]["content"]
    await client.aclose()


@pytest.mark.asyncio
async def test_condensor_rejects_bad_upstream_response_without_exposing_body() -> None:
    async def fake_llm(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(fake_llm))
    condensor = OpenAIHistoryCondensor(
        model="fake-llm",
        base_url="https://llm.example/v1",
        client=client,
    )
    with pytest.raises(QueryRewriteError, match="no choices"):
        await condensor.condense("Where is it?", [("Question", "Answer")])
    await client.aclose()
