"""Score validation, stable ordering, optional Cohere, and nonblocking reranker tests."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.errors import RerankerDisabledError, RerankerError, register_exception_handlers
from app.core.logging import RequestIdMiddleware
from app.evaluation.metrics import SourceSpan
from app.retrieval import reranker as reranker_module
from app.retrieval.dense_search import DenseSearchHit
from app.retrieval.reranker import Reranker


def _hit(index: int, text: str | None = None) -> DenseSearchHit:
    return DenseSearchHit(
        point_id=f"point-{index}",
        score=0.5 - index / 100,
        repo_id="repo-a",
        commit_sha="a" * 40,
        span=SourceSpan(f"src/file_{index}.py", 1, 2),
        text=text or f"def function_{index}(): return {index}",
        header=f"# src/file_{index}.py | def function_{index}",
    )


class FakeCrossEncoder:
    def __init__(self, scores: object) -> None:
        self.scores = scores
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []

    def predict(
        self,
        sentences: list[tuple[str, str]],
        **kwargs: Any,
    ) -> object:
        self.calls.append((sentences, kwargs))
        return self.scores


class Sigmoid:
    __module__ = "torch.nn.modules.activation"


class FakeLoadedCrossEncoder(FakeCrossEncoder):
    def __init__(self) -> None:
        super().__init__([0.72])
        self.default_activation_function: object = Sigmoid()


class BlockingCrossEncoder(FakeCrossEncoder):
    def __init__(self, scores: object) -> None:
        super().__init__(scores)
        self.started = threading.Event()
        self.release = threading.Event()

    def predict(self, sentences: list[tuple[str, str]], **kwargs: Any) -> object:
        self.started.set()
        if not self.release.wait(timeout=3):
            raise TimeoutError("test did not release fake model")
        return super().predict(sentences, **kwargs)


class FakeCohereClient:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None
        self.closed = False

    async def rerank(self, **kwargs: Any) -> object:
        self.kwargs = kwargs
        return SimpleNamespace(
            results=[
                SimpleNamespace(index=1, relevance_score=0.91),
                SimpleNamespace(index=0, relevance_score=0.18),
            ]
        )

    async def close(self) -> None:
        self.closed = True


class FakeCohereContextClient:
    def __init__(self) -> None:
        self.exit_args: tuple[object, ...] | None = None

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.exit_args = (exc_type, exc_value, traceback)


def _install_fake_cross_encoder(
    monkeypatch: pytest.MonkeyPatch,
    model: FakeLoadedCrossEncoder,
) -> None:
    fake_module = ModuleType("sentence_transformers")

    def fake_constructor(_model_name: str, **_kwargs: object) -> FakeLoadedCrossEncoder:
        return model

    fake_module.CrossEncoder = fake_constructor
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)


def test_cross_encoder_loader_empirically_checks_pinned_predict_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeLoadedCrossEncoder()
    constructor_calls: list[dict[str, object]] = []
    fake_module = ModuleType("sentence_transformers")

    def fake_constructor(model_name: str, **kwargs: object) -> FakeLoadedCrossEncoder:
        constructor_calls.append({"model_name": model_name, **kwargs})
        return model

    fake_module.CrossEncoder = fake_constructor
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    loaded = reranker_module._load_cross_encoder(
        "configured-model",
        1024,
        "cpu",
        Path("/models"),
    )

    assert loaded is model
    assert constructor_calls == [
        {
            "model_name": "configured-model",
            "max_length": 1024,
            "device": "cpu",
            "cache_dir": "/models",
            "trust_remote_code": False,
        }
    ]
    assert model.calls == [
        (
            [("reranker output-scale probe", "probe candidate")],
            {"batch_size": 1, "show_progress_bar": False, "convert_to_numpy": True},
        )
    ]


def test_cross_encoder_loader_rejects_a_non_sigmoid_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeLoadedCrossEncoder()
    model.default_activation_function = object()
    _install_fake_cross_encoder(monkeypatch, model)

    with pytest.raises(RerankerError, match="must expose its sigmoid activation"):
        reranker_module._load_cross_encoder("configured-model", 1024, "cpu", Path("/models"))

    assert model.calls == []


def test_cross_encoder_loader_rejects_non_probability_probe_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeLoadedCrossEncoder()
    model.scores = [1.4]
    _install_fake_cross_encoder(monkeypatch, model)

    with pytest.raises(RerankerError, match="outside the probability range"):
        reranker_module._load_cross_encoder("configured-model", 1024, "cpu", Path("/models"))

    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_cross_encoder_scores_are_probability_scale_and_stably_sorted() -> None:
    model = FakeCrossEncoder([0.23, 0.87, 0.87])
    reranker = Reranker(
        enabled=True,
        provider="cross_encoder",
        model_name="fake-cross-encoder",
        max_length=256,
        batch_size=2,
        cross_encoder=model,
    )

    result = await reranker.rerank("find the matching function", [_hit(0), _hit(1), _hit(2)])

    assert [item.hit.point_id for item in result] == ["point-1", "point-2", "point-0"]
    assert [item.raw_score for item in result] == [0.87, 0.87, 0.23]
    assert [item.probability_score for item in result] == [0.87, 0.87, 0.23]
    assert all(0.0 <= item.probability_score <= 1.0 for item in result)
    assert model.calls[0][0][0][0] == "find the matching function"
    assert model.calls[0][1] == {
        "batch_size": 2,
        "show_progress_bar": False,
        "convert_to_numpy": True,
    }


@pytest.mark.asyncio
async def test_cross_encoder_rejects_logits_or_malformed_score_ranges() -> None:
    reranker = Reranker(
        enabled=True,
        provider="cross_encoder",
        model_name="fake-cross-encoder",
        cross_encoder=FakeCrossEncoder([1.4]),
    )

    with pytest.raises(RerankerError, match="outside the probability range"):
        await reranker.rerank("query", [_hit(0)])


@pytest.mark.asyncio
async def test_cohere_uses_the_same_score_interface_and_configured_max_length() -> None:
    client = FakeCohereClient()
    reranker = Reranker(
        enabled=True,
        provider="cohere",
        model_name="rerank-test",
        max_length=384,
        cohere_client=client,
    )

    result = await reranker.rerank("query", [_hit(0), _hit(1)])

    assert [item.hit.point_id for item in result] == ["point-1", "point-0"]
    assert [item.raw_score for item in result] == [0.91, 0.18]
    assert [item.probability_score for item in result] == [0.91, 0.18]
    assert client.kwargs == {
        "model": "rerank-test",
        "query": "query",
        "documents": [
            "# src/file_0.py | def function_0\ndef function_0(): return 0",
            "# src/file_1.py | def function_1\ndef function_1(): return 1",
        ],
        "top_n": 2,
        "max_tokens_per_doc": 384,
    }
    await reranker.aclose()
    assert client.closed


@pytest.mark.asyncio
async def test_cohere_cleanup_supports_async_context_manager_clients() -> None:
    client = FakeCohereContextClient()
    reranker = Reranker(
        enabled=True,
        provider="cohere",
        model_name="rerank-test",
        cohere_client=client,
    )

    await reranker.aclose()

    assert client.exit_args == (None, None, None)


@pytest.mark.asyncio
async def test_cross_encoder_inference_runs_off_the_event_loop() -> None:
    model = BlockingCrossEncoder([0.75])
    reranker = Reranker(
        enabled=True,
        provider="cross_encoder",
        model_name="fake-blocking-model",
        cross_encoder=model,
    )
    task = asyncio.create_task(reranker.rerank("query", [_hit(0)]))
    try:
        started = await asyncio.wait_for(asyncio.to_thread(model.started.wait), timeout=1.0)
        assert started
        tick_started = time.perf_counter()
        await asyncio.wait_for(asyncio.sleep(0.04), timeout=0.2)
        assert time.perf_counter() - tick_started >= 0.035
    finally:
        model.release.set()
    assert (await task)[0].probability_score == 0.75


@pytest.mark.asyncio
async def test_disabled_reranker_raises_400_error_without_fallback() -> None:
    reranker = Reranker(
        enabled=False,
        provider="cross_encoder",
        model_name="not-loaded",
    )

    with pytest.raises(RerankerDisabledError) as error:
        await reranker.rerank("query", [_hit(0)])

    assert error.value.code == "reranker_disabled"
    assert error.value.http_status == 400


def test_disabled_reranker_uses_contract_c10_http_400() -> None:
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/rerank")
    async def rerank_disabled() -> None:
        raise RerankerDisabledError("hybrid_rerank mode is disabled by configuration")

    response = TestClient(RequestIdMiddleware(app)).get("/rerank")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "reranker_disabled"
    assert response.json()["error"]["request_id"]
