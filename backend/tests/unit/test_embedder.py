"""Unit tests for safe, asynchronous local embedding behavior."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.config import Settings
from app.core.errors import EmbeddingError
from app.ingestion.chunker.models import Chunk, TokenCounter
from app.ingestion.embedder import Embedder

BASE_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://engine:db-password@localhost:5432/codebase_rag",
    "REDIS_URL": "redis://localhost:6379/0",
    "QDRANT_URL": "http://localhost:6333",
}


class FakeTokenizer:
    """Minimal tokenizer double recording the exact strings it counts."""

    def __init__(self, max_characters: int = 1000) -> None:
        self.max_characters = max_characters
        self.seen: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        self.seen.append(text)
        if len(text) > self.max_characters:
            return list(range(self.max_characters + 1))
        return list(range(len(text) + int(add_special_tokens)))


class FakeModel:
    """SentenceTransformer-compatible fake recording inference calls."""

    def __init__(self, vectors: list[list[float]] | None = None) -> None:
        self.tokenizer = FakeTokenizer()
        self.max_seq_length = 128
        self.vectors = vectors or [[3.0, 4.0]]
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append((texts, kwargs))
        return self.vectors[: len(texts)]


def make_chunk(header: str = "# src/a.py | def f (lines 1-1)", text: str = "return 1") -> Chunk:
    return Chunk(
        repo_id="c2cc6e0e-56cb-5cd4-9db0-430e06c49ce5",
        path="src/a.py",
        language="python",
        symbol_name="f",
        symbol_kind="function",
        start_line=1,
        end_line=1,
        content_hash="a" * 64,
        commit_sha="b" * 40,
        is_test=False,
        token_count=10,
        text=text,
        header=header,
        point_id="c2cc6e0e-56cb-5cd4-9db0-430e06c49ce5",
    )


def make_embedder(model: FakeModel, *, prefix: str = "query instruction: ") -> Embedder:
    return Embedder(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=2,
        query_prefix=prefix,
        batch_size=7,
        device="cpu",
        model=model,
    )


@pytest.mark.asyncio
async def test_documents_use_header_newline_text_without_query_prefix() -> None:
    model = FakeModel(vectors=[[3.0, 4.0]])
    embedder = make_embedder(model)

    vectors = await embedder.embed_documents([make_chunk()])

    inputs, kwargs = model.calls[0]
    assert inputs == ["# src/a.py | def f (lines 1-1)\nreturn 1"]
    assert "query instruction" not in inputs[0]
    assert kwargs["batch_size"] == 7
    assert kwargs["show_progress_bar"] is False
    assert kwargs["normalize_embeddings"] is True
    assert vectors[0] == pytest.approx([0.6, 0.8])


@pytest.mark.asyncio
async def test_query_prefix_is_applied_only_to_query() -> None:
    model = FakeModel(vectors=[[0.0, 2.0]])
    embedder = make_embedder(model, prefix="Represent this sentence: ")

    vector = await embedder.embed_query("find the login handler")

    assert model.calls[0][0] == ["Represent this sentence: find the login handler"]
    assert vector == pytest.approx([0.0, 1.0])


@pytest.mark.asyncio
async def test_overlength_inputs_are_rejected_before_model_encode() -> None:
    model = FakeModel()
    model.max_seq_length = 12
    model.tokenizer = FakeTokenizer(max_characters=12)
    embedder = make_embedder(model)

    with pytest.raises(EmbeddingError, match="truncation refused"):
        await embedder.embed_documents([make_chunk(text="x" * 100)])

    assert model.calls == []


@pytest.mark.asyncio
async def test_embedding_dimension_mismatch_is_typed_and_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeModel(vectors=[[1.0, 2.0, 3.0]])
    embedder = make_embedder(model)

    with pytest.raises(EmbeddingError, match="EMBEDDING_DIM"):
        await embedder.embed_documents([make_chunk()])


@pytest.mark.asyncio
async def test_empty_documents_return_without_calling_model() -> None:
    model = FakeModel()
    embedder = make_embedder(model)

    assert await embedder.embed_documents([]) == []
    assert model.calls == []


def test_model_name_and_slug_are_exposed() -> None:
    embedder = make_embedder(FakeModel())

    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.model_slug == "bge_small_en_v1_5"
    assert embedder.token_counter.max_sequence_length == 128


def test_model_load_runs_in_a_thread_and_uses_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, **BASE_SETTINGS)
    loaded: list[tuple[str, object, str]] = []

    def fake_load(model_name: str, cache_dir: object, device: str) -> FakeModel:
        loaded.append((model_name, cache_dir, device))
        return FakeModel()

    monkeypatch.setattr("app.ingestion.embedder._load_sentence_transformer", fake_load)

    async def run() -> Embedder:
        return await Embedder.from_settings(settings)

    embedder = __import__("asyncio").run(run())

    assert loaded == [
        (settings.EMBEDDING_MODEL, settings.MODEL_CACHE_DIR, settings.EMBEDDING_DEVICE)
    ]
    assert embedder.expected_dimension == settings.EMBEDDING_DIM
    assert embedder.query_prefix == settings.EMBEDDING_QUERY_PREFIX


def test_token_counter_uses_special_tokens_from_model_tokenizer() -> None:
    model = FakeModel()
    counter: TokenCounter = make_embedder(model).token_counter

    assert counter.count("abc") == 4
    assert model.tokenizer.seen == ["abc"]
