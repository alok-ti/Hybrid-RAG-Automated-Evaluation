"""Opt-in validation against the real configured model tokenizer and weights."""

from __future__ import annotations

import os

import pytest

from app.core.config import get_settings
from app.ingestion.chunker.ast_chunker import AstChunker
from app.ingestion.embedder import Embedder

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_INTEGRATION") != "1",
    reason="set RUN_MODEL_INTEGRATION=1 with model weights available to run this test",
)


@pytest.mark.asyncio
async def test_actual_embedding_tokenizer_keeps_chunks_within_model_sequence_limit() -> None:
    settings = get_settings()
    embedder = await Embedder.from_settings(settings)
    source = "\n".join(
        ["def process_items(items):"]
        + [f"    item_{index} = items[{index} % len(items)]" for index in range(40)]
        + ["    return item_39", ""]
    )
    chunks = AstChunker(embedder.token_counter).chunk(
        source,
        repo_id="c2cc6e0e-56cb-5cd4-9db0-430e06c49ce5",
        path="src/process_items.py",
        commit_sha="a" * 40,
    )

    assert chunks
    assert all(chunk.token_count <= embedder.max_seq_length for chunk in chunks)
    vectors = await embedder.embed_documents(chunks)
    assert all(len(vector) == settings.EMBEDDING_DIM for vector in vectors)
