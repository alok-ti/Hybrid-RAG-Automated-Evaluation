"""Real-Qdrant integration coverage for idempotency and repository isolation."""

from __future__ import annotations

import os
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from app.ingestion.chunker.ast_chunker import AstChunker
from app.ingestion.chunker.models import Chunk, TokenCounter
from app.ingestion.indexer import QdrantIndexer
from app.retrieval.filters import build_filter

QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL")
pytestmark = pytest.mark.skipif(
    not QDRANT_TEST_URL,
    reason="set QDRANT_TEST_URL to a real Qdrant service to run this integration test",
)


class FixedTestEmbedder:
    """Deterministic vectors for real Qdrant storage tests; no model calls."""

    model_name = f"phase1-qdrant-test-{uuid4().hex}"
    expected_dimension = 3

    async def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in chunks]


def chunks_for(repo_id: str, path: str, source: str, commit_sha: str) -> list[Chunk]:
    counter = TokenCounter(encode=lambda value: list(value), max_sequence_length=512)
    return AstChunker(counter).chunk(
        source,
        repo_id=repo_id,
        path=path,
        commit_sha=commit_sha,
    )


@pytest.mark.asyncio
async def test_real_qdrant_file_updates_are_idempotent_and_repo_scoped() -> None:
    from qdrant_client import AsyncQdrantClient

    client = AsyncQdrantClient(
        url=QDRANT_TEST_URL or "",
        api_key=os.environ.get("QDRANT_TEST_API_KEY") or None,
        timeout=10,
    )
    embedder = FixedTestEmbedder()
    indexer = QdrantIndexer(client, embedder, batch_size=2)
    repo_a = str(uuid5(NAMESPACE_URL, "https://github.com/phase1/repo-a"))
    repo_b = str(uuid5(NAMESPACE_URL, "https://github.com/phase1/repo-b"))
    source_a = (
        "def authenticate(user):\n    return user.is_active\n\n"
        "def load_profile(user_id):\n    return {'id': user_id}\n\n"
        "def issue_token(user_id):\n    return f'token:{user_id}'\n"
    )
    source_untouched = "def get_user(user_id):\n    return user_id\n"
    sha_one = "a" * 40
    sha_two = "b" * 40

    try:
        await indexer.ensure_collection()
        initial_chunks = chunks_for(repo_a, "src/auth.py", source_a, sha_one)
        untouched_chunks = chunks_for(repo_a, "src/user.py", source_untouched, sha_one)
        first = await indexer.index_file(repo_a, "src/auth.py", initial_chunks)
        await indexer.index_file(repo_a, "src/user.py", untouched_chunks)
        second = await indexer.index_file(repo_a, "src/auth.py", initial_chunks)

        assert first.chunks_upserted == len(initial_chunks)
        assert second.chunks_upserted == 0
        assert second.chunks_unchanged == len(initial_chunks)

        changed_source = source_a.replace("user.is_active", "user.is_verified")
        changed_chunks = chunks_for(repo_a, "src/auth.py", changed_source, sha_two)
        changed = await indexer.index_file(repo_a, "src/auth.py", changed_chunks)
        expected_changed_ids = {chunk.point_id for chunk in changed_chunks} - {
            chunk.point_id for chunk in initial_chunks
        }
        assert changed.chunks_upserted == len(expected_changed_ids)
        assert changed.chunks_unchanged == len(changed_chunks) - len(expected_changed_ids)
        expected_stale_ids = {chunk.point_id for chunk in initial_chunks} - {
            chunk.point_id for chunk in changed_chunks
        }
        assert changed.chunks_deleted == len(expected_stale_ids)
        await indexer.set_repo_commit_sha(repo_a, sha_two)
        untouched_ids = {chunk.point_id for chunk in untouched_chunks}
        auth_ids = {chunk.point_id for chunk in changed_chunks}
        untouched_points, _ = await client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=build_filter(repo_a, path="src/user.py"),
            limit=10,
            with_payload=True,
            with_vectors=False,
        )
        assert untouched_points
        assert all(
            point.payload and point.payload["commit_sha"] == sha_two for point in untouched_points
        )

        removed_count = await indexer.delete_file(repo_a, "src/user.py")
        assert removed_count == len(untouched_chunks)

        repo_b_chunks = chunks_for(
            repo_b,
            "src/auth.py",
            "def authenticate(user):\n    return user.is_guest\n",
            sha_one,
        )
        await indexer.index_file(repo_b, "src/auth.py", repo_b_chunks)
        records_a, _ = await client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=build_filter(repo_a),
            limit=3,
            with_payload=True,
            with_vectors=False,
        )
        records_b, _ = await client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=build_filter(repo_b),
            limit=3,
            with_payload=True,
            with_vectors=False,
        )
        all_records_a, offset = await client.scroll(
            collection_name=indexer.collection_name,
            scroll_filter=build_filter(repo_a),
            limit=100,
            with_payload=True,
            with_vectors=False,
        )
        assert offset is None
        assert len(records_a) == min(3, len(auth_ids))
        assert records_b
        assert all(record.payload and record.payload["repo_id"] == repo_a for record in records_a)
        assert all(record.payload and record.payload["repo_id"] == repo_b for record in records_b)
        assert {str(record.id) for record in all_records_a} == auth_ids
        assert not (untouched_ids & {str(record.id) for record in all_records_a})

        for record in all_records_a:
            payload = record.payload or {}
            path = str(payload["path"])
            source = changed_source if path == "src/auth.py" else source_untouched
            expected_text = "\n".join(
                source.splitlines()[int(payload["start_line"]) - 1 : int(payload["end_line"])]
            )
            assert payload["text"] == expected_text
            assert payload["commit_sha"] == sha_two
            assert len(payload) == 13
    finally:
        if await client.collection_exists(indexer.collection_name):
            await client.delete_collection(indexer.collection_name)
        await client.close()
