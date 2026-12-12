"""Real-Qdrant integration coverage for exact repository-scoped dense search."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from app.retrieval.dense_search import DenseSearcher

QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL")
pytestmark = pytest.mark.skipif(
    not QDRANT_TEST_URL,
    reason="set QDRANT_TEST_URL to a real Qdrant service to run dense-search integration tests",
)


@pytest.mark.asyncio
async def test_real_qdrant_dense_search_is_exact_and_repository_scoped() -> None:
    from qdrant_client import AsyncQdrantClient, models

    client = AsyncQdrantClient(
        url=QDRANT_TEST_URL or "",
        api_key=os.environ.get("QDRANT_TEST_API_KEY") or None,
        timeout=10,
    )
    collection_name = f"phase2_dense_eval_{uuid4().hex}"
    repo_a = f"repo-a-{uuid4().hex}"
    repo_b = f"repo-b-{uuid4().hex}"
    point_a = str(uuid4())
    point_a_second = str(uuid4())
    point_b = str(uuid4())

    try:
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
        )
        await client.create_payload_index(
            collection_name=collection_name,
            field_name="repo_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
        await client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=point_a,
                    vector={"dense": [1.0, 0.0, 0.0]},
                    payload={
                        "repo_id": repo_a,
                        "commit_sha": "a" * 40,
                        "path": "src/a.py",
                        "start_line": 1,
                        "end_line": 3,
                        "text": "repository A result",
                    },
                ),
                models.PointStruct(
                    id=point_a_second,
                    vector={"dense": [0.9, 0.1, 0.0]},
                    payload={
                        "repo_id": repo_a,
                        "commit_sha": "a" * 40,
                        "path": "src/b.py",
                        "start_line": 4,
                        "end_line": 5,
                        "text": "another repository A result",
                    },
                ),
                models.PointStruct(
                    id=point_b,
                    vector={"dense": [1.0, 0.0, 0.0]},
                    payload={
                        "repo_id": repo_b,
                        "commit_sha": "a" * 40,
                        "path": "private/other.py",
                        "start_line": 1,
                        "end_line": 1,
                        "text": "must not cross repository boundary",
                    },
                ),
            ],
            wait=True,
        )

        searcher = DenseSearcher(
            client,
            collection_name=collection_name,
            vector_name="dense",
            exact_search=True,
        )
        hits = await searcher.search(repo_a, [1.0, 0.0, 0.0], limit=3)

        assert {hit.point_id for hit in hits} == {point_a, point_a_second}
        assert all(hit.repo_id == repo_a for hit in hits)
        assert all(hit.point_id != point_b for hit in hits)
        assert hits[0].score >= hits[-1].score
    finally:
        if await client.collection_exists(collection_name):
            await client.delete_collection(collection_name)
        await client.close()
