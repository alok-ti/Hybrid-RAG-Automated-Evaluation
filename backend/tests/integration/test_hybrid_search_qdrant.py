"""Optional live-Qdrant RRF coverage for dense paraphrases and exact sparse IDs."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from app.ingestion.sparse import sparse_vector_for_text
from app.retrieval.hybrid_search import HybridSearcher

QDRANT_TEST_URL = os.environ.get("QDRANT_TEST_URL")
pytestmark = pytest.mark.skipif(
    not QDRANT_TEST_URL,
    reason="set QDRANT_TEST_URL to run the dense/sparse RRF integration test",
)


def _payload(repo_id: str, path: str, text: str) -> dict[str, str | int]:
    return {
        "repo_id": repo_id,
        "commit_sha": "a" * 40,
        "path": path,
        "start_line": 1,
        "end_line": 3,
        "text": text,
        "header": f"# {path} | module",
    }


@pytest.mark.asyncio
async def test_rrf_keeps_dense_paraphrase_and_sparse_only_identifier_tenant_scoped() -> None:
    from qdrant_client import AsyncQdrantClient, models

    client = AsyncQdrantClient(
        url=QDRANT_TEST_URL or "",
        api_key=os.environ.get("QDRANT_TEST_API_KEY") or None,
        timeout=10,
    )
    collection_name = f"phase3_hybrid_eval_{uuid4().hex}"
    repo_a = f"repo-a-{uuid4().hex}"
    repo_b = f"repo-b-{uuid4().hex}"
    dense_paraphrase_id = str(uuid4())
    sparse_identifier_id = str(uuid4())
    foreign_tenant_id = str(uuid4())

    try:
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    index=models.SparseIndexParams(),
                    modifier=models.Modifier.IDF,
                )
            },
        )
        await client.create_payload_index(
            collection_name=collection_name,
            field_name="repo_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )

        dense_text = "semantic login credential renewal authentication explanation"
        exact_identifier = "ultraUniqueResolverGraphIdentifier"
        foreign_text = f"private {exact_identifier} from another tenant"
        point_data = (
            (
                dense_paraphrase_id,
                repo_a,
                [1.0, 0.0, 0.0],
                "src/session_service.py",
                dense_text,
            ),
            (
                sparse_identifier_id,
                repo_a,
                [0.0, 1.0, 0.0],
                "src/unique_resolver.py",
                f"def {exact_identifier}(): return None",
            ),
            (
                foreign_tenant_id,
                repo_b,
                [1.0, 0.0, 0.0],
                "private/foreign.py",
                foreign_text,
            ),
        )
        points = []
        for point_id, repo_id, dense, path, text in point_data:
            sparse_indices, sparse_values = sparse_vector_for_text(text)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense,
                        "bm25": models.SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                    },
                    payload=_payload(repo_id, path, text),
                )
            )
        await client.upsert(collection_name=collection_name, points=points, wait=True)

        searcher = HybridSearcher(
            client,
            collection_name,
            retrieve_k=10,
            exact_search=True,
        )
        hits = await searcher.search(
            repo_a,
            [1.0, 0.0, 0.0],
            exact_identifier,
        )
        hit_ids = {hit.point_id for hit in hits}

        assert dense_paraphrase_id in hit_ids
        assert sparse_identifier_id in hit_ids
        assert foreign_tenant_id not in hit_ids
        assert all(hit.repo_id == repo_a for hit in hits)
        assert len(hits) == 2
    finally:
        if await client.collection_exists(collection_name):
            await client.delete_collection(collection_name)
        await client.close()
