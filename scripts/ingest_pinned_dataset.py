#!/usr/bin/env python3
"""Force a full index of the dataset repository at its immutable commit SHA."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPOSITORY_ROOT / "backend"))

from app.clients.qdrant import create_qdrant_client  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.db.pg_registry import PgRepoRegistry  # noqa: E402
from app.db.session import create_engine, create_request_session_factory  # noqa: E402
from app.ingestion.embedder import Embedder  # noqa: E402
from app.ingestion.git_loader import GitLoader  # noqa: E402
from app.ingestion.indexer import QdrantIndexer  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402

PINNED_FLASK_URL = "https://github.com/pallets/flask"
PINNED_FLASK_COMMIT = "22d924701a6ae2e4cd01e9a15bbaf3946094af65"


async def _run() -> dict[str, object]:
    """Run the shared ingestion pipeline with Postgres registry and exact revision pin."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL, stream=sys.stderr)
    engine = create_engine(settings)
    qdrant = create_qdrant_client(settings)
    try:
        session_factory = create_request_session_factory(engine)
        registry = PgRepoRegistry(session_factory)
        embedder = await Embedder.from_settings(settings)
        indexer = QdrantIndexer(
            qdrant,
            embedder,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
        )
        pipeline = IngestionPipeline(
            settings,
            registry,
            GitLoader(settings),
            embedder,
            indexer,
        )
        result = await pipeline.index_repo(
            PINNED_FLASK_URL,
            force_full=True,
            revision=PINNED_FLASK_COMMIT,
        )
        if result.to_sha != PINNED_FLASK_COMMIT:
            raise RuntimeError("pinned ingestion returned a different commit SHA")
        return result.to_dict()
    finally:
        await qdrant.close()
        await engine.dispose()


def main() -> int:
    """Run the one fixed dataset ingestion, printing only its JSON result."""
    try:
        result = asyncio.run(_run())
    except Exception as exc:
        sys.stderr.write(f"Pinned Flask ingestion failed ({type(exc).__name__}).\n")
        return 1
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
