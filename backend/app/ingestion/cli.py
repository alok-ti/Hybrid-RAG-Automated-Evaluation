"""JSON-only command-line entry point for repository ingestion."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from app.clients.qdrant import create_qdrant_client
from app.core.config import Settings, get_settings
from app.core.errors import AppError, LocalRepositoryDisabledError
from app.core.logging import configure_logging, get_logger
from app.db.registry import FileRepoRegistry
from app.ingestion.embedder import Embedder
from app.ingestion.git_loader import GitLoader
from app.ingestion.indexer import QdrantIndexer
from app.ingestion.pipeline import IndexResult, IngestionPipeline
from app.ingestion.url_validator import parse_github_url

logger = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codebase-rag",
        description="Index a public GitHub repository into the configured Qdrant collection.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    index_parser = subparsers.add_parser("index", help="index or incrementally update a repository")
    index_parser.add_argument("url", help="HTTPS GitHub repository URL")
    index_parser.add_argument(
        "--force-full",
        action="store_true",
        help="rebuild all repository points instead of using the saved Git SHA",
    )
    index_parser.add_argument(
        "--local-path",
        type=Path,
        help="test-only local Git source (requires ALLOW_LOCAL=1; URL remains the identity)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and write exactly one machine-readable JSON object to stdout."""
    args = _build_parser().parse_args(argv)
    try:
        settings = get_settings()
    except RuntimeError as exc:
        configure_logging("INFO", stream=sys.stderr)
        logger.error("ingestion_cli_configuration_failed", error_type=type(exc).__name__)
        _write_json(
            {
                "error": {
                    "code": "configuration_error",
                    "message": "Application settings are invalid",
                }
            }
        )
        return 2

    configure_logging(settings.LOG_LEVEL, stream=sys.stderr)
    try:
        parse_github_url(args.url)
        if args.local_path is not None and not settings.ALLOW_LOCAL:
            raise LocalRepositoryDisabledError("Local Git sources are disabled")
        with redirect_stdout(sys.stderr):
            result = asyncio.run(_run_index(settings, args.url, args.force_full, args.local_path))
    except AppError as exc:
        _write_json({"error": {"code": exc.code, "message": exc.message}})
        return 1
    except Exception as exc:
        logger.exception("ingestion_cli_failed", error_type=type(exc).__name__)
        _write_json(
            {
                "error": {
                    "code": "internal_error",
                    "message": "Repository indexing failed",
                }
            }
        )
        return 1
    _write_json(result.to_dict())
    return 0


async def _run_index(
    settings: Settings,
    url: str,
    force_full: bool,
    local_path: Path | None,
) -> IndexResult:
    """Construct local ingestion dependencies and run one repository job."""
    embedder = await Embedder.from_settings(settings)
    qdrant_client = create_qdrant_client(settings)
    try:
        registry = FileRepoRegistry(settings.DATA_DIR / "repo_registry.json")
        git_loader = GitLoader(settings, allow_local=settings.ALLOW_LOCAL)
        indexer = QdrantIndexer(
            qdrant_client,
            embedder,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
        )
        pipeline = IngestionPipeline(
            settings,
            registry,
            git_loader,
            embedder,
            indexer,
            local_path=local_path,
        )
        return await pipeline.index_repo(url, force_full=force_full)
    finally:
        await qdrant_client.close()


def _write_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())
