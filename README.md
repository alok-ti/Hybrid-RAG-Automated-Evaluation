# Codebase RAG Engine

A production-oriented codebase question-answering service built in phases. Phase 0 established the reproducible infrastructure, configuration, readiness checks, structured logging, error contract, and async migration baseline. Phase 1 adds CLI-only GitHub repository ingestion with deterministic chunking, local embeddings, sparse and dense Qdrant vectors, and incremental updates. Retrieval, generation, and evaluation workflows remain deferred.

## Requirements

- Docker Engine and Docker Compose v2 (`docker compose`)
- Python 3.12 for local development
- uv 0.13.14 for the locked Python environment
- GNU Make and `curl` for the documented commands

## Start the local stack

```bash
cp .env.example .env
make up
make ps
curl -i http://localhost:8000/health/live
curl -i http://localhost:8000/health
```

`make up` builds the backend and the Qdrant health-probe image, starts PostgreSQL 16, Redis Stack and Qdrant, waits for all services to become healthy, and runs `alembic upgrade head` before Uvicorn starts. The readiness endpoint reports Postgres, Redis (including the RediSearch module) and Qdrant independently; it returns HTTP 503 if any check fails.

The example credentials in `.env.example` are for a disposable local stack only. Replace them before exposing any service. The backend uses a non-root UID and includes Git for later ingestion phases. `make down` preserves named volumes; `make clean` stops services and clears local Python test/lint caches without deleting database or repository data.

For source-mounted development with Uvicorn reload:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build --detach --wait --wait-timeout 180
```

## Local backend checks

Run from the repository root after installing uv 0.13.14:

```bash
make lint
make typecheck
make test
make migrate
```

The local `.env` URLs use `localhost` and the published ports. Compose overrides those URLs to use service DNS names inside the containers. To inspect the migration head in the running stack:

```bash
docker compose exec backend alembic current
```

## Phase 1: CLI repository ingestion

After Qdrant is running and the configured local embedding model is available, ingest a public repository from the backend directory:

```bash
cd backend
uv run --locked python -m app.ingestion.cli index https://github.com/owner/repository
```

The CLI accepts only HTTPS GitHub repository URLs. It writes one JSON result to stdout; structured logs go to stderr. The first run performs a full index. Later runs compare the saved Git SHA and index only changed paths; `--force-full` requests a full rebuild. Registry state is stored at `DATA_DIR/repo_registry.json` and advances only after indexing and stale-point cleanup succeed.

Local Git sources are intentionally test-only. To run the fixture-backed end-to-end acceptance test, provide a disposable Qdrant endpoint and local model weights:

```bash
cd backend
QDRANT_TEST_URL=http://localhost:6333 RUN_PHASE1_ACCEPTANCE=1 uv run --locked pytest tests/integration/test_cli_ingestion.py -q
```

That test constructs a temporary Git repository from `tests/fixtures/mini_repo`, enables `ALLOW_LOCAL=1` only in child CLI processes, runs the CLI twice, commits a changed source file and runs it again, then scrolls Qdrant to verify repository isolation and exact source-line payloads. For a real-Qdrant indexer test without loading the embedding model:

```bash
cd backend
QDRANT_TEST_URL=http://localhost:6333 uv run --locked pytest tests/integration/test_indexer_qdrant.py -q
```

The actual model-tokenizer acceptance check is opt-in with `RUN_MODEL_INTEGRATION=1`; it requires the configured model weights to be present locally. Integration tests are skipped unless their environment variables are set.

## Phase 0 endpoints

- `GET /health/live`: process liveness only; makes no service calls.
- `GET /health`: concurrent, two-second bounded checks for Qdrant, Redis + RediSearch, and Postgres.

All API errors follow contract C10, for example: `{"error":{"code":"internal_error","message":"Internal server error","request_id":"e9b7a0c5-09c6-4e6c-91dd-93e9a78b38b0"}}`. The `X-Request-ID` header is accepted only when it matches the safe request-id pattern; otherwise the service creates a UUID4.

See [docs/architecture.md](docs/architecture.md) and [docs/PROGRESS.md](docs/PROGRESS.md) for Phase 0 decisions, versions, verification, and limitations.
