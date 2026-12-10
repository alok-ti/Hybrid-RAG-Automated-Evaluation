# Project Progress

## Phase status

### Phase 0 — Foundation (implemented; container verification pending)

- [x] Created the Phase 0 repository and package skeleton.
- [x] Added pinned PostgreSQL 16, Redis Stack Server, Qdrant, backend, and idle-worker Compose services with named volumes and healthchecks.
- [x] Added Pydantic Settings with required service URLs, `SecretStr` values, positive numeric validation, Redis DB 0 enforcement, and CORS/API-key validation.
- [x] Added FastAPI liveness/readiness endpoints; readiness requires healthy Postgres, Redis + RediSearch, and Qdrant.
- [x] Added the C10 error schema, request-ID middleware, structlog JSON logging, and lifespan-managed async clients.
- [x] Added an Alembic async environment and empty baseline revision.
- [x] Added unit tests, Makefile, CI workflow, `.env.example`, README, and architecture notes.
- [ ] Verify image builds, live dependency health, migrations, and Qdrant-down behavior in a Docker-enabled environment.

### Phase 1 — CLI GitHub repository ingestion (implemented; live model/Qdrant acceptance pending)

- [x] Validate strict HTTPS GitHub repository URLs; canonicalize identity and derive deterministic UUIDv5 `repo_id` values.
- [x] Shallow-clone and update Git checkouts with shell-free subprocesses, protocol restrictions, hooks disabled, timeouts, safe path validation, and add/modify/delete detection.
- [x] Filter unsafe, generated, lock, environment, private-key, secret-bearing, binary, and oversized files; report skip reasons without logging content.
- [x] Add Tree-sitter code, Markdown, and fallback chunking with inclusive 1-based line ranges and model-tokenizer checks; never truncate an over-limit embedding input.
- [x] Add deterministic BLAKE2b sparse vectors and local Sentence-Transformers dense embeddings. Model loading, source reads, parsing, tokenization, inference, and sparse hashing are kept off the event loop.
- [x] Create/validate model-and-dimension-specific Qdrant collections with named dense cosine and sparse BM25-IDF vectors and payload indexes.
- [x] Upsert changed deterministic points before deleting stale points; scope point inspection and path cleanup to the required repository filter.
- [x] Add an atomic JSON `FileRepoRegistry` implementing C11, validating canonical URL/repository identity, and advancing the saved SHA only after a successful full pipeline.
- [x] Add a JSON-only `python -m app.ingestion.cli index URL` command. Test-only local sources require `ALLOW_LOCAL=1` and `--local-path`.
- [x] Add a small source fixture, CLI unit tests, pipeline tests, fake-client Qdrant tests, an opt-in real-Qdrant test, and an opt-in end-to-end CLI acceptance test.
- [ ] Run the fixture CLI twice, commit a changed fixture file and rerun incrementally, then prove repository isolation and exact source-line payloads against a live Qdrant service with local model weights. The opt-in test is present but was skipped in this sandbox.

## Phase 1 contracts and decisions

- C2: chunk line ranges are inclusive and 1-based; payload text is made from the exact source lines in that range.
- C3: accepted GitHub URLs normalize to lowercase `https://github.com/{owner}/{repo}` and deterministic UUIDv5 repository IDs.
- C4: Qdrant collection names are derived from the embedding model slug and vector dimension.
- C5: chunks store the agreed 13-field payload: repository/path/language/symbol metadata, line range, content hash, commit SHA, test flag, token count, text, and header.
- C6: chunk point IDs are deterministic UUIDv5 values derived from repository namespace, path, line range, and content hash.
- C7: every Qdrant scroll/filter used for repository paths or cleanup includes the repository ID.
- C11: the CLI uses `FileRepoRegistry`; writes use a temporary file, flush/fsync, atomic replace, and directory fsync.
- Local repository ingestion is disabled by default. It is only enabled for controlled fixture tests by `ALLOW_LOCAL=1`.
- Embedding inputs are exactly `header + newline + text`; the configured BGE query instruction is applied only to query embeddings. Over-limit inputs are rejected or chunked, never truncated.
- Incremental writes upsert new/changed points before deleting stale point IDs. The saved SHA advances only after all file indexing and cleanup work succeeds.

## Phase 0 decisions

- Postgres bootstrap SQL enables only `pgcrypto`; schema tables remain Alembic-owned and pgvector is not installed.
- Redis is constrained to database 0 because RediSearch indexes do not support other databases. Logical concerns use `cache:`, `arq:`, `lock:`, and `rl:` prefixes.
- Redis readiness issues `MODULE LIST`, requires a `search` module, and recognizes redis-py 5.2.1's parsed dictionary replies as well as raw key/value arrays.
- Readiness checks run concurrently and each has a two-second timeout. Failure text reports the dependency and exception type without echoing arbitrary exception strings or URL credentials.
- The pinned Qdrant image does not include curl or bash. A derived Qdrant image copies BusyBox from pinned `busybox:1.36.1` and uses its wget applet against Qdrant `/healthz`.
- The request-ID ASGI wrapper surrounds the FastAPI app (rather than being inserted as inner Starlette middleware) so IDs remain bound while framework-level unhandled-error handlers log and respond.
- `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL`, and all API key values use `SecretStr`; required-setting validation reports field names without echoing input values.
- The worker is an async idle process that waits on SIGINT/SIGTERM; ARQ task processing and worker settings are deferred to a later phase.
- API compatibility was checked against installed/locked packages. qdrant-client 1.12.2 source has `AsyncQdrantClient.close()` and `get_collections()`; redis-py 5.2.1 source provides the `MODULE LIST` response callback; structlog 24.4.0 exposes the contextvar bind/reset APIs used here. The Qdrant `/healthz` endpoint was checked in the pinned v1.12.1 source tests.

## Installed and pinned versions

Python/packaging:

- Python 3.12.7
- uv 0.13.14

Direct backend dependencies (exact pins in `backend/pyproject.toml` and `backend/uv.lock`):

- fastapi 0.115.6; uvicorn 0.32.1
- pydantic 2.10.4; pydantic-settings 2.7.1
- sqlalchemy 2.0.36; asyncpg 0.30.0; alembic 1.14.1
- redis 5.2.1; qdrant-client 1.12.2
- structlog 24.4.0; httpx 0.28.1; python-dotenv 1.0.1
- sentence-transformers 3.3.1; tree-sitter 0.23.2
- tree-sitter-python 0.23.6; tree-sitter-javascript 0.23.1; tree-sitter-typescript 0.23.2
- tree-sitter-go 0.23.4; tree-sitter-java 0.23.5; tree-sitter-rust 0.23.2
- pytest 8.3.4; pytest-asyncio 0.24.0; ruff 0.8.4; mypy 1.14.1

Container image tags:

- `postgres:16.6-bookworm`
- `redis/redis-stack-server:7.4.0-v8`
- Qdrant base `qdrant/qdrant:v1.12.1`, with health probe from `busybox:1.36.1`
- Backend base `python:3.12.7-slim-bookworm`; uv 0.13.14 and Git package `1:2.39.5-0+deb12u3`

## Verification results

Latest full local checks (executed from the repository root, 2026-12-10):

- `make fmt`: 75 files left unchanged.
- `make lint`: Ruff reported `All checks passed!`.
- `make typecheck`: mypy reported `Success: no issues found in 43 source files`.
- `make test`: `151 passed, 3 skipped, 1 warning in 1.33s`. The three skipped tests are the opt-in CLI/Qdrant/model integration checks. The warning is the existing Starlette TestClient use of AnyIO's deprecated `anyio.abc.BlockingPortal` alias.
- `cd backend && uv lock --check`: exited successfully; uv reported `Resolved 101 packages in 1ms`.
- `cd backend && uv run --locked python -m app.ingestion.cli --help`: exited successfully and displayed the `index` command.
- The fixture Git smoke check created a temporary local Git repository, cloned it through `GitLoader`, committed an auth-file edit, and confirmed the diff as `modified=('src/auth.py',)` across 11 tracked paths.
- `git diff --check` and a whitespace/final-newline scan over 102 tracked or nonignored workspace files passed.

## Unverified checks and environment limitations

- Docker Engine/Compose is unavailable in this sandbox, so container builds, live dependency health, and the Qdrant/Postgres services could not be started. Earlier `make up`/`make ps` attempts failed with `docker: No such file or directory`; Postgres migration attempts against localhost failed with connection refused. Alembic offline SQL generation was verified during Phase 0.
- `QDRANT_TEST_URL` and `RUN_PHASE1_ACCEPTANCE=1` were not set, so the real-Qdrant integration tests—including the fixture CLI twice, changed-file incremental run, and scroll/source-line proof—were skipped. Do not treat those acceptance checks as passed.
- This sandbox's custom CPython 3.12.7 lacks `_ctypes` and `_sqlite3`; Sentence-Transformers and qdrant-client runtime imports fail here. Local model-weight integration was not run. The production container uses the official Python 3.12.7 slim base.

To run the live acceptance test when a disposable Qdrant endpoint and model weights are available:

```bash
cd backend
QDRANT_TEST_URL=http://localhost:6333 RUN_PHASE1_ACCEPTANCE=1 uv run --locked pytest tests/integration/test_cli_ingestion.py -q
```

## Next phase

Wait for the Phase 2 prompt. Do not add API ingestion, retrieval, generation, or evaluation behavior as part of Phase 1.
