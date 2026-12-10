# Architecture — Phase 1

## Scope

Phase 0 provides infrastructure and application foundations; Phase 1 adds repository ingestion through a CLI only. The backend still exposes health probes and common error handling, but does not add an ingestion API, retrieval/search endpoint, LLM workflow, or evaluation workflow. Those remain later-phase work.

## Services

- **Postgres 16.6** stores future relational metadata. The only bootstrap SQL enables `pgcrypto`; application tables are migration-owned. No pgvector extension is used.
- **Redis Stack Server 7.4.0-v8** is bound to database 0. The readiness probe issues `MODULE LIST` and requires a module named `search`, in addition to confirming Redis responds. Future keys are partitioned by `cache:`, `arq:`, `lock:`, and `rl:` prefixes.
- **Qdrant v1.12.1** is the vector store. Vectors are not stored in Postgres. The ingestion CLI maintains one model-and-dimension-specific collection with named dense cosine vectors and sparse BM25 vectors using Qdrant IDF. Payload indexes cover tenant `repo_id`, path, language, symbol kind, and test status.
- **FastAPI backend** uses async SQLAlchemy/asyncpg, the async Qdrant client and `redis.asyncio`. Lifespan owns the clients and engine; no connection is created at module import. The backend image runs as UID 10001 and includes pinned Git.
- **Ingestion CLI** accepts strict HTTPS GitHub repository URLs, performs bounded shallow Git operations, filters and chunks tracked files, and writes dense/sparse Qdrant points. A local JSON `FileRepoRegistry` records the last successfully indexed SHA. Local Git paths are disabled unless `ALLOW_LOCAL=1` is explicitly set for fixture testing.
- **Idle worker** shares the backend image and exits cleanly on container stop. ARQ task processing remains deferred.

## Ingestion pipeline

`python -m app.ingestion.cli index URL` normalizes the GitHub URL and derives the C3 UUIDv5 identity. Git is invoked without a shell, with protocol restrictions, hooks disabled, a hard timeout, shallow fetches, and verified checkout paths. The first run, an explicit `--force-full`, or a model/chunker version change uses a full tree; otherwise the pipeline diffs the saved SHA and processes only added/modified paths plus deletions. Diff failures safely fall back to a full tree.

Files are filtered for unsafe/generated/lock/environment/private-key paths, secrets, binary data, and configured size limits. Tree-sitter handles supported code grammars; Markdown parsing preserves heading context and fenced blocks; fallback chunking covers unknown extensions and parse failures. Chunk ranges are 1-based and inclusive. The configured Sentence-Transformers tokenizer counts the complete header-plus-text input, and oversized chunks are split or rejected rather than truncated. Model loading, tokenization, inference, sparse hashing, source reads, and chunk parsing run outside the event loop.

Each file is upserted idempotently using deterministic point UUIDs and both dense and BLAKE2b-hashed sparse vectors. New points are upserted before stale point IDs are deleted. All Qdrant scroll and path-deletion operations include a mandatory repository filter. Only after the full indexing and cleanup succeeds does `FileRepoRegistry` atomically replace its JSON file with the new indexed SHA, model, and chunker version.

## Readiness and logging

`/health/live` is a process-only liveness probe. `/health` starts all three dependency checks concurrently and applies a two-second timeout to each. Its response includes `ok`, `latency_ms`, and an error when a dependency is unavailable. It returns 200 only when all checks pass; otherwise it returns 503. Redis readiness also rejects a plain Redis server without RediSearch.

A pure ASGI request-id wrapper is outside the FastAPI middleware stack so the ID remains bound while framework handlers produce error responses. A safe incoming `X-Request-ID` is retained; unsafe values are replaced with UUID4. The ID is returned in the response header and merged into structlog JSON events through contextvars.

Application errors, validation errors, HTTP errors, and unexpected errors use contract C10. Unexpected exceptions are stack-trace logged and return a generic message. Dependency errors are reported by exception type rather than raw exception text to reduce the risk of logging connection credentials.

## Configuration and secrets

Pydantic Settings loads the repository-root `.env` (Compose supplies variables from its `env_file`). Database, Redis, and Qdrant URLs and all API keys are `SecretStr`. `DATABASE_URL` must use `postgresql+asyncpg`; `REDIS_URL` must address database 0; `EMBEDDING_DIM` and ingest limits are positive; wildcard CORS is rejected whenever API keys are configured. FastAPI's CORS middleware uses the configured comma-separated origins without credentialed wildcard access. There are no production secrets in the repository.

## Migrations

Alembic was initialized from its installed async template. The async environment reads the database URL from Settings. Revision `0001_baseline` intentionally has no schema changes. Future tables are introduced in later phases through migrations.

## Image and healthcheck decisions

All service image tags are pinned. The upstream pinned Qdrant v1.12.1 Dockerfile uses `debian:12-slim` and installs `ca-certificates`, `tzdata`, and `libunwind8`; it does not provide curl or bash. The Qdrant service therefore builds a tiny derivative image that copies the BusyBox binary from the pinned `busybox:1.36.1` image and uses its `wget` applet to probe Qdrant's `/healthz` endpoint. The endpoint is covered by the pinned Qdrant source's Kubernetes health tests (`/healthz` and `/livez`). The official Postgres image provides `pg_isready`; Redis Stack includes its Redis CLI and the Ubuntu-based image provides `grep` for the module healthcheck.

- Qdrant image source: <https://github.com/qdrant/qdrant/blob/v1.12.1/Dockerfile>
- Qdrant health endpoint test: <https://github.com/qdrant/qdrant/blob/v1.12.1/tests/openapi/test_k8s_health.py>
- Redis Stack image entrypoint: <https://github.com/redis-stack/redis-stack/blob/master/etc/scripts/entrypoint.sh>

## Shared contracts

Phase 0 defines the C1 enums, C10 error response, Redis DB 0 constraint, and lifecycle-safe clients. Phase 1 implements C2 1-based inclusive lines, C3 normalized-URL repository UUIDs, C4 model/dimension-specific collection naming, C5 chunk payload, C6 deterministic point UUIDs, C7 mandatory repository filters, and the C11 RepoRegistry API through atomic `FileRepoRegistry`. C8 cache dimensions and C9 SSE ordering remain reserved for later phases.
