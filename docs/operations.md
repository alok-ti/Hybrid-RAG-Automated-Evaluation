# Operations and resource sizing

## Process ownership and shutdown

The FastAPI process creates one lifecycle-owned async SQLAlchemy engine/session factory, ARQ enqueue pool, Qdrant client, Redis client, embedding model, configured reranker, optional history-condensor client, OpenAI-compatible client, query services, rate limiter, and process-local metrics registry. `AsyncExitStack` registers close callbacks immediately after resource creation and releases them in reverse construction order, including when startup fails. The lifespan clears resource references from `app.state` on shutdown after the stream-serving scope ends.

The ARQ worker is a separate process with its own engine, worker session factory, Redis client, Qdrant client, embedder, and optional answer-cache wrapper. It loads its embedder once per worker process, runs one job concurrently (`max_jobs=1`), and closes the resource stack and removes its context references at shutdown. Worker and API processes do not share Python model objects.

Local embedding and CrossEncoder loads, tokenization, and synchronous model inference run in worker threads rather than blocking the event loop. CrossEncoder inference uses a bounded semaphore; the configured `RERANKER_CONCURRENCY` defaults to one and is bounded to two. Cohere/LLM/Redis/Qdrant/ARQ clients use async APIs and their async close methods. Streaming response cleanup cancels the outstanding generation task, closes the upstream LLM stream, and writes a bounded partial-query record without swallowing cancellation. Git subprocesses run without a shell; timeout or cancellation kills the process group and awaits its exit.

## Memory planning

There is no measured memory budget checked into this repository. Do not treat model file sizes or benchmark timings as resident-memory measurements. The process memory requirement depends on the exact model revisions, CPU/GPU runtime, request concurrency, allocator behavior, Python/native libraries, and container limits.

Plan per-process rather than assuming models are shared:

- Each API replica loads one embedding model and, when enabled, one local reranker. Each worker process loads a separate embedding model. OS page cache, the on-disk `MODEL_CACHE_DIR`, and process RSS are different quantities; do not count model-cache disk bytes as guaranteed free RAM.
- A useful capacity estimate is `API replicas × (API baseline + embedder + optional reranker + peak request working set) + worker processes × (worker baseline + embedder + one active job working set) + service/runtime overhead`. Obtain each term from the deployment's observed RSS under the actual model/configuration; this is a planning equation, not a measured claim.
- Query context is bounded by `CONTEXT_MAX_TOKENS`; request bodies are buffered only up to `MAX_REQUEST_BODY_BYTES` (default 1 MiB), query strings to `MAX_QUERY_STRING_BYTES` (default 4 KiB), and history to six turns / 16,000 combined characters. These caps reduce but do not eliminate native model working memory.
- Git clone controls default to `MAX_REPO_MB=500`, `MAX_FILES=20000`, `MAX_FILE_BYTES=2000000`, and `GIT_TIMEOUT_SECONDS=180`. Over-limit or failed checkouts are removed best-effort. The temporary clone and Git object database still consume disk up to the configured size bound.
- The example Compose file does not set hard container memory limits. Operators should observe the real processes with `docker compose stats` during model startup and peak query/ingest/evaluation workloads, set platform-appropriate memory reservations/limits, and retain headroom for Postgres, Redis Stack, Qdrant, Node, and the OS. No generic RSS value is asserted here.

If a deployment cannot reserve memory for the local CrossEncoder, `RERANKER_ENABLED=false` avoids loading it, but hybrid-rerank requests will correctly fail with C10 rather than silently changing retrieval behavior. `RERANKER_PROVIDER=cohere` moves reranking to a configured remote provider; it changes the trust/network profile and does not remove the need to measure the remaining API/worker memory.

## Rate-limit and proxy operations

`POST /query`, `POST /repos/ingest`, `POST /repos/{repo_id}/sync`, and `POST /evals` use separate fixed-window limits stored under Redis `rl:` keys. Both the hashed API key and hashed socket peer IP must remain within the configured action limit. Requests fail closed if Redis is unavailable. `Retry-After` is set to the remaining fixed-window duration for 429 responses.

Forwarded address headers are intentionally ignored. With a reverse proxy, the peer identity is the proxy address; users sharing one frontend proxy and one backend API key share the corresponding quotas. The application has no trusted-proxy allowlist or chain parser. If end-user IP limits are required, configure and document a trusted reverse-proxy boundary before adding forwarded-IP support; do not accept arbitrary client headers.

CORS origins are explicit HTTP(S) origins with no path and no wildcard. The backend allows only GET, POST, and DELETE, and only the configured content/API/request-ID headers. The frontend proxy sends browser calls to same-origin relative URLs and adds the server-only backend API key. That shared key authenticates the proxy to the backend, not individual browser users: protect the frontend and `/api/proxy/*` with an external authentication/authorization layer before exposing the deployment to untrusted users. Production Next responses use security headers; TLS termination and HSTS scope must be validated against the actual deployment hostname. Set `APP_ENV` to a non-development value and configure at least one `API_KEYS` entry; the backend refuses to start outside development with an empty key list.

## Observability

The authenticated `/metrics` endpoint uses process-local counters/histograms with static labels for query outcome, cache result, rate-limit action/result, and query stage. It never labels by repository, question, API key, request ID, or path. The ARQ queue-depth gauge is refreshed on scrape with Redis `ZCARD` against the configured ARQ sorted-set queue, avoiding a full job-record scan. If the Redis call fails, the gauge is cleared and a fixed scrape-failure counter increments. Process-local values reset on restart; aggregate across replicas in Prometheus rather than treating a single replica as global totals.

Metrics are operational signals, not evaluation results. Retrieval-quality and latency tables are generated only from stored `evals/results/*.json` benchmark reports. `scripts/render_eval_report.py` reloads that JSON and requires dataset/version/hash, fixture commit, code provenance, and runtime hardware metadata before writing Markdown. `scripts/eval_gate.py` checks dataset/source integrity and optional saved-report completeness; it has no fabricated score threshold and does not mark unreviewed labels as human-reviewed.

## Load test and smoke

The async HTTPX load test reads the full C9 stream using `AsyncClient.stream`, retains only status/timing/terminal-event metadata, and prints no answer text or API key. It disables semantic cache to exercise the retrieval/generation path. Use a test indexed repository and low concurrency within configured Redis quotas:

```bash
export EVAL_REPO_ID=<indexed-repo-uuid>
export BACKEND_API_KEY=<key-if-required>
QUERY_LOAD_TEST_URL=http://localhost:8000/query \
  LOAD_TEST_REQUESTS=5 LOAD_TEST_CONCURRENCY=2 make query-load-test
```

The request reaches the configured generation provider; this harness is not an offline unit test. Run it only where LLM usage is approved. Its displayed values are computed from that particular run and must not be copied into benchmark documentation unless preserved with the relevant report provenance.

For a fresh checkout, `scripts/clean_clone_smoke.sh` copies `.env.example` to `.env` if absent, builds and starts the Compose stack, and checks the frontend page/security headers, backend liveness through the same-origin proxy, and repository-list API. It disables the optional local reranker only for that Compose invocation; the embedding model still has to be downloaded or already present in the named cache volume. Services are left running and named volumes are retained. The standard `scripts/compose-smoke.sh` uses the caller's configured `.env` unchanged.
