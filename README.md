# Codebase RAG Engine

A production-oriented codebase question-answering service built in phases. Phase 0 established infrastructure, configuration, readiness checks, structured logging, the error contract, and async migrations. Phase 1 adds GitHub repository ingestion with deterministic chunking, local embeddings, sparse and dense Qdrant vectors, and incremental updates. Phase 2 adds a commit-pinned golden retrieval dataset and a dense baseline. Phase 3 adds tenant-scoped dense/sparse RRF retrieval, local or optional Cohere reranking, deterministic query analysis, and an exact dense/hybrid/reranked A/B benchmark. Phase 4 adds cited answer generation over SSE. Phase 5 adds dev-only confidence calibration, mode-aware refusal guardrails, strict citation retry, and an optional RedisVL semantic answer cache with C8 isolation. Phase 6 adds PostgreSQL persistence, an ARQ ingestion worker, and authenticated repository-management APIs. Phase 7 adds the Flask 3.1.3 commit-pinned golden set, persisted evaluation runs/results, an ARQ evaluation worker, and RAGAS faithfulness/context-recall scoring. Phase 8 adds a pinned Next.js App Router and TypeScript frontend for streamed chat, repository management, source inspection, feedback, telemetry, and evaluation history; a server-only streaming API proxy; and a non-root standalone frontend container. Phase 9 hardens rate limits and request bounds, adds low-cardinality Prometheus metrics, frontend security headers, async HTTPX SSE load and clean-clone smoke scripts, expanded CI, and saved-JSON evaluation report rendering.

## Requirements

- Docker Engine and Docker Compose v2 (`docker compose`)
- Python 3.12 for local backend development
- uv 0.13.14 for the locked Python environment
- Node.js 22.22.3 and npm 10.9.8 for local frontend development
- GNU Make and `curl` for the documented commands

## Start the local stack

```bash
cp .env.example .env
make up
make ps
curl -i http://localhost:3000
curl -i http://localhost:8000/health/live
curl -i http://localhost:8000/health
```

`make up` builds the backend, frontend, and Qdrant health-probe images; starts PostgreSQL 16, Redis Stack, Qdrant, the API, worker, and frontend; waits for healthchecks; and runs `alembic upgrade head` before Uvicorn starts. The Next.js standalone server listens on port 3000. Its Node-runtime `/api/proxy/*` route calls the internal backend service and streams responses through without buffering. `BACKEND_URL` and `BACKEND_API_KEY` are server-only; set the server-only `BACKEND_API_KEY` to one value included in `API_KEYS` when backend authentication is enabled. This is service-to-service authentication only: the proxy exposes those capabilities to its callers, so put the frontend behind an external user-authentication/authorization boundary before exposing it to untrusted users. The readiness endpoint reports Postgres, Redis (including the RediSearch module) and Qdrant independently; it returns HTTP 503 if any check fails.

The example credentials in `.env.example` are for a disposable local stack only. Replace them before exposing any service. The backend uses a non-root UID and includes Git for later ingestion phases. The shared `./data:/data` mount lets the API and worker import/archive an existing legacy JSON registry; on Linux, if `data/repo_registry.json` exists, ensure the host `data/` directory is writable by container UID 10001 for the archive rename. Model weights and repository checkouts use their named volumes. `make down` preserves named volumes; `make clean` stops services and clears local Python test/lint caches without deleting database or repository data.

For source-mounted development with Uvicorn and Next.js reload:

```bash
make dev
```

The frontend development server binds to `0.0.0.0:3000` and permits the Arena preview host `*.e2b.app`. The server-side proxy target stays on the Compose network; browser code always calls same-origin `/api/proxy/*` paths.

For local frontend development outside Compose, use Node.js 22.22.3 and npm 10.9.8:

```bash
cd frontend
npm ci
cp .env.example .env.local
# In .env.local, set BACKEND_URL=http://localhost:8000 and BACKEND_API_KEY to one value from API_KEYS, if auth is enabled.
npm run dev
```

## Local backend checks

Run from the repository root after installing uv 0.13.14 and copying `.env.example` to `.env`:

```bash
make lint
make fmt-check
make typecheck
make migrate
make test
```

`make test` starts the Compose Postgres, Redis Stack, and Qdrant services and runs the full unit and integration suite against them. The containers remain running; use `make down` when finished. The local `.env` URLs use `localhost` and the published ports. Compose overrides those URLs to use service DNS names inside the containers. To inspect the migration head in the running stack:

```bash
docker compose exec backend alembic current
```

## Phase 8: frontend verification and Compose smoke test

Run the pinned frontend checks from `frontend/`:

```bash
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run check:client-secrets
```

The Vitest suite covers byte-split POST-SSE parsing (CRLF/LF, multiline data, heartbeats, split UTF-8, abort, and EOF), C9 order/shape and missing-`done` handling, citation-marker transformation outside code nodes, API error mapping, and URL validation. The client-bundle check rejects server-only proxy configuration markers in `.next/static`.

To build/start the whole Compose stack and verify the page, security headers, backend liveness proxy, and authenticated repository-list proxy, run `./scripts/compose-smoke.sh`. It requires Docker Compose v2 and a configured local `.env`; it leaves the stack running. `./scripts/clean_clone_smoke.sh` is the fresh-clone path: it creates `.env` from `.env.example` only when absent, builds and starts Compose with the optional local reranker disabled for the smoke boot, checks frontend/proxy behavior, and leaves services running. Both scripts retain named volumes; stop services with `docker compose down`. For a manually started stack, `cd frontend && npm run smoke:compose` runs the HTTP checks against port 3000 (override with `FRONTEND_SMOKE_URL` or `FRONTEND_PORT`).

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

## Phase 2: retrieval measurement

The original dense baseline now runs against the Phase 7 `evals/golden_dataset.json`: 50 questions pinned to Flask 3.1.3 (30 dev, 20 held-out test), including location, explanation, cross-file, configuration, and unanswerable cases. Evidence paths and inclusive 1-based ranges are checked at the pinned commit with `git show`; the canonical dataset SHA-256 is `38946dfc0d009f20f01e6075197c417bdbcc0d86fc45e1a854f55470d79dcf37`. All gold entries remain `reviewed: false`; see the Phase 7 note below before treating labels as verified.

Validate the dataset and run the deliberate invalid-path/range demonstration without starting Qdrant or loading a model. Point the commands at a local checkout containing the pinned Flask commit:

```bash
python scripts/validate_dataset.py --repository /path/to/flask-checkout
make eval-validate EVAL_REPO_ROOT=/path/to/flask-checkout
make eval-demo-broken EVAL_REPO_ROOT=/path/to/flask-checkout
```

For a live measurement, configure `.env`, start Postgres/Redis/Qdrant, apply migrations, and ensure the configured embedding model is available. The pinned script performs a full index of the exact Flask commit and never follows a moving branch:

```bash
make migrate
cd backend
uv run --locked python ../scripts/ingest_pinned_dataset.py
cd ..
make eval-validate
```

The Make targets resolve pinned Git spans from `EVAL_REPO_ROOT`, defaulting to `data/repos/624472f2-43b0-50ba-9afc-4ca2e5fbbff6` relative to `backend/` (that is, `backend/data/repos/...` from the repository root). Override `EVAL_REPO_ROOT` if `REPOS_DIR` is configured elsewhere.

The benchmark defaults to the dev split, exact dense search, `k=5`, and a Qdrant limit of 10; it writes an atomic JSON report with canonical dataset/code hashes, the full relevant configuration, per-question ranks and metrics, and p50/p95 total latency:

```bash
make eval
```

`make eval` runs the identical fixed configuration twice and compares dataset/code/config, rankings, and metrics while deliberately excluding elapsed times. Reports are written to `evals/results/` and are ignored by Git. For a one-time held-out report, use `--split test` only after dev decisions are frozen; do not tune models, prompts, cutoffs, or retrieval settings against test results:

```bash
cd backend
uv run --locked python -m app.evaluation.cli run --repo-root data/repos/624472f2-43b0-50ba-9afc-4ca2e5fbbff6 --split test --output ../evals/results/test-final.json
```

The Phase 2 baseline remains available for dense-only reproducibility. Phase 3 adds a separate hybrid/rerank comparison command. It evaluates identical dev and held-out test questions with exact Qdrant search, bypasses caches, fixes the returned evaluation window at 10 chunks regardless of serving `FINAL_K`, reports span recall@1/3/5/10, MRR, nDCG@10 and per-stage p50/p95, saves JSON to `evals/results/phase3-ab.json`, and prints a Markdown comparison. The report is rendered into `docs/eval-report.md` only by reloading that saved JSON; no test-set tuning is provided.

```bash
python scripts/run_benchmark.py --repo-root backend/data/repos/624472f2-43b0-50ba-9afc-4ca2e5fbbff6 --modes dense,hybrid,hybrid_rerank --splits dev,test
```

Hybrid search embeds each query once, uses the shared sparse-code tokenizer, fuses dense and sparse Qdrant prefetches with RRF, and applies the same mandatory repository filter inside both prefetches. Only an explicit language phrase can add a metadata filter; symbol hints augment sparse query terms, and path hints never hard-filter. The query-history condensor is off by default and is invoked only when history is supplied. `hybrid_rerank` never silently falls back when `RERANKER_ENABLED=false`; it raises C10 `reranker_disabled` with HTTP 400. Configure `RERANKER_PROVIDER=cross_encoder` for the local lifespan-loaded model or `RERANKER_PROVIDER=cohere` with `COHERE_API_KEY` for Cohere.

The dense baseline integration test remains opt-in against a real Qdrant service:

```bash
cd backend
QDRANT_TEST_URL=http://localhost:6333 uv run --locked pytest tests/integration/test_evaluation_qdrant.py -q
```

## Phase 4: grounded answer streaming

`POST /query` returns a grounded answer as server-sent events. The repository must already be registered and indexed; unknown repositories return JSON 404 and registered-but-unindexed repositories return JSON 409 before an SSE response begins. The request accepts a UUID `repo_id`, non-empty `query`, `mode` (`dense`, `hybrid`, or `hybrid_rerank`, default `hybrid_rerank`), optional `top_k`, `use_cache` (default `true`), and up to six `{user, assistant}` history turns.

Configure the OpenAI-compatible endpoint with `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_TIMEOUT_SECONDS`. The example defaults to a local Ollama OpenAI-compatible endpoint. Once the app and configured model are available, invoke the endpoint with `curl -N` to keep the event stream open:

```bash
curl -N -H 'Content-Type: application/json' \
  -d '{"repo_id":"<indexed-repo-uuid>","query":"Where is authentication checked?","mode":"hybrid_rerank"}' \
  http://localhost:8000/query
```

C9 success events are ordered `meta`, zero or more `token`, `citations`, `telemetry`, and `done`; mid-stream failures end with `error`. The response disables proxy buffering, sets `Cache-Control: no-cache`, and sends a comment heartbeat every 15 seconds. Disconnecting cancels upstream generation and records a partial query. Phase 4 introduced injectable guardrail/cache/logger boundaries; Phase 5 wires the confidence policy and optional RedisVL cache; Phase 6 wires PostgreSQL query logging. Unit tests use scripted fakes rather than calling a live LLM provider.

## Phase 5: calibrated guardrails and semantic answer cache

The guardrail uses a confidence signal appropriate to each retrieval mode: dense cosine similarity for `dense`, an independent top-dense cosine score for `hybrid` (never the RRF rank score), and the top reranker probability for `hybrid_rerank`. It refuses missing or invalid confidence scores. If `GUARDRAIL_CALIBRATION_PATH` is absent, startup logs a warning and uses conservative fallback thresholds (`0.75`, `0.75`, and `0.5` respectively); those defaults are not calibration results. A present but malformed calibration artifact fails startup. Set `GUARDRAIL_STRICT_REGENERATION_ENABLED=true` to permit one stricter citation retry after an answer lacks a valid source citation; the first attempt is withheld, and a second invalid attempt is refused.

Calibrate only after a complete Phase 3 A/B artifact has been saved for all three modes and both dataset splits. The threshold selection maximizes answerability F1 using **dev scores only**, subject to `GUARDRAIL_FALSE_REFUSAL_CAP`; the already-selected thresholds are then reported against held-out test scores. The command records dataset/benchmark digests and Git provenance, writes the artifact atomically, and defaults to `evals/results/phase3-ab.json` and `evals/calibration.json`:

```bash
# From the repository root; requires the live Qdrant/model benchmark environment.
python scripts/run_benchmark.py --repo-root backend/data/repos/624472f2-43b0-50ba-9afc-4ca2e5fbbff6 --modes dense,hybrid,hybrid_rerank --splits dev,test
cd backend
uv run --locked python ../scripts/calibrate_threshold.py --false-refusal-cap 0.05
```

The semantic cache is enabled by default and requires Redis Stack with RediSearch. It stores only completed answers with valid citations that pass grounding checks, and only when the request is standalone and not refused. A hit must match repository, indexed commit, retrieval mode, prompt version, embedding model/dimension, LLM model, reranker identity where applicable, and explicit code-language hint. Query history and `use_cache=false` bypass both lookup and storage. The original query embedding is still computed before lookup; a hit skips rewrite, retrieval, guardrail evaluation, and model generation. `SEMANTIC_CACHE_TTL_SECONDS` defaults to 86400 and `SEMANTIC_CACHE_MAX_COSINE_DISTANCE` defaults to 0.15. A negation-polarity check rejects close vector matches that invert explicit negation. Cache failures degrade to misses rather than failing answer generation.

With a running API and indexed repository, measure one verified cold miss followed by repeated cited warm hits. The first request must not already be cached. This prints measured wall/cache timings and client hardware; redirect it to an ignored `evals/results/*.json` path if you want to retain the run:

```bash
cd backend
uv run --locked python ../scripts/cache_latency.py \
  --repo-id <indexed-repo-uuid> \
  --query "Where is authentication checked?" \
  --mode hybrid_rerank --warm-samples 5 \
  > ../evals/results/cache-latency.json
```

No `evals/calibration.json`, live cache-latency report, or live LLM/cache result is included in this checkout; thresholds and latency claims remain unmeasured until those commands run against the real services.

## Phase 6: persistence, background ingestion, and repository management

Phase 6 stores repository metadata, ingestion jobs, terminal query logs/feedback, and evaluation records in PostgreSQL. Alembic migration `0002_phase6_persistence` follows the empty baseline. The API lifespan and ARQ worker each create and dispose their own async database/session resources; the worker also loads its embedder once per process. Redis Stack database 0 is shared by RediSearch caching and ARQ, with the `cache:`, `arq:`, `lock:`, and `rl:` namespaces. The JSON repository registry is imported once from `DATA_DIR/repo_registry.json` and archived as `repo_registry.json.imported` after the transaction succeeds.

When `API_KEYS` contains one or more comma-separated keys, every route other than `GET /health` and `GET /health/live` requires the `X-API-Key` header. An empty value is accepted only when `APP_ENV=development`; startup rejects an empty key list in every other environment. Set `APP_ENV` and `API_KEYS` before deploying. The Next.js proxy adds its server-side key to browser requests, so it is a trusted application boundary—not per-user authentication. Do not expose the frontend/proxy to untrusted users unless it is protected by an external authentication/authorization layer. API errors retain the C10 `{error:{code,message,request_id}}` body. Query logging writes completed, refused, error/partial, and interrupted query outcomes at the stream boundary; a log-write failure is logged and counted without breaking the SSE response.

Management endpoints:

- `POST /repos/ingest` — validate/register a GitHub URL and enqueue ingestion; returns HTTP 202 with `job_id` and `repo_id`.
- `GET /jobs/{job_id}` — poll status, bounded progress, indexed SHAs, sanitized errors, and result.
- `GET /repos` and `GET /repos/{repo_id}` — list/detail repository and job state.
- `POST /repos/{repo_id}/sync` — enqueue an incremental sync; set `force_full` to request a full reindex.
- `GET /repos/{repo_id}/chunks/{chunk_id}` — return a tenant- and revision-checked chunk excerpt rebuilt from the indexed Git commit, never from a caller-supplied filesystem path.
- `POST /feedback` — attach a helpfulness vote/comment to a query ID.
- `DELETE /repos/{repo_id}` — acquire the ingestion lease, then remove tenant-filtered Qdrant points, the checkout, cache entries, and cascading PostgreSQL records.
- `GET /metrics` — authenticated Prometheus counters/histograms with fixed low-cardinality labels, query-stage timings, rate-limit outcomes, query-log failures, and the configured ARQ queue-depth gauge.

The Redis key `lock:ingest:{repo_id}` with a unique owner token is the concurrency authority for enqueue, worker execution, and deletion. A worker renews its lease while work is running, reports progress at most once per second, has one configured attempt, and updates the successful job plus `Repo.last_indexed_sha` in one transaction. Failed work leaves the indexed SHA unchanged; failure messages are sanitized. Incremental runs diff the prior indexed SHA against the fetched HEAD, treat renames as delete-old/add-new, fall back to a full reindex with a recorded reason when diffing fails, and force full reindex when the embedding model or chunker version changes. On success, stale semantic-cache revisions are purged best-effort.

A complete local verification run uses the pinned Compose services and executes both unit and integration tests:

```bash
cp .env.example .env
# Set API_KEYS in .env before exposing the API.
make migrate
make test
```

`make test` starts/waits for Postgres, Redis Stack, and Qdrant, enables the Phase 6 integration test, points the existing Qdrant integration tests at the Compose service, and runs the full pytest suite. The integration test performs Alembic upgrade against the real Postgres service and exercises concurrent enqueue, rollback atomicity, query logging/feedback, eval persistence, tenant-scoped Qdrant cleanup, and relational cascades; unit tests use fakes for model and external calls. `make test-integration` runs only integration tests. Both targets require Docker Compose and a local `.env`; the services remain running afterward.

Example ingest, query, cache, and sync flow (export `API_KEY` from your local secret manager first; copy the returned IDs into the later commands):

```bash
export API_URL=http://localhost:8000
curl -fsS -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"url":"https://github.com/owner/repository","force_full":false}' \
  "$API_URL/repos/ingest"

# Poll the returned job_id until status is succeeded, then use the returned repo_id.
curl -fsS -H "X-API-Key: $API_KEY" "$API_URL/jobs/<job_id>"
curl -N -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"repo_id":"<repo_id>","query":"Where is authentication checked?","mode":"hybrid_rerank","use_cache":true}' \
  "$API_URL/query"

# Repeat the same standalone query to exercise a warm semantic-cache hit.
curl -N -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"repo_id":"<repo_id>","query":"Where is authentication checked?","mode":"hybrid_rerank","use_cache":true}' \
  "$API_URL/query"

# After pushing a source change to GitHub, enqueue a sync and poll its returned job_id.
curl -fsS -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"force_full":false}' "$API_URL/repos/<repo_id>/sync"
curl -fsS -H "X-API-Key: $API_KEY" "$API_URL/jobs/<sync_job_id>"

# Query again after success; the indexed commit changes and old-revision cache entries are purged.
curl -N -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"repo_id":"<repo_id>","query":"Where is authentication checked?","mode":"hybrid_rerank","use_cache":true}' \
  "$API_URL/query"
```

No API, model, or live-service curl flow is claimed as verified unless it has actually been run against a configured deployment.

## Phase 7: commit-pinned Flask evaluations

The fixed v1 dataset is `evals/golden_dataset.json`: 50 stratified questions (30 dev, 20 test) for Flask 3.1.3 at commit `22d924701a6ae2e4cd01e9a15bbaf3946094af65`. It includes location, explanation, cross-file, configuration, and unanswerable items, plus three prompt-injection probes. **All 50 entries currently have `reviewed: false`; their labels are not human-verified.** The validator reports this state explicitly and never changes it.

Validate every gold path and inclusive line span against a local checkout containing the pinned commit:

```bash
python scripts/validate_dataset.py --repository /path/to/flask-checkout
```

After starting the local stack, applying migrations, and indexing the fixed revision with the pinned-ingestion script, enqueue an evaluation. The repository must already be registered at the dataset's exact commit:

```bash
make migrate
cd backend
uv run --locked python ../scripts/ingest_pinned_dataset.py
```

With `API_KEYS` configured, the persisted API is authenticated:

```bash
curl -fsS -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"repo_id":"<pinned-repo-uuid>","split":"dev","mode":"hybrid_rerank"}' \
  http://localhost:8000/evals
curl -fsS -H "X-API-Key: $API_KEY" \
  http://localhost:8000/evals/<run-id>
```

`GET /evals?repo_id=<uuid>&limit=50` returns a newest-first history bounded to at most 100 runs (without embedding per-question rows); `GET /evals/{run_id}` returns the selected run and its persisted results. The worker bypasses answer caching, stores an ordered per-question retrieval/answer result and RAGAS faithfulness/context-recall scores, and updates durable progress with each saved question. Configure the separate judge through `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`, and the bounded `EVAL_*` concurrency, timeout, and retry settings. Unanswerable questions keep context recall null as not applicable; judge failures remain null with a reason rather than being converted to zero. Aggregate results include `manual_review_required`, `reviewed_question_count`, and `unreviewed_question_count`; do not use this dataset as human-verified ground truth until its entries have actually been reviewed.

A live retrieval benchmark needs Qdrant, the configured embedding/reranker resources, and an indexed pinned checkout. The evaluation API/worker also needs Postgres and Redis. Do not generate or report synthetic benchmark/calibration metrics when those services are unavailable. `docs/PROGRESS.md` records the checks run and the remaining live acceptance requirements.

## Phase 8: web workbench

The Next.js App Router frontend is served on port 3000 and communicates with the backend only through the Node-runtime `/api/proxy/[...path]` route. `BACKEND_URL` and `BACKEND_API_KEY` are server-only. The proxy forwards API methods, encoded path segments, query strings, and request streams; it injects `X-API-Key` from `BACKEND_API_KEY`, disables fetch caching, and returns the upstream response body stream and SSE headers without buffering. Browser requests use relative same-origin `/api/proxy/*` URLs. The only `NEXT_PUBLIC_*` setting is the non-secret display name.

The chat uses `fetch` POST streaming with a tested incremental SSE parser, validated C9 event ordering, RAF-batched token rendering, stop/retry/feedback controls, and Markdown sanitization without raw HTML. Citation chips are generated only from Markdown text nodes (never inline/fenced code) and open the backend's `GET /repos/{repo_id}/chunks/{chunk_id}?context_lines=15` endpoint. The drawer displays server-returned 1-based line numbers and highlights `is_chunk_line` ranges. Repository job polling begins at two seconds, backs off after request failures, is capped at 150 attempts, and is cancelled on unmount. Evaluation history uses the bounded `GET /evals` summary endpoint and fetches question rows only for the selected run.

The frontend image uses a multi-stage Node 22.22.3 build, Next standalone output, and runtime UID/GID 10001. `make up` builds and healthchecks it with the existing Compose stack. No generated or simulated evaluation scores are included; null metrics remain unavailable and the dashboard warns that the 50 pinned gold labels are currently unreviewed.

## Phase 9: hardening, observability, and CI

### Rate limits and request bounds

Redis-backed fixed-window limits apply to `POST /query`, `POST /repos/ingest`, `POST /repos/{repo_id}/sync`, and `POST /evals`. Each action has independent settings: `RATE_LIMIT_WINDOW_SECONDS` (60), `RATE_LIMIT_QUERY_REQUESTS` (60), `RATE_LIMIT_INGEST_REQUESTS` (10), and `RATE_LIMIT_EVAL_REQUESTS` (5). Both counters are consumed atomically for the action: one hashed API-key identity and one normalized socket-peer IP. Redis keys use `rl:`; raw keys and addresses are not stored. A quota response is HTTP 429 with C10 error code `rate_limited` and a `Retry-After` header. If Redis cannot make an authoritative decision, the request fails closed with C10 `rate_limit_unavailable` / HTTP 503.

The service does **not** trust `X-Forwarded-For` or other client-supplied forwarded-IP headers. Behind a reverse proxy, the backend sees the proxy peer address; API-key quotas still distinguish keys, while callers sharing a proxy/key also share the relevant quota. Configure per-client API keys or raise documented limits for a shared frontend proxy; do not enable forwarded headers without a deliberately configured and documented trusted-proxy chain.

`MAX_REQUEST_BODY_BYTES` defaults to 1,048,576 bytes and `MAX_QUERY_STRING_BYTES` to 4,096 bytes. Raw bodies and query strings are bounded before JSON parsing/routing and oversized input returns a C10 413/414. `POST /query` also retains its 2,000-character query cap, six-turn history maximum, 4,000 characters per user/assistant message, and 16,000 total history characters. Evaluation-history and chunk-context query parameters remain explicitly bounded by their schemas.

CORS accepts only configured explicit HTTP(S) origins without paths, user-info, or wildcard `*`; methods are limited to GET/POST/DELETE and browser headers to `content-type`, `x-api-key`, and `x-request-id`. API credentials are not allowed with wildcard origins. The frontend adds CSP, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Opener-Policy`, and DNS-prefetch controls; production responses add HSTS. The server-only `/api/proxy/*` route remains the only browser-to-backend path.

### Metrics, operations, and load testing

`GET /metrics` is authenticated and exports Prometheus counters/histograms for terminal query outcomes, bounded stage/total durations, semantic-cache outcomes, rate-limit decisions, and query-log write failures, plus an ARQ queue-depth gauge and scrape-failure counter. Labels are static operation/outcome values only: no repository, query, API-key, request-ID, file-path, or user labels are emitted. Queue depth is refreshed with Redis `ZCARD` against the pinned ARQ sorted-set queue on scrape, avoiding a full job-record scan; a failed Redis scrape clears the gauge and increments a safe counter while preserving the metrics response.

For a bounded async HTTPX SSE load test against a test deployment and indexed repository:

```bash
export EVAL_REPO_ID=<indexed-repo-uuid>
export BACKEND_API_KEY=<key-if-required>
QUERY_LOAD_TEST_URL=http://localhost:8000/query make query-load-test
# Or tune with LOAD_TEST_REQUESTS=5 LOAD_TEST_CONCURRENCY=2.
```

The script consumes each SSE stream asynchronously, prints status and measured client latency summaries only (not query or answer text), and sets `use_cache=false`. It invokes the configured retrieval and generation services, so run it only against an approved test instance and choose request/concurrency counts within the configured Redis quotas. It does not synthesize performance data and is not part of unit tests.

`./scripts/clean_clone_smoke.sh` bootstraps a missing local `.env` from `.env.example`, builds/starts Compose, and checks frontend security headers, the server-side liveness proxy, and repository API. It skips the optional local reranker for that boot but still needs the configured embedding model download/cache. It leaves services running; `docker compose down` stops them without deleting named volumes. It is intended for a fresh checkout and requires Docker Compose v2 plus Node.

CI runs pinned backend Ruff lint/format (including root scripts), mypy, unit tests, real Postgres/Redis Stack/Qdrant integration tests, frontend lint/typecheck/tests/build/audit, Docker/Compose builds, a clean-clone Compose smoke, and the evaluation gate. The clean-clone job starts the full stack from a fresh `.env.example` copy with the optional local reranker disabled, then checks frontend security headers and the server-side backend proxy; the embedding model still must download or be available in the CI cache. The offline evaluation gate validates the pinned dataset and source spans, and optionally validates completeness/provenance of a stored schema-2 report; it does not invent score thresholds, run a live LLM, or claim labels are human-reviewed. The current 50 gold entries remain `reviewed: false`.

Run the offline gate locally against a checkout containing the pinned Flask commit; add `--report` only when validating a previously saved schema-2 benchmark artifact:

```bash
make eval-gate EVAL_REPO_ROOT=/path/to/flask-checkout
python scripts/eval_gate.py \
  --repository /path/to/flask-checkout \
  --report evals/results/phase3-ab.json
```

### Saved benchmark tables

Live benchmark JSON in `evals/results/` is the sole source for the retrieval table. Reports store dataset ID/version/hash, fixture commit, code hash/commit, runtime hardware metadata, exact-search/configuration details, rows and latency samples. Once a real benchmark result exists, render the Markdown from that stored file:

```bash
make eval-render
# Or: python scripts/render_eval_report.py --json evals/results/phase3-ab.json --output docs/eval-report.md
```

The renderer never reruns retrieval. It fails if the saved report or required dataset/hardware provenance is missing. `docs/eval-report.md` intentionally contains no measured values until a live `evals/results/phase3-ab.json` is available; do not create synthetic reports or describe unreviewed labels as verified ground truth.

The API retains the existing route contracts `POST /repos/ingest` and `POST /evals`; no implicit aliases for `/ingest` or `/evals/run` were added. See Phase 9 Decisions in `docs/PROGRESS.md` for the routing, trusted-peer, memory, and evaluation-gate choices.

## Phase 0 endpoints

- `GET /health/live`: process liveness only; makes no service calls.
- `GET /health`: concurrent, two-second bounded checks for Qdrant, Redis + RediSearch, and Postgres.

All API errors follow contract C10, for example: `{"error":{"code":"internal_error","message":"Internal server error","request_id":"e9b7a0c5-09c6-4e6c-91dd-93e9a78b38b0"}}`. The `X-Request-ID` header is accepted only when it matches the safe request-id pattern; otherwise the service creates a UUID4.

See [docs/architecture.md](docs/architecture.md) and [docs/PROGRESS.md](docs/PROGRESS.md) for Phase 0 decisions, versions, verification, and limitations.
