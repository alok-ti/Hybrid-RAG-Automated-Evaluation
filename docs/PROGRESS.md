# Project Progress

## Phase status

### Phase 0 — Foundation (implemented; CI container and integration checks pass; local edge cases pending)

- [x] Created the Phase 0 repository and package skeleton.
- [x] Added pinned PostgreSQL 16, Redis Stack Server, Qdrant, backend, and idle-worker Compose services with named volumes and healthchecks.
- [x] Added Pydantic Settings with required service URLs, `SecretStr` values, positive numeric validation, Redis DB 0 enforcement, and CORS/API-key validation.
- [x] Added FastAPI liveness/readiness endpoints; readiness requires healthy Postgres, Redis + RediSearch, and Qdrant.
- [x] Added the C10 error schema, request-ID middleware, structlog JSON logging, and lifespan-managed async clients.
- [x] Added an Alembic async environment and empty baseline revision.
- [x] Added unit tests, Makefile, CI workflow, `.env.example`, README, and architecture notes.
- [x] GitHub Actions run [48986286284](https://github.com/alok-ti/Hybrid-RAG-Automated-Evaluation/actions/runs/48986286284) passed pinned image builds, Compose clean-clone smoke, and the real Postgres/Redis Stack/Qdrant integration job.
- [ ] Exercise the explicit dependency-down readiness behavior and a user-configured local deployment/migration flow; CI success does not prove those local scenarios.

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

### Phase 2 — retrieval measurement (implemented; live benchmark pending)

- [x] Add a strict Pydantic golden-dataset schema with duplicate-key JSON rejection, canonical JSON serialization, and SHA-256 hashing.
- [x] Originally add 19 questions (12 dev/7 test) for the Phase 2 baseline; this historical fixture was superseded by the Phase 7 50-question Flask dataset now checked in `evals/golden_dataset.json`.
- [x] Pin all evidence to the full Phase 1 Git commit and validate every path and inclusive line range with `git show`.
- [x] Add pure hit@k, file recall@k, MRR@k, and binary nDCG@k calculations with duplicate range handling and hand-calculated unit tests.
- [x] Aggregate retrieval metrics over answerable questions only; leave unanswerable per-question metrics null and exclude them from averages.
- [x] Add async dense-only Qdrant search through the required `build_filter(repo_id=...)`, with configurable exact search and validated payloads.
- [x] Reject results whose indexed `commit_sha` does not match the golden dataset's pinned fixture commit.
- [x] Add a one-config-at-a-time benchmark command with canonical dataset/code hashes, configuration, per-question rankings/metrics, and linearly interpolated p50/p95 latency.
- [x] Add a two-run reproducibility check that compares stable rankings/metrics but excludes timing noise.
- [x] Add a deliberate missing-path and out-of-range Git-span validation demonstration.
- [x] Add unit coverage and an opt-in real-Qdrant integration test for exact, repository-isolated dense search.
- [ ] Run a live Qdrant/model benchmark and retain its generated JSON report. No synthetic baseline is checked in.

### Phase 3 — tenant-scoped retrieval and A/B evaluation (implemented; live run pending)

- [x] Preserve the dense-only baseline and add `dense`, dense+sparse RRF `hybrid`, and explicit `hybrid_rerank` modes without adding answer generation or a public retrieval/search endpoint.
- [x] Apply the mandatory repository filter to both Qdrant hybrid prefetches and the enclosing query; use the shared sparse tokenizer and exact dense search for the fixed comparison.
- [x] Add deterministic query cleanup, language/symbol/path analysis, and optional history-only query condensation. Condensation is disabled by default and is not called without history.
- [x] Add optional local CrossEncoder and Cohere rerankers with bounded work, explicit disabled-mode errors, score provenance, and lifespan cleanup.
- [x] Require a PyTorch sigmoid activation for the local CrossEncoder and validate a one-pair startup prediction on the probability scale; cover accepted and rejected probes with unit tests.
- [x] Add a fixed-config dense/hybrid/reranked A/B runner for dev/test with exact search, cache bypass, span recall@1/3/5/10, MRR, nDCG@10, stage latency percentiles, and saved-JSON-derived Markdown.
- [ ] Run the benchmark against the pinned fixture in live Qdrant with the configured embedding/reranker resources, save `evals/results/phase3-ab.json`, and regenerate `docs/eval-report.md`. No Phase 3 metrics are available until that report exists.

### Phase 4 — grounded cited answer streaming (implemented; live LLM acceptance pending)

- [x] Add a lifespan-owned OpenAI-compatible async chat stream with configured timeout, setup-only connection retries, provider usage capture, and cancellation-safe upstream closure.
- [x] Load `answer_v1.md` from disk, derive the prompt version from its name and content SHA-256, and enforce source-only answers, citations, fixed insufficient-evidence wording, untrusted-source handling, language matching, and exact sourced code quotes.
- [x] Deduplicate/containment-filter ranked evidence, greedily enforce `CONTEXT_MAX_TOKENS`, render numbered metadata-bearing source blocks, neutralize literal source closers, and return source-number-to-chunk mappings.
- [x] Add a chunk-boundary-invariant streaming citation parser with bounded undecided text, ordered source-use tracking, out-of-range citation removal/counting, and inline/fenced-code exclusions.
- [x] Add the shared injected RAG service, allow-all/no-cache/no-op-logger defaults, C9 timing fields, validated `{repo_id, query, mode, top_k?, use_cache, history?}` input, and pre-stream C10 404/409 checks.
- [x] Add `POST /query` SSE metadata/token/citations/telemetry/done and error events, no-cache/no-buffer headers, 15-second comment heartbeats, and disconnect cancellation/partial-query logging.
- [x] Add deterministic FakeLLM-driven tests for context, parsing, prompt injection, retry/usage/cleanup, SSE ordering, heartbeats, disconnects, and request validation. No unit test calls a real LLM.
- [ ] Run an actual `curl -N` against a configured local OpenAI-compatible model and indexed Qdrant repository when those services are available. No live answer-quality or latency metrics are claimed.

### Phase 5 — calibrated guardrails and semantic answer caching (implemented; live calibration/cache acceptance pending)

- [x] Add mode-correct confidence scores to retrieval results: dense cosine for dense, separate top-dense cosine for hybrid (never RRF), and reranker probability for hybrid-rerank.
- [x] Add a schema-validated `GuardrailPolicy` with conservative fallback thresholds when no calibration artifact exists, and fail startup on a malformed artifact or missing/invalid confidence at request time.
- [x] Add artifact-only calibration that validates complete A/B report coverage and dataset provenance, fits thresholds on dev only under a false-refusal cap, and reports test decisions separately.
- [x] Add an optional one-attempt stricter citation regeneration path; neither an uncited first attempt nor a failed retry is exposed or cached.
- [x] Add RedisVL semantic answer caching with TTL, vector-distance threshold, C8 tags, commit-scoped invalidation, negation-polarity rejection, citation/grounding checks, and safe cache-miss behavior on Redis errors.
- [x] Order requests as repository validation, query validation/one embedding, cache lookup, then (on a miss) rewrite/retrieval, confidence guardrail, answer generation, citation validation, and cache storage. `use_cache=false` and requests with history bypass cache lookup and storage.
- [x] Add unit tests for cache schema/TTL/isolation/negation/distance, cache-hit request ordering, cache bypass, refusal/no-store behavior, strict citation retry, and dev-only calibration with held-out reporting.
- [x] Add a live cache miss/warm-hit SSE measurement script and cache-query fixtures. The script has not contacted an API in this sandbox.
- [ ] Run a complete live Phase 3 A/B report and calibrate `evals/calibration.json`; no saved benchmark report or calibration artifact is present in this checkout.
- [ ] Run the cache latency harness against a configured API/Redis Stack deployment and retain its measured JSON output. No live cache timing or Redis integration result is claimed.

### Phase 6 — persistence, background jobs, and repository management API (implemented; CI integration passes; authenticated live API flow pending)

- [x] Add typed SQLAlchemy models and a reviewed Alembic migration for repos, ingestion jobs, query logs, evaluation runs, and evaluation results. IDs are UUIDs, timestamps are timezone-aware, status/outcome checks are explicit, foreign keys cascade, and lookup/active-job indexes are declared.
- [x] Add typed transaction-neutral database query functions and distinct request/worker async session-factory functions.
- [x] Implement `PgRepoRegistry` for C11 and a one-off JSON-registry importer protected by a PostgreSQL advisory lock; preserve PostgreSQL index state and archive the legacy file after import.
- [x] Replace the app's no-op logger with `PgQueryLogger`; persist completed, refused, interrupted, and error/partial query outcomes at the stream boundary. Query-log failures are swallowed only there, with structured logging and a counter.
- [x] Apply constant-time API-key checks to every API route except `/health` and `/health/live`, preserving C10 error bodies.
- [x] Add authenticated ingestion enqueue/poll, repo list/detail/sync/delete, safe tenant/revision-scoped chunk context, feedback, and metrics endpoints.
- [x] Add ARQ lifecycle-owned DB/Redis/Qdrant/embedder resources, one-attempt job timeout, owner-token lease renewal, progress writes no more often than once per second, sanitized failures, and stale-job recovery.
- [x] Commit a successful job status and `Repo.last_indexed_sha` together; leave the indexed SHA untouched on failure and purge old semantic-cache commits best-effort after success.
- [x] Use `lock:ingest:{repo_id}` with Redis `SET NX`, owner-token TTL, compare-and-renew/release Lua, and lock-consistent enqueue/delete conflict handling.
- [x] Integrate SHA diffing, delete-old/add-new rename behavior, full reindex on model/chunker change, stale-path cleanup, and full-reindex fallback with a recorded diff-failure reason.
- [x] Add fake-based unit coverage for model metadata, auth, progress/lock behavior, terminal logging, incremental updates/deletes/renames, and hostile Qdrant paths. Add a Compose-backed real Postgres/Redis/Qdrant integration test for migration, concurrent enqueue, rollback atomicity, query logging/feedback, eval persistence, tenant cleanup, and cascades.
- [x] The latest GitHub Actions run passed the real Postgres/Redis Stack/Qdrant integration job, which exercises the service-backed integration suite.
- [ ] Run the full authenticated ingest/query/change/sync/cache flow against a user-configured local deployment; this is not covered by the CI integration job and is not claimed as passed.

### Phase 7 — commit-pinned evaluation, RAGAS judging, and durable run worker (implemented; live service acceptance pending)

- [x] Add `phase7-flask-v1`, pinned to Flask 3.1.3 (`22d924701a6ae2e4cd01e9a15bbaf3946094af65`) and canonical repository UUID `624472f2-43b0-50ba-9afc-4ca2e5fbbff6`; enforce 50 questions, 30 dev/20 test, fixed category stratification, and three prompt-injection probes.
- [x] Add strict dataset validation and a CLI that checks every gold path/range with `git show` against the exact commit. Current canonical SHA-256 is `38946dfc0d009f20f01e6075197c417bdbcc0d86fc45e1a854f55470d79dcf37`.
- [x] Add exact-SHA Git checkout/full-index support and a pinned-ingestion script; preserve ordinary incremental-ingest behavior and require an explicit full reindex for exact revisions.
- [x] Add separate RAGAS 0.4.4 faithfulness/context-recall evaluation with bounded concurrency, per-question timeout, explicit rate-limit retries, finite 0..1 normalization, null-plus-reason failure values, and no network call from unit tests.
- [x] Add persisted evaluation-run identity, progress, summary, error code, per-question results, and Phase 7 Alembic migration `0003_phase7_evaluation_runs`.
- [x] Add authenticated `POST /evals` and `GET /evals/{run_id}`. Enqueue validates dataset/repository identity, the indexed commit, fixture spans, and reranker availability; polling returns durable progress/results in the requested split order.
- [x] Add ARQ `run_evaluation`, uncached production answer/retrieval, RAGAS scoring, transactionally persisted question result/progress, safe terminal failures, and stuck-run recovery. Summaries expose manual-review counts; unreviewed gold labels are never treated as verified.
- [x] Add evaluation API/worker, RAGAS, dataset, exact-SHA Git, and ingestion pipeline unit coverage; expand the evaluation source manifest to include Phase 7 code and the pinned dependency graph.
- [ ] Run the pinned full ingestion, live Qdrant dense/hybrid/reranked benchmark, and real judge/generation evaluation with model weights and configured services. Do not create synthetic result/calibration artifacts.
- [x] The latest CI real-service integration job passed `alembic upgrade head` against Postgres, including migration `0003_phase7_evaluation_runs`.
- [ ] Run the authenticated enqueue/poll/worker acceptance flow with live Qdrant, answer-generation model, and RAGAS judge; CI does not make those external/model calls.
- [ ] Manually review the 50 dataset items before claiming verified ground truth. Current validator output is `reviewed_count=0`, `unreviewed_count=50`; no `reviewed` flags have been changed.

### Phase 8 — frontend integration (implemented; CI build and clean-clone smoke pass; local deployment pending)

- [x] Add a pinned Next.js App Router/React TypeScript frontend with repository ingest/sync/delete and job progress, grounded streaming chat, safe Markdown, citation context drawer, feedback, telemetry, and evaluation launch/history/detail views.
- [x] Keep backend URL/API key server-side behind a same-origin Node route handler; forward streamed responses and required headers without buffering, and add unit coverage for path/query/body/header forwarding, SSE pass-through, and sanitized upstream failures.
- [x] Add a bounded, newest-first `GET /evals?repo_id=&limit=` API summary endpoint (limit 1–100) and tests; full question results are fetched only through the selected run detail endpoint.
- [x] Add standalone multi-stage non-root frontend image, Compose production and source-mounted development services, frontend secret-marker scan, and HTTP smoke scripts.
- [x] Frontend checks pass: lint, typecheck, 30 tests, production build, client-bundle server-secret scan, and npm audit (0 vulnerabilities). Vitest is pinned to 5.1.2 to resolve the reported advisory set.
- [x] Targeted backend evaluation API suite passes: 8 tests; Ruff check and format pass for the touched route/schema/repository/test files.
- [x] The latest GitHub Actions run passed frontend lint/typecheck/tests/build/client-secret scan/audit and the clean-clone Compose proxy smoke.
- [ ] Run the full app flow against a user-configured local `.env`; CI does not exercise live LLM-backed chat or user-specific deployment settings.

### Phase 9 — hardening, CI, and documentation (CI green; live model/service acceptance remains)

- [x] Add Redis Lua fixed-window limits for `POST /query`, `POST /repos/ingest`, `POST /repos/{repo_id}/sync`, and `POST /evals`; maintain separate action quotas across hashed API-key and socket-peer identities with `rl:` keys, C10/Retry-After 429s, and fail-closed Redis errors.
- [x] Add pre-parse body/query-string byte caps, per-query/history bounds, explicit strict CORS settings, frontend CSP/security headers, and regression tests for request limits, forwarded-IP distrust, CORS, and route coverage.
- [x] Expand Prometheus output with low-cardinality query/cache/rate-limit histograms/counters and a safely refreshed ARQ queue-depth gauge; never label by repo/query/key/request/path.
- [x] Clear FastAPI and worker resource references at shutdown; add Git checkout cleanup on clone limit/operation failures and test file/size/timeout bounds.
- [x] Add a streaming async HTTPX load-test script, clean-clone Compose smoke script, offline evaluation dataset/report gate, schema-2 benchmark hardware/dataset provenance, and saved-JSON Markdown renderer.
- [x] Expand CI to backend lint/format/type/unit (including root scripts), real-container integration, frontend checks/audit/build, evaluation gate, pinned Docker/Compose builds, and a clean-clone Compose smoke job.
- [x] Add malformed saved-report gate tests and async HTTPX SSE parser coverage; keep the query load-test output bounded to timings/status/terminal metadata.
- [x] Document rate-limit/proxy semantics, memory planning without unmeasured RAM claims, route compatibility, report provenance, and no-score/no-human-review limitations.
- [x] Run the full offline backend Ruff/mypy/pytest suite, frontend checks/build/audit, and the evaluation dataset gate against the exact pinned Flask checkout; exact outputs and environment limits are recorded below.
- [x] Latest GitHub Actions run [48986286284](https://github.com/alok-ti/Hybrid-RAG-Automated-Evaluation/actions/runs/48986286284) passed backend checks, frontend checks/build/audit, the evaluation gate, real-container integration, Docker image builds, and clean-clone Compose smoke.
- [ ] Run the actual query-load harness and saved-report renderer against a real saved benchmark artifact; no live benchmark report or cache/LLM performance measurements exist. Docker and `uv` are unavailable in this local workspace, so local container/model acceptance was not run here.

## Phase 9 decisions

- Keep the existing enqueue contracts `POST /repos/ingest` and `POST /evals`. The prompt's shorthand `/ingest` and `/evals/run` do not exist in this codebase; no compatibility aliases are added because they would expand the public route contract without a demonstrated caller.
- Rate limits are fixed-window and per action, with two hashed identities consumed atomically: API key (or `anonymous` when API-key auth is disabled) and direct socket peer IP. A request must be within both quotas. API keys and IPs are never embedded in Redis key strings; all rate-limit keys begin with `rl:`. Redis failure is fail-closed, and 429s carry C10 plus the remaining window in `Retry-After`.
- Do not trust forwarded-IP headers by default. Behind the frontend/proxy, all callers using the same backend key may share both the proxy-IP and key bucket. Trusted-proxy support requires separate explicit configuration and documentation before it can be enabled.
- Body and query-string caps are enforced in ASGI middleware before FastAPI parsing. Defaults are 1 MiB per request body and 4 KiB per query string. Query text remains capped at 2,000 characters; history is at most six turns, 4,000 characters per user/assistant field, and 16,000 combined history characters.
- CORS is strict regardless of whether API-key auth is enabled: wildcard origins, non-HTTP(S) origins, user-info, and paths are rejected; only GET/POST/DELETE and required headers are allowed. Frontend HSTS is production-only; other response security headers apply to all Next responses.
- Metrics use process-local fixed labels and bounded histogram buckets; IDs, paths, user text, and credentials are prohibited labels. Queue depth is refreshed with O(1) Redis `ZCARD` against the pinned ARQ sorted-set queue during `/metrics` scrape; failures clear stale gauge state and do not fail metrics exposition.
- Model/HTTP/service resources are per process and held for that process's lifespan; async clients close in reverse creation order, streams/subprocesses are cancelled or killed safely, and app/worker state references are removed at shutdown. Local model memory is not assumed to be shared between API replicas and ARQ workers; `docs/operations.md` provides only a planning equation until measurements exist.
- CI's eval gate is an offline dataset/source-span integrity gate with optional saved schema-2 report provenance/completeness validation. It does not invent quality thresholds or require an unreviewed synthetic benchmark. The checked-in 50 labels remain `reviewed: false`.
- Benchmark Markdown must be rendered from the stored `evals/results/*.json` report and include dataset version/hash, pinned fixture commit, code provenance, and runtime hardware. No Phase 9 report is generated until a live measured result exists.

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
- Incremental writes upsert new/changed points before deleting stale point IDs. After file indexing and cleanup, the indexer stamps the current SHA onto all remaining points with a repo-filtered payload update; unchanged chunks remain commit-pinned without re-embedding, and same-SHA reruns repair stale metadata. The saved SHA advances only after that payload update succeeds.

## Phase 2 contracts and decisions

- The original `phase1-repository-retrieval-v1` fixture was pinned to `242deeda98fb148f85bfcda4d891253bd14e1712`; every historical path/range was validated with `git show <commit>:<path>` and Git's LF-delimited line semantics. It has been superseded by the Phase 7 `phase7-flask-v1` dataset described below.
- The historical Phase 2 fixture had 12 dev and 7 test questions, including one unanswerable test item. The current dataset contains 30 dev and 20 test items; the benchmark still defaults to dev and exposes no parameter-sweep or tuning command.
- Canonical dataset SHA-256 is computed from UTF-8 JSON with sorted keys, compact separators, Unicode preserved, and non-finite numbers rejected. Duplicate JSON object keys and unknown schema fields are rejected.
- A retrieved range is relevant only when path, start line, and end line exactly match a unique gold range. Repeated gold/retrieved ranges cannot add binary nDCG gain twice. File recall uses distinct gold file paths.
- MRR is calculated over the same top-k window as hit@k/file-recall@k/nDCG@k. Aggregate scores include answerable examples only; unanswerable per-question metrics are null and their count is reported separately.
- Dense search uses only the configured named vector, always calls `build_filter(repo_id=repo_id)`, and sends `SearchParams(exact=...)` to the pinned qdrant-client 1.12.2 API. Exact search is the benchmark default; approximation is explicit. Every result's indexed `commit_sha` must match the fixture pin or the benchmark fails before scoring.
- Benchmark code SHA-256 covers the evaluation schema, metric and runner code, CLI, dense search/filter, query embedder, chunkers, file filtering, Git loading, ingestion pipeline/indexer, URL identity, application settings/Qdrant client, and pinned project/lock files. The Git revision is recorded separately so dirty working-tree implementation changes are still represented by the content hash.
- p50/p95 use linearly interpolated percentiles over per-question total latency. Reproducibility compares dataset/code/config, ordered rankings, and metrics while excluding latency fields.
- No generated result is committed from this sandbox because no live Qdrant/model run was available; `evals/results/*.json` remains ignored.

## Phase 3 contracts and decisions

- The retrieval pipeline accepts exactly `dense`, `hybrid`, and `hybrid_rerank`. It embeds the cleaned query once, retrieves up to `RETRIEVE_K`, and returns at most `FINAL_K`; explicit reranking scores the hybrid candidate set before trimming. Disabled reranking raises C10 `reranker_disabled` / HTTP 400 and never silently falls back.
- Both dense and sparse Qdrant prefetches receive the same mandatory `build_filter(repo_id=repo_id)` filter, with an additional top-level tenant filter. Query analysis is deterministic; only explicit language hints may filter metadata, while path and symbol hints do not hard-filter.
- History condensation is disabled by default and runs only when both the feature is enabled and validated user/assistant history is supplied. The original query remains the source of deterministic hint analysis; condensation is not generation.
- CrossEncoder output is not rescaled. Startup checks for a PyTorch sigmoid activation and probes one pair through the same finite `[0, 1]` validator used for inference. The configured model has not been loaded or probed in this environment. Cohere is an optional remote provider with a secret API key and lifecycle cleanup through async close methods or the SDK's async context-manager exit.
- The A/B runner uses fixed exact search, bypasses caches, returns a fixed top-10 window independent of serving `FINAL_K`, evaluates the same dev/test questions across requested modes, and hashes implementation/configuration inputs. It records retrieval, reranker raw, and probability scores separately. `backend/app/main.py` is intentionally not in the A/B source hash: the runner constructs `RetrievalPipeline` directly, disables query rewriting, and does not execute FastAPI lifespan wiring.
- The Markdown report is rendered only after the JSON report is atomically saved and then reloaded. A placeholder report is not evidence of measurements; no Phase 3 metrics may be reported until a live JSON result is present.
- No public retrieval/search API or answer-generation behavior was introduced in Phase 3; Phase 4 adds the separately documented `POST /query` surface.

## Phase 4 contracts and decisions

- `POST /query` accepts the Phase 4 request fields and rejects empty/overlong queries, invalid UUIDs, extra fields, malformed history, more than six history turns, and top-k values above configured `RETRIEVE_K`. Missing and unindexed repositories return normal C10 JSON 404 and 409 responses before the SSE response starts.
- C9 successful event order is `meta`, zero or more `token`, `citations`, `telemetry`, and `done`; mid-stream failures terminate with `error`. The stream sets `Cache-Control: no-cache` and `X-Accel-Buffering: no`, sends a comment heartbeat every 15 seconds, and does not swallow `CancelledError` during disconnect cleanup.
- `LLM_TIMEOUT_SECONDS` configures the SDK timeout. `LLM_CONNECT_RETRIES` retries only `APIConnectionError` while opening a stream; SDK retries are disabled, and errors after consumption begins are never retried. Provider usage fields are nullable when omitted. On cancellation, the upstream stream is closed and the no-op-by-default query logger receives a partial record.
- The initial stream client was prototyped against `openai==3.66.0`. Phase 7 dependency resolution exposed that RAGAS 0.4.4's LangChain integrations require the OpenAI SDK below version 3 and `pydantic-settings>=2.10.1`; the project now pins the compatible `openai==2.54.0` and `pydantic-settings==2.10.1`. The `AsyncOpenAI` chat-stream API used by generation and `llm_factory` remains compatible; fake-client tests cover stream lifecycle, and the RAGAS factory test constructs the judge without making a request.
- The context builder is tokenizer-injected for deterministic tests. Lifespan reuses the configured embedding tokenizer to count rendered source context because no answer-model tokenizer or model-specific tokenizer configuration is part of this phase; `CONTEXT_MAX_TOKENS` is therefore a configured tokenizer budget, not a guarantee that every compatible model uses identical tokenization.
- `FakeLLM` lives under the test support package and scripts arbitrary string chunks, optional failures/pauses, usage, and explicit `aclose` tracking. All Phase 4 unit tests use it or local protocol fakes; no external LLM call is made.
- Cache, guardrail, and query-log interfaces were injectable in Phase 4; Phase 5 replaces the app's allow-all policy with `GuardrailPolicy` and wires the optional RedisVL cache. Direct callers still retain no-cache/no-op-logger fallbacks when those dependencies are omitted. No query database is added.

## Phase 5 contracts and decisions

- Dense guardrail confidence is the top dense cosine similarity. Hybrid uses a separate dense-only search score; the fused RRF score is never confidence. Hybrid-rerank uses the top reranker probability. Missing/invalid scores refuse before generation.
- Calibration requires complete coverage for dense, hybrid, and hybrid-rerank over both dev and test and verifies the benchmark's dataset ID/SHA, question IDs, splits, and answerability labels. It selects thresholds from dev scores only, maximizing answerability F1 under `GUARDRAIL_FALSE_REFUSAL_CAP`; test results are calculated only after the selected thresholds are fixed.
- A missing calibration artifact logs a warning and uses conservative defaults (`0.75` dense, `0.75` hybrid, `0.5` hybrid-rerank); these are not calibrated results. A present malformed artifact fails startup. Strict citation regeneration is off by default and, when enabled, permits exactly one stricter retry while withholding the first attempt.
- The RedisVL cache lives in Redis DB 0 and uses versioned indexes keyed by embedding dimension. Every lookup filters by repository ID, commit SHA, retrieval mode, prompt version, embedding model/dimension, LLM model, reranker provider/model, code-language hint, and positive cache-quality tags. TTL and the configured cosine-distance ceiling apply; explicit negation-polarity changes are rejected even at close vector distance.
- Only complete, cited, grounded, standalone, non-refused answers are stored. The request is validated and embedded before cache lookup; a hit returns its citations and skips rewriting, retrieval, guardrail, and generation. History and `use_cache=false` bypass both lookup and storage. Cache errors are best-effort misses/writes. Stale commit entries are purged best-effort on the first cache lookup for a recently seen repository revision; a bounded 1024-repository recent-revision map avoids repeat cleanup on warm hits, and exact commit-tag matching remains the isolation guarantee.
- `scripts/calibrate_threshold.py` needs the saved `evals/results/phase3-ab.json`; `scripts/cache_latency.py` requires a live `/query` API with Redis Stack and an uncached first query. Neither a calibration artifact nor live cache measurement is present.

## Phase 0 decisions

- Postgres bootstrap SQL enables only `pgcrypto`; schema tables remain Alembic-owned and pgvector is not installed.
- Redis is constrained to database 0 because RediSearch indexes do not support other databases. Logical concerns use `cache:`, `arq:`, `lock:`, and `rl:` prefixes.
- Redis readiness issues `MODULE LIST`, requires a `search` module, and recognizes redis-py 5.2.1's parsed dictionary replies as well as raw key/value arrays.
- Readiness checks run concurrently and each has a two-second timeout. Failure text reports the dependency and exception type without echoing arbitrary exception strings or URL credentials.
- The pinned Qdrant image does not include curl or bash. A derived Qdrant image copies the static BusyBox binary from `busybox:1.36.1-uclibc` and uses its wget applet against Qdrant `/healthz`, avoiding a dependency on the base image's glibc runtime.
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
- pydantic 2.10.4; pydantic-settings 2.10.1
- sqlalchemy 2.0.36; asyncpg 0.30.0; alembic 1.14.1
- redis 5.2.1; qdrant-client 1.12.2; arq 0.28.0
- structlog 24.4.0; httpx 0.28.1; python-dotenv 1.0.1; openai 2.54.0; ragas 0.4.4
- sentence-transformers 3.3.1; cohere 7.3.2; tree-sitter 0.23.2
- tree-sitter-python 0.23.6; tree-sitter-javascript 0.23.1; tree-sitter-typescript 0.23.2
- tree-sitter-go 0.23.4; tree-sitter-java 0.23.5; tree-sitter-rust 0.23.2
- pytest 8.3.4; pytest-asyncio 0.24.0; ruff 0.8.4; mypy 1.14.1

Container image tags:

- `postgres:16.6-bookworm`
- `redis/redis-stack-server:7.4.0-v8`
- Qdrant base `qdrant/qdrant:v1.12.1`, with a static health probe from `busybox:1.36.1-uclibc`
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

### Phase 2 verification (executed 2026-12-11)

- The temporary verification environment used Python 3.11.2 because this sandbox has no usable Python 3.12 runtime; pinned direct app/test/lint packages were installed in `/tmp/phase2-verify` for local checks. The codebase still declares Python `>=3.12,<3.13`.
- `cd backend && /tmp/phase2-verify/bin/ruff check app tests migrations`: `All checks passed!`.
- `cd backend && /tmp/phase2-verify/bin/ruff format --check app tests migrations`: `86 files already formatted`.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/mypy app`: `Success: no issues found in 48 source files`.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/pytest`: `192 passed, 4 skipped, 1 warning in 1.85s`. The four skips are the opt-in Phase 1 CLI/model/Qdrant tests and the new real-Qdrant dense-search integration test. The warning is Starlette TestClient's existing AnyIO `BlockingPortal` deprecation.
- `PYTHONPATH=backend /tmp/phase2-verify/bin/python -m app.evaluation.cli validate`: returned `status=valid`, 19 questions (`dev=12`, `test=7`), dataset SHA-256 `36b777319dea015b722e4ab84801a111bbac80662ec436cdef96c41abed263a5`.
- `PYTHONPATH=backend /tmp/phase2-verify/bin/python -m app.evaluation.cli demo-broken-validation`: both the missing Git path and the 1,000,000,000-line range were rejected by the pinned-commit validator.
- Regression coverage confirms exact 12/7 split counts, exactly one unanswerable test question, LF-only Git line counting, rejection of stale index commit metadata, and inclusion of chunker code in the provenance hash.
- `python -m compileall -q` over the modified evaluation/search modules and tests: exited successfully.
- `git diff --check`: exited successfully with no output.
- qdrant-client 1.12.2 was installed and inspected. `AsyncQdrantClient.search` accepts `NamedVector`, `SearchParams`, repository filters, and result limit; `SearchParams.exact` and `NamedVector(name, vector)` match the implemented call.

### Phase 3 verification (executed 2026-12-10)

- Verification used `/tmp/phase2-verify` with Python 3.11.2; the project still requires Python `>=3.12,<3.13`.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/pytest -q`: `231 passed, 5 skipped, 1 warning`. The skips are opt-in Qdrant/model/CLI acceptance tests; the warning is the existing Starlette/AnyIO `BlockingPortal` deprecation.
- Bare `make test` could not resolve `uv` from `PATH`; the full suite passed directly in the temporary verification environment above.
- `cd backend && /tmp/phase2-verify/bin/ruff check app tests migrations`: all checks passed; `ruff format --check app tests migrations` confirmed all 98 files are formatted.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/mypy app`: no issues in 54 source files.
- `compileall` over backend app/tests/migrations and the benchmark script, plus `git diff --check`: passed.
- A focused qdrant-client 1.12.2 construction check built dense and sparse `Prefetch` objects with the same tenant filter and validated RRF model construction. This is API-shape validation only, not a live tenant-isolation proof.
- Unit coverage verifies the CrossEncoder loader requires a sigmoid activation and validates a one-pair startup prediction, including invalid activation and out-of-range output failures; it also covers the Cohere async context-manager cleanup fallback. No configured model was loaded.
- Attempting the A/B command without service configuration exited before search because `DATABASE_URL`, `REDIS_URL`, and `QDRANT_URL` are required. No JSON report was saved and the Markdown remains a no-metrics placeholder.
- `backend/app/main.py` is deliberately excluded from `EVALUATION_CODE_PATHS`: the benchmark constructs its pipeline directly and explicitly disables query rewriting, so FastAPI lifespan wiring does not participate in the measured run.

### Phase 4 verification (executed 2026-12-10)

- Verification used `/tmp/phase2-verify` on Python 3.11.2 because this sandbox has no usable Python 3.12 runtime; the project still requires `>=3.12,<3.13`.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/pytest tests/unit/test_context_builder.py tests/unit/test_citations.py tests/unit/test_prompts.py tests/unit/test_llm.py tests/unit/test_generation_service.py tests/unit/test_query_api.py tests/unit/test_lifespan.py -q`: `31 passed, 1 warning in 1.11s`. The warning is Starlette TestClient's AnyIO `BlockingPortal` deprecation.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/pytest -q -rs`: `262 passed, 5 skipped, 1 warning in 2.16s`. The skips are the opt-in CLI ingestion/Qdrant test, embedding-model test, dense-search Qdrant test, hybrid-search Qdrant test, and indexer Qdrant test; the warning is the same Starlette/AnyIO deprecation.
- `cd backend && PYTHONPATH=. /tmp/phase2-verify/bin/ruff check app tests migrations && PYTHONPATH=. /tmp/phase2-verify/bin/ruff format --check app tests migrations && PYTHONPATH=. /tmp/phase2-verify/bin/mypy app`: Ruff `All checks passed!`; formatter `113 files already formatted`; mypy `Success: no issues found in 62 source files`.
- A TestClient request using `FakeLLM` returned HTTP 200 and the expected `meta`, `token`, `citations`, `telemetry`, and `done` SSE event sequence. An out-of-range `[99]` was stripped and logged; provider usage was present. The captured response includes fake-provider timings and is not an evaluation or performance measurement.
- `make test` first failed because `uv` is not on `PATH` (`/bin/sh: 1: uv: not found`). Retrying with `/tmp/codebase-uv/bin` on `PATH` attempted managed CPython 3.12.16, then failed downloading it with `tls handshake eof`; therefore the locked `make test` path could not execute.
- The updated `backend/uv.lock` parses as TOML, preserves `requires-python = "==3.12.*"`, and has 116 package records, including `redisvl==0.26.0` plus its manually added dependency records. A Python 3.12 `uv lock --check` / `uv run --locked` remains unverified; earlier scratch-project lock checks did not validate this project's lock.
- `PYTHONPATH=. /tmp/phase2-verify/bin/python -m compileall -q app tests migrations`, `git diff --check`, and the Phase 4 lock graph check passed. No live Ollama, Qdrant, Postgres, Redis, or Docker service is available here; no live `curl -N` was attempted and no live answer-quality/latency metrics are claimed.

### Phase 5 verification (executed 2026-12-10)

- Offline verification used `/tmp/phase2-verify` on Python 3.11.2 plus the temporary RedisVL 0.26.0 inspection environment; this does not satisfy the project's declared Python 3.12 runtime.
- Full suite: `PYTHONPATH=/tmp/redisvl-0.26-inspect:/tmp/phase2-verify/lib/python3.11/site-packages:. /tmp/phase2-verify/bin/pytest -q -rs` → `296 passed, 5 skipped, 1 warning`. The five skips are the opt-in live CLI/model/Qdrant acceptance tests; the warning is Starlette TestClient's existing AnyIO `BlockingPortal` deprecation.
- Ruff check passed for `app`, `tests`, `migrations`, and both root calibration/cache scripts; `ruff format --check` reported 124 files already formatted. `mypy app` passed with no issues in 66 source files.
- `compileall` over app/tests/migrations and both scripts, `git diff --check`, and `--help` smoke checks for both CLIs passed.
- The lock parses as TOML and a local graph check confirms 116 package records, all 23 direct dependencies match `pyproject.toml`, and all dependency references resolve. `uv lock --check --offline` still stops before lock comparison because Python `==3.12.*` is unavailable; the manually updated lock is not claimed to be `uv`-validated.
- RedisVL 0.26.0 schema/query construction and all cache/calibration tests use fakes or local package inspection only. No `evals/results/phase3-ab.json`, `evals/calibration.json`, or live cache-latency report was generated; no Redis Stack/Qdrant/LLM call was made.

### Phase 6 verification (executed 2026-12-10)

- Offline verification used `/tmp/phase2-verify` on Python 3.11.2 and `/tmp/redisvl-0.26-inspect`; this environment does not satisfy the project's Python 3.12 pin.
- Full suite after the final Phase 6 test changes: Ruff format/check passed; configured `mypy --no-incremental app` reported no issues in 79 source files; pytest reported `322 passed, 6 skipped, 1 warning`. The six skips are service/model acceptance tests; the warning is Starlette TestClient's existing AnyIO `BlockingPortal` deprecation.
- After adding an explicit tenant-filter regression for the Qdrant chunk-context route and `PgRepoRegistry` assertions to the service integration test, targeted tests reported `9 passed, 1 skipped` and Ruff passed for the touched files. The skipped test requires the real services.
- Added `arq==0.28.0` to backend dependencies and `backend/uv.lock`; the lock records its `redis[hiredis]` edge, hiredis 3.5.0 metadata/wheels for CPython 3.12, and all package references resolve in a local TOML graph check. The lock's package list and package metadata parse successfully; root direct dependencies are otherwise consistent (the existing `uvicorn[standard]` extra is represented in metadata as `uvicorn`). A clean `uv lock --check` / `uv run --locked` remains unverified because no Python 3.12 interpreter is available and the managed-interpreter download failed with TLS `UnknownIssuer`.
- Offline Alembic SQL generation through `0002_phase6_persistence` succeeded earlier; no live database migration was applied. `docker-compose.yml` parses and both backend/worker have the shared `./data:/data` mount alongside their named volumes.
- `make -n test` and `make -n test-integration` produced the expected Compose commands. Actual targets stopped at the missing local `.env`; Docker is unavailable. The local `curl` probe could not connect to port 8000. No live migration, Compose integration, authenticated ingestion/query/change/sync/cache flow, or model/Qdrant acceptance is claimed.
- `PYTHONPATH=. /tmp/phase2-verify/bin/python -m compileall -q app migrations tests` and repository-root `git diff --check` passed after the final code/test changes.

### Phase 7 verification (executed 2026-12-10)

- `scripts/validate_dataset.py --repository /tmp/flask-pin` and `python -m app.evaluation.cli validate --repo-root /tmp/flask-pin` both passed against the exact Flask commit. Dataset SHA-256 is `38946dfc0d009f20f01e6075197c417bdbcc0d86fc45e1a854f55470d79dcf37`; the validator reports 50 questions (30 dev/20 test), `reviewed_count=0`, and `unreviewed_count=50`. The broken-span demo also rejected both its deliberate missing path and out-of-range line case.
- Full unit/offline test suite: `342 passed, 6 skipped, 2 warnings`. Skips require live Qdrant, model weights, or Compose Postgres/Redis/Qdrant. Warnings are Starlette's AnyIO `BlockingPortal` deprecation and RAGAS's upstream `langchain-community` sunset warning.
- New API/worker tests cover fixed-split queue persistence, pinned-commit/reranker refusal, safe queue-failure state, poll ordering, progress/result transactions, manual-review summary flags, stale-dataset failure, and stuck-run recovery. Pipeline tests cover full indexing, idempotent same-SHA reruns, changed/deleted/renamed paths, diff-failure fallback, and SHA-not-advanced on indexing failure.
- Ruff check passed for `app`, `tests`, `migrations`, and scripts; format check reports 153 files formatted. `mypy app migrations` reports no issues in 88 source files. `compileall`, script `py_compile`, and `git diff --check` passed.
- Resolved the RAGAS 0.4.4 dependency conflict by pinning `openai==2.54.0` (RAGAS's LangChain integration requires OpenAI SDK `<3`) and `pydantic-settings==2.10.1` (required by the resolved LangChain Community package). A minimal CPython 3.12.7 was built under `/tmp` solely for `uv lock --check`; it resolved 171 packages successfully and the lock includes `ragas==0.4.4`. This was not a full locked application install.
- `alembic upgrade head --sql` generated the complete baseline → Phase 6 → Phase 7 SQL, including the new eval-run columns, progress constraint, and status/updated index. No live migration was applied.
- No pinned ingestion, live retrieval benchmark, RAGAS network judge/generation run, calibration artifact, or authenticated API/worker service flow was run. The sandbox has no `.env` and no Docker executable; no `evals/results/*.json` or calibration artifact was generated. Do not report retrieval/answer-quality/latency metrics or human-verified gold labels.

### Phase 8 verification (executed 2026-12-10)

- Frontend verification from `frontend/`: `npm run lint`, `npm run typecheck`, `npm test` (`6` files / `30` tests), `npm run build`, and `npm run check:client-secrets` all passed. The optimized Next production build includes `/` and the dynamic `/api/proxy/[...path]` route; no backend runtime or credentials were needed for the build.
- `npm audit` reported `0 vulnerabilities` after pinning Vitest 5.1.2. Its tests include streaming proxy forwarding and ensure upstream exception details are not returned to clients.
- Backend evaluation API verification used an isolated Python 3.11.2 virtual environment because the system Python 3.12/uv runtime was unavailable: `PYTHONPATH=. pytest tests/unit/test_evaluation_api.py -q` → `8 passed, 1 warning` (the existing Starlette/AnyIO `BlockingPortal` deprecation). Ruff check and format checks passed for `app/api/routes/evaluations.py`, `app/db/repositories.py`, `app/schemas/evaluation.py`, and `tests/unit/test_evaluation_api.py`.
- The entire backend suite was not rerun for Phase 8. Docker/Compose and the root `.env` remain unavailable, so the new multi-stage frontend image, Compose services, and `scripts/compose-smoke.sh` were not run against live services. Do not treat this as a successful container/proxy acceptance test.
- Both Compose manifests parse as YAML, but this syntax check is not a substitute for Docker Compose configuration validation or a build/start smoke run.
- `git diff --check` passed for tracked edits; a separate whitespace/final-newline scan passed for 227 new text files. The final working-tree review confirmed generated caches, `.next`, and `node_modules` remain ignored.

### Phase 9 verification (executed 2026-12-10)

- Offline Python verification used `/tmp/phase9-testenv` on CPython 3.11.2. The project requires Python 3.12; the earlier attempt to install 3.12.7 through uv failed certificate validation, so these results do not certify the required runtime.
- `cd backend && /tmp/phase9-testenv/bin/python -m ruff check app tests migrations ../scripts`: `All checks passed!`; `ruff format --check` reported `168 files already formatted`; `mypy app ../scripts` reported `Success: no issues found in 94 source files`.
- Full backend suite: `363 passed, 7 skipped, 2 warnings in 7.74s`. The skips require a real Qdrant service, model weights, Redis Stack, or the Phase 6 Compose services. Warnings are Starlette TestClient's AnyIO `BlockingPortal` deprecation and RAGAS's upstream `langchain-community` sunset warning.
- Frontend checks were rerun: lint, TypeScript, client-secret scan, production build, and npm audit passed; Vitest reported 6 files / 30 tests and `npm audit --audit-level=high` found 0 vulnerabilities.
- `scripts/eval_gate.py` passed against the exact pinned Flask 3.1.3 checkout (`22d924701a6ae2e4cd01e9a15bbaf3946094af65`): 50 questions, canonical dataset SHA-256 `38946dfc0d009f20f01e6075197c417bdbcc0d86fc45e1a854f55470d79dcf37`, `measured_quality_checked=false`, and `human_review_complete=false`. The gate explicitly reports all 50 labels unreviewed.
- Added offline tests for schema-2 saved-report completeness, hashable split validation, answerability agreement, and SSE load-test response minimization. The reports created in test fixtures are synthetic test inputs only; none were written to `evals/results/` or used in `docs/eval-report.md`.
- At this 2026-12-10 offline-verification checkpoint, CI had not yet run for the branch and Docker/Compose was unavailable locally; this was a historical status and is superseded by the successful GitHub Actions run recorded below. The live async HTTPX load test and saved-result Markdown rendering still require a real service run and saved benchmark artifact.

### Latest GitHub Actions verification

The latest successful workflow run is [48986286284](https://github.com/alok-ti/Hybrid-RAG-Automated-Evaluation/actions/runs/48986286284) on commit `4e0f091` (`Run evaluation gate in backend environment`). All five jobs passed:

- Backend lint, type checks, and unit tests.
- Evaluation dataset/source-span and provenance gate.
- Frontend checks, production build, client-secret scan, and dependency audit.
- Real Postgres, Redis Stack, and Qdrant integration.
- Docker image builds, Compose configuration, and clean-clone Compose smoke.

The CI fixes on this branch also reclaim runner/build-cache disk space, avoid rebuilding already-built images in the Compose smoke, use the static uClibc BusyBox Qdrant probe, run the client-secret scan after the production build, and execute the evaluation gate inside the backend environment. This CI evidence does not cover live embedding/reranker/LLM/RAGAS acceptance, actual benchmark/calibration results, cache/load measurements, or human review of the dataset.

## Unverified checks and environment limitations

- A minimal CPython 3.12.7 build under `/tmp/python312` was used to run `uv lock --check`; it is not a full application runtime because optional system headers/modules are unavailable. `uv run --locked` and a full Python 3.12 dependency install were not run. Tests and mypy used the temporary Python 3.11.2 environment; no model weights were loaded.
- Docker Engine/Compose is unavailable in this sandbox, so container builds, live dependency health, and the Qdrant/Postgres services could not be started. Earlier `make up`/`make ps` attempts failed with `docker: No such file or directory`; Postgres migration attempts against localhost failed with connection refused. Alembic offline SQL generation was verified during Phase 0.
- `QDRANT_TEST_URL` and `RUN_PHASE1_ACCEPTANCE=1` were not set, so the real-Qdrant integration tests—including the fixture CLI twice, changed-file incremental run, and scroll/source-line proof—were skipped. Do not treat those acceptance checks as passed.
- The temporary CPython 3.12.7 build lacks optional headers/modules (including `_ctypes`, `_sqlite3`, and `_ssl`) and was used only for lock resolution/checking, not model or Qdrant imports. The Python 3.11.2 verification environment installed `sentence-transformers==3.3.1` without dependencies only so mypy could resolve the lazy import; no model weights were loaded. Configured embedding/reranker behavior remains unverified.

To run the live acceptance test when a disposable Qdrant endpoint and model weights are available:

```bash
cd backend
QDRANT_TEST_URL=http://localhost:6333 RUN_PHASE1_ACCEPTANCE=1 uv run --locked pytest tests/integration/test_cli_ingestion.py -q
```

## Remaining acceptance and scope

Phases 0–9 implementation is present on the active branch. Latest GitHub Actions run [48986286284](https://github.com/alok-ti/Hybrid-RAG-Automated-Evaluation/actions/runs/48986286284) on `4e0f091` passed all five jobs, including real Postgres/Redis/Qdrant integration and the Docker/Compose clean-clone smoke. The offline gate confirms all 50 golden labels remain unreviewed. Still outstanding are the opt-in local-model ingestion acceptance, live dense/hybrid/reranked benchmark and saved report, dev-only threshold calibration from that real report, live LLM/RAGAS evaluation flow, cache/load measurements, and authenticated end-to-end management flow. This workspace currently has no Docker Engine or `uv`, so those local service/model runs could not be performed here. Keep `docs/eval-report.md` as a no-metrics placeholder until a real `evals/results/phase3-ab.json` exists; do not report unmeasured retrieval, answer-quality, calibration, or latency metrics, and do not treat the 50 unreviewed gold labels as human-verified. Public deployment also remains blocked until the external authentication/authorization boundary described in `docs/audit-report.md` (A-02) is resolved.
