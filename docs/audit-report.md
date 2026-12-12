# Independent repository audit — 2026-12-10

## Scope and verdicts

The audit reviewed 18 implementation areas across backend configuration, ingestion, retrieval, generation, evaluation, persistence, the frontend proxy, and deployment. This is a source-level audit, not a live-service acceptance run. `Reviewed` means no additional defect was confirmed in the inspected code; it does not mean every test or deployment path was freshly executed. Live Postgres, Redis Stack, Qdrant, model, LLM, Docker/Compose, and CI checks remain separate acceptance requirements.

## Findings

### A-01 — Empty API keys were not restricted to development — fixed

`require_api_key` intentionally allows requests when the parsed `API_KEYS` set is empty, but configuration previously had no corresponding `APP_ENV` restriction. That contradicted the documented local-development-only exception and allowed a non-development configuration with empty keys to start unauthenticated.

`Settings._validate_configuration` now rejects an empty parsed key set unless `APP_ENV` is `development` (case-insensitive, with surrounding whitespace ignored). A comma-only value is treated as empty. Unit coverage confirms development remains usable without keys, non-development settings fail closed, and a configured non-development key is accepted. `.env.example`, the security docstring, README, and operations/architecture docs now describe the enforced rule.

### A-02 — The web proxy does not authenticate individual callers — open deployment requirement

`frontend/app/api/proxy/[...path]/route.ts` accepts the supported HTTP methods without checking caller identity, then injects the shared `BACKEND_API_KEY` before forwarding. The backend's API key therefore authenticates the Next.js service to FastAPI; it does not establish who is using the browser. A caller able to reach the frontend can use the proxy for repository listing, ingestion, sync, deletion, query, and evaluation operations. Proxy callers also share the same backend API-key rate-limit identity; the backend sees the proxy as its peer.

No user/session or repository-ownership model exists in this codebase, so a complete in-app authentication/authorization change would require a product/deployment choice. README, architecture, operations, and frontend environment guidance now explicitly require an external authentication/authorization boundary before exposing the frontend/proxy to untrusted users. **Treat public deployment without that boundary as blocked.** Backend API-key configuration alone does not close this gap.

## 18-area checklist

| # | Area | Verdict | Evidence / qualification |
|---|---|---|---|
| 1 | Settings validation and secret handling | **Fixed** | `backend/app/core/config.py`; targeted settings tests cover empty/non-empty keys by environment and existing secret masking. |
| 2 | Backend route authentication | Reviewed | `backend/app/core/security.py` and management/query/metrics routers apply the API-key dependency; public health routes are intentional. This protects direct backend access only. |
| 3 | Frontend proxy identity boundary | **Open** | `frontend/app/api/proxy/[...path]/route.ts` adds a shared key without caller auth. External auth is required before untrusted exposure (A-02). |
| 4 | HTTP body and query-string bounds | Reviewed | `backend/app/core/request_limits.py` bounds input before parsing; service-backed/browser acceptance was not rerun. |
| 5 | Rate-limit identity, failure behavior, and labels | Reviewed | `backend/app/core/rate_limit.py` uses atomic hashed key/IP counters and fails closed; callers behind the frontend share service identity. Live Redis was not tested. |
| 6 | CORS and frontend response headers | Reviewed | Settings validate explicit origins; `backend/app/main.py` and `frontend/next.config.ts` apply their respective policies. No live browser/deployment check was run. |
| 7 | GitHub URL validation / destination scope | Reviewed | `backend/app/ingestion/url_validator.py` accepts only canonical HTTPS `github.com` repository URLs; SSRF/malformed URL cases have unit coverage. |
| 8 | Git subprocess, revision, and checkout safety | Reviewed | `backend/app/ingestion/git_loader.py` uses argument arrays, restricted protocols, timeouts, validated branch/revision inputs, and bounded tracked-tree checks. No live clone was run. |
| 9 | File/path, binary, and secret filtering | Reviewed | `backend/app/ingestion/file_filter.py` handles unsafe paths, symlinks/submodules, generated/binary files, and known secret patterns. Pattern-based detection is not a guarantee that arbitrary secrets will be found. |
| 10 | Chunking and embedding inputs | Reviewed | Chunk/token limits and off-event-loop work are covered in the ingestion/chunker/embedder source and unit suite; real model/tokenizer acceptance was not run. |
| 11 | Qdrant tenant filters and indexing lifecycle | Reviewed | Shared `build_filter` usage, deterministic points, upsert-before-delete behavior, and repository-SHA advancement after successful indexing were inspected. Live Qdrant was unavailable. |
| 12 | Retrieval modes, reranking, and confidence | Reviewed | Dense/hybrid/reranked score provenance and validation are present in `backend/app/retrieval/`; no configured embedding/reranker was loaded. |
| 13 | Prompt/context construction and citation validation | Reviewed | `backend/app/generation/` bounds/neutralizes evidence, validates streamed citations, and removes invalid source numbers; no live LLM answer run was performed. |
| 14 | LLM/SSE error handling and cancellation | Reviewed | Upstream stream cleanup, backend SSE error translation, and frontend error-to-`ApiError` handling were inspected. The frontend event union models yielded success events; error events throw rather than yield, so this is not a type-contract defect. No live stream was run. |
| 15 | Guardrails and semantic-cache isolation | Reviewed | Mode-specific confidence, refusal behavior, citation/grounding checks, and commit-scoped cache handling were inspected. Live Redis/cache acceptance remains outstanding. |
| 16 | Evaluation provenance and judge failure semantics | Reviewed | Dataset identity/pinned revision checks, finite score validation, null failure scores, and the offline eval gate are present. All 50 golden questions remain unreviewed; no live benchmark or judge run was made. |
| 17 | Persistence, migrations, and durable job semantics | Reviewed | Transaction boundaries, active-job constraints, lease renewal/recovery, and migrations were inspected. Docker/Postgres/Redis were unavailable, so real migrations and integration tests were not run. |
| 18 | Observability, CI, Compose, and operational claims | Reviewed | Metrics use bounded labels; docs distinguish measured from unmeasured results. Workflow/container checks were inspected but not run for this audit; no live benchmark metrics are claimed. |

## Verification performed for this audit change

- `backend/tests/unit/test_config.py` and `backend/tests/unit/test_security.py`: **16 passed** using an isolated Python 3.11.2 environment with Pydantic 2.10.4, pydantic-settings 2.10.1, FastAPI 0.115.6, pytest 8.3.4, and pytest-asyncio 0.24.0. The project requires Python 3.12, so this targeted run is not a Python 3.12 certification.
- Ruff check and format check passed for the four changed backend Python files; mypy passed on the two changed backend source files. Targeted `compileall` and `git diff --check` passed.
- Frontend checks passed after `npm ci`: lint, typecheck, **30 tests across 6 files**, production build, client-secret scan, and `npm audit --audit-level=high` (**0 vulnerabilities**). `npm ci` emitted non-fatal peer-dependency warnings because several `eslint-config-next` plugins declare support only through ESLint 9 while the lockfile installs ESLint 10.16.0; lint still passed.
- The full backend suite, Docker/Compose, live migrations, service-backed integration checks, and CI workflow were not run. Docker and a Python 3.12 runtime are unavailable in this environment. Historical backend verification results in `docs/PROGRESS.md` are not fresh audit results.
