UV ?= uv
MSG ?= migration
FLASK_REPO_ID ?= 624472f2-43b0-50ba-9afc-4ca2e5fbbff6
EVAL_REPO_ROOT ?= data/repos/$(FLASK_REPO_ID)

.PHONY: up down logs ps test test-integration test-services lint fmt fmt-check typecheck migrate revision clean dev eval eval-validate eval-demo-broken eval-ab eval-gate eval-render query-load-test clean-clone-smoke

up:
	@test -f .env || { echo "Missing .env; copy .env.example to .env first." >&2; exit 1; }
	docker compose up --build --detach --wait --wait-timeout 180

down:
	docker compose down --remove-orphans

logs:
	docker compose logs --follow --tail=100

ps:
	docker compose ps

test: test-services
	cd backend && PHASE6_INTEGRATION=1 QDRANT_TEST_URL=http://localhost:$$(docker compose -f ../docker-compose.yml --project-directory .. port qdrant 6333 | awk -F: '{print $$NF}') QDRANT_TEST_API_KEY="$${QDRANT_TEST_API_KEY:-$$(sed -n 's/^QDRANT_API_KEY=//p' ../.env)}" $(UV) run --locked pytest

test-integration: test-services
	cd backend && PHASE6_INTEGRATION=1 QDRANT_TEST_URL=http://localhost:$$(docker compose -f ../docker-compose.yml --project-directory .. port qdrant 6333 | awk -F: '{print $$NF}') QDRANT_TEST_API_KEY="$${QDRANT_TEST_API_KEY:-$$(sed -n 's/^QDRANT_API_KEY=//p' ../.env)}" $(UV) run --locked pytest tests/integration

test-services:
	@test -f .env || { echo "Missing .env; copy .env.example to .env first." >&2; exit 1; }
	docker compose up -d --wait postgres redis qdrant

lint:
	cd backend && $(UV) run --locked ruff check app tests migrations ../scripts

fmt:
	cd backend && $(UV) run --locked ruff format app tests migrations ../scripts

fmt-check:
	cd backend && $(UV) run --locked ruff format --check app tests migrations ../scripts

typecheck:
	cd backend && $(UV) run --locked mypy app ../scripts

migrate:
	cd backend && $(UV) run --locked alembic upgrade head

revision:
	cd backend && $(UV) run --locked alembic revision --autogenerate -m "$(MSG)"

dev:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build --detach --wait --wait-timeout 180

eval-validate:
	cd backend && $(UV) run --locked python -m app.evaluation.cli validate --repo-root "$(EVAL_REPO_ROOT)"

eval-demo-broken:
	cd backend && $(UV) run --locked python -m app.evaluation.cli demo-broken-validation --repo-root "$(EVAL_REPO_ROOT)"

eval:
	cd backend && $(UV) run --locked python -m app.evaluation.cli run --repo-root "$(EVAL_REPO_ROOT)" --verify-reproducibility

eval-ab:
	cd backend && $(UV) run --locked python ../scripts/run_benchmark.py --repo-root "$(EVAL_REPO_ROOT)" --modes dense,hybrid,hybrid_rerank --splits dev,test

eval-gate:
	cd backend && $(UV) run --locked python ../scripts/eval_gate.py --repository "$(EVAL_REPO_ROOT)"

eval-render:
	cd backend && $(UV) run --locked python ../scripts/render_eval_report.py --json ../evals/results/phase3-ab.json --output ../docs/eval-report.md

query-load-test:
	cd backend && $(UV) run --locked python ../scripts/query_load_test.py --url "$${QUERY_LOAD_TEST_URL:-http://localhost:8000/query}" --repo-id "$${EVAL_REPO_ID:?Set EVAL_REPO_ID to an indexed repository UUID}" --requests "$${LOAD_TEST_REQUESTS:-5}" --concurrency "$${LOAD_TEST_CONCURRENCY:-2}"

clean-clone-smoke:
	./scripts/clean_clone_smoke.sh

clean:
	docker compose down --remove-orphans
	rm -rf backend/.pytest_cache backend/.mypy_cache backend/.ruff_cache
