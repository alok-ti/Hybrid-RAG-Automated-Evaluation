UV ?= uv
MSG ?= migration

.PHONY: up down logs ps test lint fmt typecheck migrate revision clean dev

up:
	@test -f .env || { echo "Missing .env; copy .env.example to .env first." >&2; exit 1; }
	docker compose up --build --detach --wait --wait-timeout 180

down:
	docker compose down --remove-orphans

logs:
	docker compose logs --follow --tail=100

ps:
	docker compose ps

test:
	cd backend && $(UV) run --locked pytest

lint:
	cd backend && $(UV) run --locked ruff check app tests migrations

fmt:
	cd backend && $(UV) run --locked ruff format app tests migrations

typecheck:
	cd backend && $(UV) run --locked mypy app

migrate:
	cd backend && $(UV) run --locked alembic upgrade head

revision:
	cd backend && $(UV) run --locked alembic revision --autogenerate -m "$(MSG)"

dev:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build --detach --wait --wait-timeout 180

clean:
	docker compose down --remove-orphans
	rm -rf backend/.pytest_cache backend/.mypy_cache backend/.ruff_cache
