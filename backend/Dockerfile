FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_PROGRESS=1

RUN apt-get update \
    && apt-get install --yes --no-install-recommends git=1:2.39.5-0+deb12u3 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir uv==0.13.14

WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --locked --no-dev

COPY backend/app ./app
COPY backend/prompts ./prompts
COPY backend/migrations ./migrations
COPY evals /app/evals
COPY backend/alembic.ini ./alembic.ini

RUN useradd --uid 10001 --user-group --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /data/repos /data/models \
    && chown -R appuser:appuser /app/backend /data

ENV PATH="/app/backend/.venv/bin:${PATH}" \
    PYTHONPATH="/app/backend"

USER appuser:appuser

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
