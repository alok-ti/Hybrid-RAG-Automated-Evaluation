#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  echo "Docker Engine with the Compose v2 plugin is required." >&2
  exit 2
fi
if ! command -v node >/dev/null 2>&1; then
  echo "Node.js is required to run the host-side smoke assertions." >&2
  exit 2
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "Created .env from .env.example; review local credentials and ports before exposure."
fi

# Skip the optional local cross-encoder for this smoke boot; the normal embedding
# model is still loaded and cached in the Compose model volume.
compose_args=(up --detach)
if [[ "${CLEAN_CLONE_SMOKE_SKIP_BUILD:-0}" != "1" ]]; then
  compose_args+=(--build)
fi
compose_args+=(--wait --wait-timeout "${CLEAN_CLONE_SMOKE_WAIT_SECONDS:-900}")
RERANKER_ENABLED=false docker compose "${compose_args[@]}"

frontend_port="$(sed -n 's/^FRONTEND_PORT=//p' .env | head -n 1)"
FRONTEND_PORT="${frontend_port:-3000}" node frontend/scripts/compose-smoke.mjs

echo "Clean-clone smoke passed. Services remain running; use 'docker compose down' to stop them."
