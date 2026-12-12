#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  echo "Docker Engine with the Compose v2 plugin is required for this smoke test." >&2
  exit 2
fi
if [[ ! -f .env ]]; then
  echo "A local .env is required. Copy .env.example to .env and set frontend/backend API keys consistently." >&2
  exit 2
fi

docker compose up --detach --build --wait --wait-timeout 420
node frontend/scripts/compose-smoke.mjs
