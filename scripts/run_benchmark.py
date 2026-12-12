#!/usr/bin/env python3
"""Launch the exact-mode Phase 3 A/B benchmark from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_PATH = _REPOSITORY_ROOT / "backend"
sys.path.insert(0, str(_BACKEND_PATH))

from app.evaluation.ab_benchmark import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
