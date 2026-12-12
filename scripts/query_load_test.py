#!/usr/bin/env python3
"""Run bounded concurrent POST /query SSE requests with async HTTPX streaming."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from typing import NotRequired, TypedDict

import httpx


class RequestResult(TypedDict):
    """Minimal aggregate for one request; intentionally excludes response text."""

    status_code: int | None
    elapsed_seconds: float
    first_event_seconds: float | None
    terminal_event: str | None
    ok: bool
    error_type: NotRequired[str]


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return a nearest-rank percentile for observed request durations."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) - 1) * percentile)))
    return ordered[index]


async def _run_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    *,
    url: str,
    payload: dict[str, object],
    api_key: str | None,
) -> RequestResult:
    """Consume one SSE response fully without retaining generated answer text."""
    headers = {"Accept": "text/event-stream"}
    if api_key:
        headers["X-API-Key"] = api_key
    started = time.perf_counter()
    first_event_seconds: float | None = None
    terminal_event: str | None = None
    try:
        async with semaphore, client.stream("POST", url, json=payload, headers=headers) as response:
            async for line in response.aiter_lines():
                if first_event_seconds is None and line.startswith(("event:", "data:")):
                    first_event_seconds = time.perf_counter() - started
                if line.startswith("event: ") and line.removeprefix("event: ") in {
                    "done",
                    "error",
                }:
                    terminal_event = line.removeprefix("event: ")
            elapsed = time.perf_counter() - started
            return {
                "status_code": response.status_code,
                "elapsed_seconds": elapsed,
                "first_event_seconds": first_event_seconds,
                "terminal_event": terminal_event,
                "ok": response.status_code == 200 and terminal_event == "done",
            }
    except (httpx.HTTPError, TimeoutError) as exc:
        return {
            "status_code": None,
            "elapsed_seconds": time.perf_counter() - started,
            "first_event_seconds": first_event_seconds,
            "terminal_event": None,
            "ok": False,
            "error_type": type(exc).__name__,
        }


async def _run(args: argparse.Namespace) -> int:
    timeout = httpx.Timeout(
        connect=args.connect_timeout, read=args.read_timeout, write=30.0, pool=30.0
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    api_key = os.environ.get(args.api_key_env, "").strip() or None
    payload: dict[str, object] = {
        "repo_id": args.repo_id,
        "query": args.query,
        "mode": args.mode,
        "use_cache": False,
    }
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        results = await asyncio.gather(
            *(
                _run_one(
                    client,
                    semaphore,
                    url=args.url,
                    payload=payload,
                    api_key=api_key,
                )
                for _ in range(args.requests)
            )
        )

    status_counts = Counter(
        str(result["status_code"]) if result["status_code"] is not None else "transport_error"
        for result in results
    )
    elapsed = [float(result["elapsed_seconds"]) for result in results]
    first_event = [
        float(result["first_event_seconds"])
        for result in results
        if result["first_event_seconds"] is not None
    ]
    failures = sum(not bool(result["ok"]) for result in results)
    report = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "status_counts": dict(sorted(status_counts.items())),
        "completed_streams": sum(result["terminal_event"] == "done" for result in results),
        "failed_streams": failures,
        "elapsed_seconds": {
            "p50": statistics.median(elapsed) if elapsed else None,
            "p95": _percentile(elapsed, 0.95),
        },
        "time_to_first_event_seconds": {
            "p50": statistics.median(first_event) if first_event else None,
            "p95": _percentile(first_event, 0.95),
        },
        "error_types": dict(
            sorted(
                Counter(
                    str(result["error_type"]) for result in results if "error_type" in result
                ).items()
            )
        ),
    }
    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scripts/query_load_test.py",
        description=(
            "Measure bounded concurrent async HTTPX SSE requests; "
            "prints no query or answer text."
        ),
    )
    parser.add_argument("--url", default="http://localhost:8000/query")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--query", default="Summarize the indexed repository architecture.")
    parser.add_argument("--mode", choices=("dense", "hybrid", "hybrid_rerank"), default="hybrid")
    parser.add_argument("--api-key-env", default="BACKEND_API_KEY")
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--read-timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    if args.requests < 1 or args.requests > 1000:
        parser.error("--requests must be between 1 and 1000")
    if args.concurrency < 1 or args.concurrency > 100:
        parser.error("--concurrency must be between 1 and 100")
    if not 0.1 <= args.connect_timeout <= 120 or not 1 <= args.read_timeout <= 3600:
        parser.error("timeouts are outside their accepted bounds")
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
