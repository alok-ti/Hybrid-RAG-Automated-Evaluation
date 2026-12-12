#!/usr/bin/env python3
"""Measure one API cache miss and repeated semantic-cache hits over SSE."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from typing import Any, TypedDict
from uuid import UUID

import httpx


class CacheLatencyResult(TypedDict):
    """Small cache/telemetry summary retained for one API request."""

    cache_hit: object
    refused: object
    cached: object
    citation_count: int
    telemetry: dict[str, Any]


def _positive_integer(value: str) -> int:
    """Parse a positive integer command-line count."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _positive_float(value: str) -> float:
    """Parse a finite positive timeout."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("timeout must be a positive finite number")
    return parsed


def _uuid(value: str) -> str:
    """Parse and canonicalize a repository UUID."""
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("repo-id must be a UUID") from exc


def _build_parser() -> argparse.ArgumentParser:
    """Create the live-request benchmark command."""
    parser = argparse.ArgumentParser(
        prog="scripts/cache_latency.py",
        description=(
            "Send one cacheable cold request followed by warm repetitions. "
            "The script aborts if the first request was already a cache hit."
        ),
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("RAG_API_URL", "http://localhost:8000")
    )
    parser.add_argument("--repo-id", required=True, type=_uuid)
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--mode",
        choices=("dense", "hybrid", "hybrid_rerank"),
        default="hybrid_rerank",
    )
    parser.add_argument("--warm-samples", type=_positive_integer, default=5)
    parser.add_argument("--timeout-seconds", type=_positive_float, default=180.0)
    return parser


async def _send_query(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, object],
) -> tuple[float, CacheLatencyResult]:
    """Post one JSON request, collect C9 SSE metadata, and measure wall time."""
    started = time.perf_counter()
    events: dict[str, list[object]] = {}
    event_name: str | None = None
    data_lines: list[str] = []
    async with client.stream("POST", f"{base_url.rstrip('/')}/query", json=payload) as response:
        if response.status_code != 200:
            raise RuntimeError(f"query endpoint returned HTTP {response.status_code}")
        async for line in response.aiter_lines():
            if not line:
                _append_event(events, event_name, data_lines)
                event_name = None
                data_lines.clear()
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_lines.append(line.removeprefix("data: "))
    _append_event(events, event_name, data_lines)
    elapsed_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
    response_data = _summarize_events(events)
    return elapsed_ms, response_data


def _append_event(
    events: dict[str, list[object]],
    event_name: str | None,
    data_lines: Sequence[str],
) -> None:
    """Decode one completed SSE event block into its data map."""
    if event_name is None or not data_lines:
        return
    try:
        data = json.loads("\n".join(data_lines))
    except json.JSONDecodeError as exc:
        raise RuntimeError("query endpoint emitted invalid SSE JSON") from exc
    events.setdefault(event_name, []).append(data)


def _summarize_events(events: dict[str, list[object]]) -> CacheLatencyResult:
    """Validate expected terminal events and retain cache/timing/citation evidence."""
    meta = _one_object(events, "meta")
    done = _one_object(events, "done")
    telemetry = _one_object(events, "telemetry")
    citations = events.get("citations", [])
    if not citations or not isinstance(citations[-1], list):
        raise RuntimeError("query completed without a citations event")
    if events.get("error"):
        raise RuntimeError("query endpoint emitted an error event")
    return {
        "cache_hit": meta.get("cache_hit"),
        "refused": done.get("refused"),
        "cached": done.get("cached"),
        "citation_count": len(citations[-1]),
        "telemetry": telemetry,
    }


def _one_object(events: dict[str, list[object]], name: str) -> dict[str, Any]:
    """Return one required event payload as an object."""
    values = events.get(name, [])
    if len(values) != 1 or not isinstance(values[0], dict):
        raise RuntimeError(f"query endpoint did not emit exactly one {name} event")
    return values[0]


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Compute an interpolated latency percentile from measured samples."""
    if not values:
        raise ValueError("latency percentile requires at least one sample")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


async def _run(args: argparse.Namespace) -> dict[str, object]:
    """Measure a miss followed by N verified warm-cache hits."""
    if not args.query.strip():
        raise RuntimeError("query must not be blank")
    payload: dict[str, object] = {
        "repo_id": args.repo_id,
        "query": args.query,
        "mode": args.mode,
        "use_cache": True,
    }
    timeout = httpx.Timeout(args.timeout_seconds, connect=min(args.timeout_seconds, 15.0))
    async with httpx.AsyncClient(timeout=timeout) as client:
        cold_elapsed_ms, cold_result = await _send_query(client, args.base_url, payload)
        if cold_result["cache_hit"] is not False:
            raise RuntimeError(
                "the first request was not a cache miss; use a novel query or clear this "
                "repository's cache before measuring"
            )
        if cold_result["refused"] is not False or cold_result["citation_count"] < 1:
            raise RuntimeError("cold request did not produce a cited, non-refused answer")

        warm_elapsed_ms: list[float] = []
        warm_cache_ms: list[float] = []
        for _sample_index in range(args.warm_samples):
            elapsed_ms, result = await _send_query(client, args.base_url, payload)
            if result["cache_hit"] is not True or result["cached"] is not True:
                raise RuntimeError("warm request did not use the semantic answer cache")
            if result["refused"] is not False or result["citation_count"] < 1:
                raise RuntimeError("warm cache hit lost its grounded citations")
            telemetry = result["telemetry"]
            if not isinstance(telemetry, dict):
                raise RuntimeError("query telemetry is malformed")
            cache_ms = telemetry.get("cache_ms")
            if isinstance(cache_ms, bool) or not isinstance(cache_ms, int | float):
                raise RuntimeError("cache telemetry omitted numeric cache_ms")
            warm_elapsed_ms.append(elapsed_ms)
            warm_cache_ms.append(float(cache_ms))

    return {
        "schema_version": 1,
        "query_sha256": hashlib.sha256(args.query.encode("utf-8")).hexdigest(),
        "repo_id": args.repo_id,
        "mode": args.mode,
        "warm_sample_count": len(warm_elapsed_ms),
        "cold_miss": {
            "wall_ms": cold_elapsed_ms,
            "cache_lookup_ms": _number_from_telemetry(cold_result["telemetry"], "cache_ms"),
            "embedding_ms": _number_from_telemetry(cold_result["telemetry"], "embed_ms"),
            "search_ms": _number_from_telemetry(cold_result["telemetry"], "search_ms"),
            "rerank_ms": _number_from_telemetry(cold_result["telemetry"], "rerank_ms"),
            "citation_count": cold_result["citation_count"],
        },
        "warm_hits": {
            "wall_ms_samples": warm_elapsed_ms,
            "wall_ms_median": statistics.median(warm_elapsed_ms),
            "wall_ms_p95": _percentile(warm_elapsed_ms, 95.0),
            "cache_lookup_ms_samples": warm_cache_ms,
            "cache_lookup_ms_median": statistics.median(warm_cache_ms),
            "citation_count": cold_result["citation_count"],
        },
        "client_hardware": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not reported by runtime",
            "logical_cpu_count": os.cpu_count(),
            "server_hardware": "not reported by the HTTP API",
        },
    }


def _number_from_telemetry(value: object, field_name: str) -> float | None:
    """Read a finite numeric telemetry field when supplied by the API."""
    if not isinstance(value, dict):
        return None
    field = value.get(field_name)
    if isinstance(field, bool) or not isinstance(field, int | float):
        return None
    return float(field) if math.isfinite(float(field)) else None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cold/warm latency check and print only measured values."""
    args = _build_parser().parse_args(argv)
    try:
        report = asyncio.run(_run(args))
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"Cache latency measurement failed: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
