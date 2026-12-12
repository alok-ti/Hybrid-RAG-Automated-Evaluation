"""Low-cardinality process-local metrics in Prometheus text exposition format."""

from __future__ import annotations

import math
from threading import Lock
from typing import Literal

QueryOutcome = Literal["completed", "refused", "error", "partial", "cancelled"]
CacheResult = Literal["hit", "miss", "error", "disabled"]
RateLimitAction = Literal["query", "ingest", "evaluation"]
RateLimitResult = Literal["allowed", "limited", "backend_error"]

_QUERY_OUTCOMES: tuple[QueryOutcome, ...] = (
    "completed",
    "refused",
    "error",
    "partial",
    "cancelled",
)
_CACHE_RESULTS: tuple[CacheResult, ...] = ("hit", "miss", "error", "disabled")
_RATE_LIMIT_ACTIONS: tuple[RateLimitAction, ...] = ("query", "ingest", "evaluation")
_RATE_LIMIT_RESULTS: tuple[RateLimitResult, ...] = ("allowed", "limited", "backend_error")
_QUERY_STAGES = ("embed", "cache", "rewrite", "search", "rerank", "ttft", "total")
_BUCKETS_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class _Histogram:
    """Small fixed-bound histogram storing cumulative Prometheus bucket counts."""

    def __init__(self) -> None:
        self.buckets = [0] * len(_BUCKETS_SECONDS)
        self.count = 0
        self.total = 0.0

    def observe(self, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("metric observations must be finite and non-negative")
        for index, upper_bound in enumerate(_BUCKETS_SECONDS):
            if value <= upper_bound:
                self.buckets[index] += 1
        self.count += 1
        self.total += value

    def exposition(self, name: str, label: str | None = None) -> list[str]:
        """Render the histogram's bucket, sum, and count samples."""
        lines: list[str] = []
        label_prefix = f"{label}," if label else ""
        for upper_bound, count in zip(_BUCKETS_SECONDS, self.buckets, strict=True):
            lines.append(
                f'{name}_bucket{{{label_prefix}le="{_format_bound(upper_bound)}"}} {count}'
            )
        lines.append(f'{name}_bucket{{{label_prefix}le="+Inf"}} {self.count}')
        suffix = f"{{{label}}}" if label else ""
        lines.append(f"{name}_sum{suffix} {_format_number(self.total)}")
        lines.append(f"{name}_count{suffix} {self.count}")
        return lines


class MetricRegistry:
    """Track bounded counters, histograms, and one queue-depth gauge.

    Labels are deliberately limited to static operation names and outcomes.
    Repository IDs, API keys, request IDs, file paths, and query text must never
    be used as metric labels.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._query_log_failures = 0
        self._query_requests = {outcome: 0 for outcome in _QUERY_OUTCOMES}
        self._query_durations = {outcome: _Histogram() for outcome in _QUERY_OUTCOMES}
        self._query_stage_durations = {stage: _Histogram() for stage in _QUERY_STAGES}
        self._cache_operations = {result: 0 for result in _CACHE_RESULTS}
        self._rate_limit_decisions = {
            (action, result): 0 for action in _RATE_LIMIT_ACTIONS for result in _RATE_LIMIT_RESULTS
        }
        self._arq_queue_depth: int | None = None
        self._queue_depth_scrape_failures = 0

    def increment_query_log_failure(self) -> None:
        """Count one swallowed query-log persistence failure."""
        with self._lock:
            self._query_log_failures += 1

    @property
    def query_log_failures(self) -> int:
        """Return the current process-local query-log failure count."""
        with self._lock:
            return self._query_log_failures

    def record_query(
        self,
        *,
        outcome: QueryOutcome,
        cache_result: CacheResult,
        stage_durations_seconds: dict[str, float],
    ) -> None:
        """Record one query terminal outcome and its bounded stage measurements."""
        if outcome not in _QUERY_OUTCOMES or cache_result not in _CACHE_RESULTS:
            raise ValueError("query metric label is not recognized")
        unknown_stages = set(stage_durations_seconds) - set(_QUERY_STAGES)
        if unknown_stages:
            raise ValueError("query metric stage is not recognized")
        if any(not math.isfinite(value) or value < 0 for value in stage_durations_seconds.values()):
            raise ValueError("query metric durations must be finite and non-negative")
        with self._lock:
            self._query_requests[outcome] += 1
            self._cache_operations[cache_result] += 1
            for stage, value in stage_durations_seconds.items():
                self._query_stage_durations[stage].observe(value)
            total = stage_durations_seconds.get("total")
            if total is not None:
                self._query_durations[outcome].observe(total)

    def record_rate_limit_decision(
        self,
        *,
        action: RateLimitAction,
        result: RateLimitResult,
    ) -> None:
        """Count a rate-limit decision using only fixed action/result labels."""
        if action not in _RATE_LIMIT_ACTIONS or result not in _RATE_LIMIT_RESULTS:
            raise ValueError("rate-limit metric label is not recognized")
        with self._lock:
            self._rate_limit_decisions[(action, result)] += 1

    def set_arq_queue_depth(self, depth: int | None) -> None:
        """Set or clear the most recently observed ARQ queue depth."""
        if depth is not None and (isinstance(depth, bool) or depth < 0):
            raise ValueError("queue depth must be a non-negative integer")
        with self._lock:
            self._arq_queue_depth = depth

    def increment_queue_depth_scrape_failure(self) -> None:
        """Count a failed queue-depth scrape without failing the metrics endpoint."""
        with self._lock:
            self._queue_depth_scrape_failures += 1
            self._arq_queue_depth = None

    def render_prometheus(self) -> str:
        """Render all known series in the Prometheus text exposition format."""
        with self._lock:
            lines = [
                "# HELP rag_query_requests_total Terminal query stream outcomes.",
                "# TYPE rag_query_requests_total counter",
            ]
            for outcome in _QUERY_OUTCOMES:
                lines.append(
                    f'rag_query_requests_total{{outcome="{outcome}"}} '
                    f"{self._query_requests[outcome]}"
                )

            lines.extend(
                [
                    "# HELP rag_query_duration_seconds End-to-end query stream duration.",
                    "# TYPE rag_query_duration_seconds histogram",
                ]
            )
            for outcome in _QUERY_OUTCOMES:
                lines.extend(
                    self._query_durations[outcome].exposition(
                        "rag_query_duration_seconds",
                        f'outcome="{outcome}"',
                    )
                )

            lines.extend(
                [
                    "# HELP rag_query_stage_duration_seconds Query processing stage duration.",
                    "# TYPE rag_query_stage_duration_seconds histogram",
                ]
            )
            for stage in _QUERY_STAGES:
                lines.extend(
                    self._query_stage_durations[stage].exposition(
                        "rag_query_stage_duration_seconds",
                        f'stage="{stage}"',
                    )
                )

            lines.extend(
                [
                    "# HELP rag_cache_operations_total Semantic cache operation outcomes.",
                    "# TYPE rag_cache_operations_total counter",
                ]
            )
            for result in _CACHE_RESULTS:
                lines.append(
                    f'rag_cache_operations_total{{result="{result}"}} '
                    f"{self._cache_operations[result]}"
                )

            lines.extend(
                [
                    "# HELP api_rate_limit_decisions_total Redis rate-limit decisions.",
                    "# TYPE api_rate_limit_decisions_total counter",
                ]
            )
            for action in _RATE_LIMIT_ACTIONS:
                for rate_result in _RATE_LIMIT_RESULTS:
                    metric_name = "api_rate_limit_decisions_total"
                    labels = f'action="{action}",result="{rate_result}"'
                    lines.append(
                        f"{metric_name}{{{labels}}} "
                        f"{self._rate_limit_decisions[(action, rate_result)]}"
                    )

            lines.extend(
                [
                    "# HELP query_log_failures_total Query-log writes that failed at logging.",
                    "# TYPE query_log_failures_total counter",
                    f"query_log_failures_total {self._query_log_failures}",
                    "# HELP metrics_queue_depth_scrape_failures_total Failed ARQ queue scrapes.",
                    "# TYPE metrics_queue_depth_scrape_failures_total counter",
                    f"metrics_queue_depth_scrape_failures_total "
                    f"{self._queue_depth_scrape_failures}",
                ]
            )
            if self._arq_queue_depth is not None:
                lines.extend(
                    [
                        "# HELP arq_queue_depth Jobs waiting in the configured ARQ queue.",
                        "# TYPE arq_queue_depth gauge",
                        f"arq_queue_depth {self._arq_queue_depth}",
                    ]
                )
        return "\n".join(lines) + "\n"


def _format_bound(value: float) -> str:
    """Use stable short decimal strings for finite Prometheus boundaries."""
    return f"{value:g}"


def _format_number(value: float) -> str:
    """Format finite floating point samples without scientific surprises at zero."""
    return "0" if value == 0 else f"{value:.12g}"
