"""Wall-clock stage timings for streamed query responses."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(slots=True)
class QueryTimings:
    """Collect the C9 latency fields using a monotonic clock."""

    embed_ms: float = 0.0
    cache_ms: float = 0.0
    rewrite_ms: float = 0.0
    search_ms: float = 0.0
    rerank_ms: float = 0.0
    ttft_ms: float | None = None
    _started_at: float = field(default_factory=time.perf_counter, repr=False)

    def set_retrieval_stages(self, stage_timings_ms: Mapping[str, float]) -> None:
        """Copy validated timing components returned by the retrieval pipeline."""
        self.embed_ms = _valid_duration(stage_timings_ms.get("query_embedding", 0.0))
        self.rewrite_ms = _valid_duration(stage_timings_ms.get("rewrite", 0.0))
        self.search_ms = _valid_duration(stage_timings_ms.get("retrieval", 0.0))
        self.rerank_ms = _valid_duration(stage_timings_ms.get("rerank", 0.0))

    def mark_first_token(self, at: float | None = None) -> None:
        """Record time to the first non-empty upstream text delta once."""
        if self.ttft_ms is None:
            observed_at = time.perf_counter() if at is None else at
            self.ttft_ms = _valid_duration((observed_at - self._started_at) * 1000.0)

    def as_payload(self) -> dict[str, float | None]:
        """Return precisely the telemetry fields defined by C9."""
        return {
            "embed_ms": self.embed_ms,
            "cache_ms": self.cache_ms,
            "rewrite_ms": self.rewrite_ms,
            "search_ms": self.search_ms,
            "rerank_ms": self.rerank_ms,
            "ttft_ms": self.ttft_ms,
            "total_ms": _valid_duration((time.perf_counter() - self._started_at) * 1000.0),
        }


def _valid_duration(value: float) -> float:
    """Reject invalid timing values rather than serializing NaN or infinity."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("timings must be finite and non-negative")
    return value
