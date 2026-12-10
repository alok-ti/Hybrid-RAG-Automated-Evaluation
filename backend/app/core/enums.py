"""Shared enums (contract C1)."""

from enum import StrEnum


class RetrievalMode(StrEnum):
    """How chunks are retrieved for a query."""

    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class JobStatus(StrEnum):
    """Lifecycle state of an ingestion job."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobStage(StrEnum):
    """Pipeline stage an ingestion job is currently executing."""

    CLONING = "cloning"
    DIFFING = "diffing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    FINALIZING = "finalizing"
