"""Chunk data model, tokenizer adapter, and deterministic identity helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid5

from app.core.errors import ChunkingError


@dataclass(frozen=True, slots=True)
class TokenCounter:
    """Count model tokens without applying truncation."""

    encode: Callable[[str], Sequence[int]]
    max_sequence_length: int

    def __post_init__(self) -> None:
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")

    def count(self, text: str) -> int:
        """Return the exact special-token-inclusive count for an input string."""
        return len(self.encode(text))

    def fits(self, header: str, text: str) -> bool:
        """Check the complete embedding input, including context header, for truncation."""
        return self.count(f"{header}\n{text}") <= self.max_sequence_length


@dataclass(frozen=True, slots=True)
class Chunk:
    """Line-accurate, deduplicated chunk and its C5 Qdrant payload fields."""

    repo_id: str
    path: str
    language: str
    symbol_name: str
    symbol_kind: str
    start_line: int
    end_line: int
    content_hash: str
    commit_sha: str
    is_test: bool
    token_count: int
    text: str
    header: str
    point_id: str

    def __post_init__(self) -> None:
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError("Chunk line ranges must be 1-based and inclusive")
        if not self.path or not self.repo_id or not self.point_id:
            raise ValueError("Chunk identity fields must not be empty")
        if self.token_count < 0:
            raise ValueError("token_count must not be negative")

    def to_payload(self) -> dict[str, str | int | bool]:
        """Return the exact C5 payload, excluding Qdrant's point ID."""
        return {
            "repo_id": self.repo_id,
            "path": self.path,
            "language": self.language,
            "symbol_name": self.symbol_name,
            "symbol_kind": self.symbol_kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "content_hash": self.content_hash,
            "commit_sha": self.commit_sha,
            "is_test": self.is_test,
            "token_count": self.token_count,
            "text": self.text,
            "header": self.header,
        }


def make_chunk(
    *,
    repo_id: str,
    path: str,
    language: str,
    symbol_name: str,
    symbol_kind: str,
    start_line: int,
    end_line: int,
    source_lines: Sequence[str],
    commit_sha: str,
    token_counter: TokenCounter,
    class_name: str | None = None,
) -> Chunk:
    """Construct a C5 chunk from exact 1-based inclusive source lines."""
    if start_line < 1 or end_line < start_line or end_line > len(source_lines):
        raise ChunkingError("Chunk line range is outside the source file")
    text = "\n".join(source_lines[start_line - 1 : end_line])
    header = build_header(
        path=path,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        start_line=start_line,
        end_line=end_line,
        class_name=class_name,
    )
    token_count = token_counter.count(f"{header}\n{text}")
    if token_count > token_counter.max_sequence_length:
        raise ChunkingError(
            f"Chunk lines {start_line}-{end_line} exceed the embedding model token limit"
        )
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    try:
        namespace = UUID(repo_id)
    except ValueError as exc:
        raise ChunkingError("Chunk repository identity must be a UUID") from exc
    point_name = f"{path}\0{start_line}\0{end_line}\0{content_hash}"
    point_id = str(uuid5(namespace, point_name))
    return Chunk(
        repo_id=repo_id,
        path=path,
        language=language,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        start_line=start_line,
        end_line=end_line,
        content_hash=content_hash,
        commit_sha=commit_sha,
        is_test=is_test_path(path),
        token_count=token_count,
        text=text,
        header=header,
        point_id=point_id,
    )


def build_header(
    *,
    path: str,
    symbol_name: str,
    symbol_kind: str,
    start_line: int,
    end_line: int,
    class_name: str | None = None,
) -> str:
    """Create a short retrieval context header with the chunk's line range."""
    if symbol_kind == "class":
        context = f"class {symbol_name}"
    elif symbol_kind == "method" and class_name:
        context = f"class {class_name} | def {symbol_name}"
    elif symbol_kind == "function" or symbol_kind == "method":
        context = f"def {symbol_name}"
    elif symbol_kind == "module":
        context = f"module {symbol_name}"
    elif class_name is not None:
        context = f"class {class_name} | {symbol_kind} {symbol_name}"
    else:
        context = f"{symbol_kind} {symbol_name}"
    return f"# {path} | {context} (lines {start_line}-{end_line})"


def is_test_path(path: str) -> bool:
    """Classify common test directories and file naming conventions."""
    parts = path.casefold().split("/")
    name = parts[-1]
    return (
        any(part in {"test", "tests", "__tests__"} for part in parts[:-1])
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
        or name.endswith("_test.go")
    )
