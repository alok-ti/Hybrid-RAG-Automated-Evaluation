"""Token-bounded fallback line chunking for unknown or malformed source."""

from __future__ import annotations

from collections.abc import Iterable

from app.core.errors import ChunkingError
from app.ingestion.chunker.models import Chunk, TokenCounter, make_chunk


def chunk_lines(
    source: str,
    *,
    repo_id: str,
    path: str,
    language: str,
    commit_sha: str,
    token_counter: TokenCounter,
    overlap_lines: int = 2,
) -> list[Chunk]:
    """Split source into deterministic token-bounded windows with small overlap."""
    if overlap_lines < 0:
        raise ValueError("overlap_lines must not be negative")
    lines = source.splitlines()
    if not lines:
        return []
    nonblank = [index for index, line in enumerate(lines, start=1) if line.strip()]
    if not nonblank:
        return []

    final_line = nonblank[-1]
    safe_boundaries = {
        line_number for line_number, line in enumerate(lines, start=1) if not line.strip()
    }
    chunks: list[Chunk] = []
    start_line = nonblank[0]
    while start_line <= final_line:
        fitting_end = _largest_fitting_end(
            lines=lines,
            start_line=start_line,
            final_line=final_line,
            path=path,
            token_counter=token_counter,
            preferred_boundaries=safe_boundaries,
        )
        chunks.append(
            make_chunk(
                repo_id=repo_id,
                path=path,
                language=language,
                symbol_name="module",
                symbol_kind="module",
                start_line=start_line,
                end_line=fitting_end,
                source_lines=lines,
                commit_sha=commit_sha,
                token_counter=token_counter,
            )
        )
        if fitting_end >= final_line:
            break
        next_start = max(start_line + 1, fitting_end - overlap_lines + 1)
        while next_start <= final_line and not lines[next_start - 1].strip():
            next_start += 1
        start_line = next_start
    return chunks


def _largest_fitting_end(
    *,
    lines: list[str],
    start_line: int,
    final_line: int,
    path: str,
    token_counter: TokenCounter,
    preferred_boundaries: Iterable[int],
) -> int:
    """Find the largest line range that fits, preferring blank-line boundaries."""
    low = start_line
    high = final_line
    fitting_end = start_line - 1
    while low <= high:
        candidate = (low + high) // 2
        header = _fallback_header(path, start_line, candidate)
        text = "\n".join(lines[start_line - 1 : candidate])
        if token_counter.fits(header, text):
            fitting_end = candidate
            low = candidate + 1
        else:
            high = candidate - 1

    if fitting_end < start_line:
        raise ChunkingError(f"Source line {start_line} cannot fit the embedding model token limit")

    for candidate in range(fitting_end + 1, min(final_line, fitting_end + 3) + 1):
        header = _fallback_header(path, start_line, candidate)
        text = "\n".join(lines[start_line - 1 : candidate])
        if token_counter.fits(header, text):
            fitting_end = candidate
        else:
            break

    preferred = [
        boundary for boundary in preferred_boundaries if start_line <= boundary <= fitting_end
    ]
    if preferred:
        return max(preferred)
    return fitting_end


def _fallback_header(path: str, start_line: int, end_line: int) -> str:
    return f"# {path} | module module (lines {start_line}-{end_line})"
