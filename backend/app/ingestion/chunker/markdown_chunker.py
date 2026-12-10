"""Heading-aware Markdown chunking that treats fenced blocks atomically."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.errors import ChunkingError
from app.ingestion.chunker.models import Chunk, TokenCounter, build_header, make_chunk

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True, slots=True)
class _Section:
    start_line: int
    end_line: int
    heading_path: tuple[str, ...]


class MarkdownChunker:
    """Split Markdown by headings and token windows without splitting code fences."""

    def __init__(self, token_counter: TokenCounter, *, tiny_sibling_tokens: int = 32) -> None:
        if tiny_sibling_tokens < 0:
            raise ValueError("tiny_sibling_tokens must not be negative")
        self.token_counter = token_counter
        self.tiny_sibling_tokens = tiny_sibling_tokens

    def chunk(
        self,
        source: str,
        *,
        repo_id: str,
        path: str,
        commit_sha: str,
    ) -> list[Chunk]:
        """Produce exact-line Markdown chunks with heading-path headers."""
        lines = source.splitlines()
        if not lines or not any(line.strip() for line in lines):
            return []
        sections = _sections(lines)
        chunks: list[Chunk] = []
        for section in sections:
            chunks.extend(
                self._chunk_section(
                    lines=lines,
                    section=section,
                    repo_id=repo_id,
                    path=path,
                    commit_sha=commit_sha,
                )
            )
        return self._merge_tiny_siblings(chunks, lines, repo_id, path, commit_sha)

    def _chunk_section(
        self,
        *,
        lines: list[str],
        section: _Section,
        repo_id: str,
        path: str,
        commit_sha: str,
    ) -> list[Chunk]:
        boundaries = _markdown_safe_boundaries(lines, section.start_line, section.end_line)
        chunks: list[Chunk] = []
        start_line = section.start_line
        while start_line <= section.end_line:
            fitting = _largest_safe_end(
                lines=lines,
                start_line=start_line,
                end_line=section.end_line,
                safe_boundaries=boundaries,
                heading_path=section.heading_path,
                path=path,
                token_counter=self.token_counter,
            )
            heading_name = " > ".join(section.heading_path)
            chunks.append(
                make_chunk(
                    repo_id=repo_id,
                    path=path,
                    language="markdown",
                    symbol_name=heading_name,
                    symbol_kind="markdown",
                    start_line=start_line,
                    end_line=fitting,
                    source_lines=lines,
                    commit_sha=commit_sha,
                    token_counter=self.token_counter,
                )
            )
            start_line = fitting + 1
            while start_line <= section.end_line and not lines[start_line - 1].strip():
                start_line += 1
        return chunks

    def _merge_tiny_siblings(
        self,
        chunks: list[Chunk],
        lines: list[str],
        repo_id: str,
        path: str,
        commit_sha: str,
    ) -> list[Chunk]:
        merged: list[Chunk] = []
        for current in chunks:
            if not merged:
                merged.append(current)
                continue
            previous = merged[-1]
            if previous.end_line >= current.start_line or (
                previous.token_count > self.tiny_sibling_tokens
                and current.token_count > self.tiny_sibling_tokens
            ):
                merged.append(current)
                continue
            name = f"{previous.symbol_name} > {current.symbol_name}"
            start_line = previous.start_line
            end_line = current.end_line
            text = "\n".join(lines[start_line - 1 : end_line])
            header = build_header(
                path=path,
                symbol_name=name,
                symbol_kind="markdown",
                start_line=start_line,
                end_line=end_line,
            )
            if not self.token_counter.fits(header, text):
                merged.append(current)
                continue
            merged[-1] = make_chunk(
                repo_id=repo_id,
                path=path,
                language="markdown",
                symbol_name=name,
                symbol_kind="markdown",
                start_line=start_line,
                end_line=end_line,
                source_lines=lines,
                commit_sha=commit_sha,
                token_counter=self.token_counter,
            )
        return merged


def _sections(lines: list[str]) -> list[_Section]:
    stack: list[tuple[int, str]] = []
    current_path: tuple[str, ...] = ("preamble",)
    section_start = 1
    sections: list[_Section] = []
    fence_marker: str | None = None
    fence_length = 0

    for line_number, line in enumerate(lines, start=1):
        fence = _FENCE_RE.match(line)
        if fence_marker is not None:
            if fence is not None:
                marker = fence.group(1)
                if (
                    marker[0] == fence_marker
                    and len(marker) >= fence_length
                    and not fence.group(2).strip()
                ):
                    fence_marker = None
                    fence_length = 0
            continue
        if fence is not None:
            marker = fence.group(1)
            fence_marker = marker[0]
            fence_length = len(marker)
            continue

        heading = _HEADING_RE.match(line)
        if heading is None:
            continue
        level = len(heading.group(1))
        title = heading.group(2).strip()
        if line_number > section_start:
            sections.append(_Section(section_start, line_number - 1, current_path))
        stack = [(depth, value) for depth, value in stack if depth < level]
        stack.append((level, title))
        current_path = tuple(value for _, value in stack)
        section_start = line_number

    sections.append(_Section(section_start, len(lines), current_path))
    return [section for section in sections if section.start_line <= section.end_line]


def _markdown_safe_boundaries(lines: list[str], start_line: int, end_line: int) -> set[int]:
    boundaries: set[int] = set()
    fence_marker: str | None = None
    fence_length = 0
    for line_number in range(start_line, end_line + 1):
        line = lines[line_number - 1]
        fence = _FENCE_RE.match(line)
        if fence_marker is not None:
            if fence is not None:
                marker = fence.group(1)
                if (
                    marker[0] == fence_marker
                    and len(marker) >= fence_length
                    and not fence.group(2).strip()
                ):
                    boundaries.add(line_number)
                    fence_marker = None
                    fence_length = 0
            continue
        if fence is not None:
            marker = fence.group(1)
            fence_marker = marker[0]
            fence_length = len(marker)
            continue
        boundaries.add(line_number)
    if fence_marker is None:
        boundaries.add(end_line)
    return boundaries


def _largest_safe_end(
    *,
    lines: list[str],
    start_line: int,
    end_line: int,
    safe_boundaries: set[int],
    heading_path: tuple[str, ...],
    path: str,
    token_counter: TokenCounter,
) -> int:
    candidates = sorted(
        boundary for boundary in safe_boundaries if start_line <= boundary <= end_line
    )
    fitting: list[int] = []
    for candidate in candidates:
        text = "\n".join(lines[start_line - 1 : candidate])
        header = build_header(
            path=path,
            symbol_name=" > ".join(heading_path),
            symbol_kind="markdown",
            start_line=start_line,
            end_line=candidate,
        )
        if token_counter.fits(header, text):
            fitting.append(candidate)
        elif fitting:
            break
    if not fitting:
        raise ChunkingError(
            f"Markdown lines beginning at {start_line} cannot fit without splitting a fenced block"
        )
    return fitting[-1]
