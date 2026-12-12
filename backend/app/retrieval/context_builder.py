"""Build a bounded, numbered, injection-resistant context block."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape

from app.core.errors import ContextBuildError
from app.retrieval.pipeline import PipelineChunk

_CLOSING_SOURCE_TAG_RE = re.compile(r"</source(?=\s|>)", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ContextSource:
    """One numbered retrieved chunk and the citation metadata for that number."""

    number: int
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    score: float
    language: str
    symbol: str


@dataclass(frozen=True, slots=True)
class ContextBundle:
    """Rendered sources and source-number mappings for citations and evaluation."""

    prompt_block: str
    sources: tuple[ContextSource, ...]
    chunks: tuple[PipelineChunk, ...]

    @property
    def source_map(self) -> dict[int, ContextSource]:
        """Map every emitted source number to its retrieved chunk metadata."""
        return {source.number: source for source in self.sources}

    @property
    def number_to_chunk(self) -> dict[int, PipelineChunk]:
        """Return each emitted source number mapped to its original ranked chunk."""
        if len(self.chunks) != len(self.sources):
            raise RuntimeError("context source and chunk mappings are inconsistent")
        return {
            source.number: chunk for source, chunk in zip(self.sources, self.chunks, strict=True)
        }

    @property
    def number_to_chunk_id(self) -> dict[int, str]:
        """Return the narrow ``n -> chunk_id`` map used by citation validators."""
        return {number: chunk.hit.point_id for number, chunk in self.number_to_chunk.items()}


class ContextBuilder:
    """Deduplicate ranked chunks and greedily render them within a token budget."""

    def __init__(self, token_counter: Callable[[str], int], max_tokens: int) -> None:
        if not callable(token_counter):
            raise ValueError("token_counter must be callable")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        self._token_counter = token_counter
        self.max_tokens = max_tokens

    def build(self, ranked_chunks: Sequence[PipelineChunk]) -> ContextBundle:
        """Return the highest-ranked non-contained sources that fit the budget."""
        candidates = self._drop_duplicates_and_contained(ranked_chunks)
        selected_blocks: list[str] = []
        selected_sources: list[ContextSource] = []
        selected_chunks: list[PipelineChunk] = []
        for chunk in candidates:
            hit = chunk.hit
            if hit.text is None or not hit.text.strip():
                raise ContextBuildError(f"Retrieved chunk {hit.point_id!r} has no source text")
            if not math.isfinite(chunk.score):
                raise ContextBuildError(f"Retrieved chunk {hit.point_id!r} has an invalid score")
            source_number = len(selected_sources) + 1
            source = ContextSource(
                number=source_number,
                chunk_id=hit.point_id,
                path=hit.span.path,
                start_line=hit.span.start_line,
                end_line=hit.span.end_line,
                score=chunk.score,
                language=hit.language or "unknown",
                symbol=_symbol_label(hit.symbol_name, hit.symbol_kind),
            )
            block = _render_source(source, hit.text)
            candidate_blocks = [*selected_blocks, block]
            candidate_prompt = "\n\n".join(candidate_blocks)
            if self._count_tokens(candidate_prompt) > self.max_tokens:
                continue
            selected_blocks.append(block)
            selected_sources.append(source)
            selected_chunks.append(chunk)
        return ContextBundle(
            prompt_block="\n\n".join(selected_blocks),
            sources=tuple(selected_sources),
            chunks=tuple(selected_chunks),
        )

    def _drop_duplicates_and_contained(
        self,
        ranked_chunks: Sequence[PipelineChunk],
    ) -> list[PipelineChunk]:
        seen_point_ids: set[str] = set()
        seen_span_text: set[tuple[str, int, int, str | None]] = set()
        higher_ranges: dict[str, list[tuple[int, int]]] = {}
        candidates: list[PipelineChunk] = []
        for chunk in ranked_chunks:
            hit = chunk.hit
            span_key = (hit.span.path, hit.span.start_line, hit.span.end_line, hit.text)
            if hit.point_id in seen_point_ids or span_key in seen_span_text:
                continue
            seen_point_ids.add(hit.point_id)
            seen_span_text.add(span_key)
            path_ranges = higher_ranges.setdefault(hit.span.path, [])
            if any(
                start <= hit.span.start_line and end >= hit.span.end_line
                for start, end in path_ranges
            ):
                continue
            path_ranges.append((hit.span.start_line, hit.span.end_line))
            candidates.append(chunk)
        return candidates

    def _count_tokens(self, text: str) -> int:
        """Validate the injected model-token counter before using its result."""
        try:
            count = self._token_counter(text)
        except Exception as exc:
            raise ContextBuildError("Context token counting failed") from exc
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ContextBuildError("Context token counter returned an invalid count")
        return count


def _symbol_label(symbol_name: str | None, symbol_kind: str | None) -> str:
    """Create a readable symbol label without trusting it as an attribute value."""
    values = [value for value in (symbol_kind, symbol_name) if value]
    return " ".join(values) if values else "unknown"


def _render_source(source: ContextSource, code: str) -> str:
    """Render escaped metadata and neutralize any code-supplied closing tag."""
    path = escape(source.path, quote=True)
    language = escape(source.language, quote=True)
    symbol = escape(source.symbol, quote=True)
    safe_code = _CLOSING_SOURCE_TAG_RE.sub("&lt;/source", code)
    return (
        f'<source id="{source.number}" path="{path}" '
        f'lines="{source.start_line}-{source.end_line}" '
        f'language="{language}" symbol="{symbol}">\n'
        f"{safe_code}\n"
        "</source>"
    )
