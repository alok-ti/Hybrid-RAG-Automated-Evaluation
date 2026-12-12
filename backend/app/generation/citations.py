"""Incremental citation validation that is invariant to stream chunking."""

from __future__ import annotations

import re

_MAX_CITATION_TAIL = 12
_CITATION_PREFIX_RE = re.compile(r"\[\s*[0-9]*(?:\s*,\s*[0-9]*)*\s*\Z")
_CITATION_RE = re.compile(r"\[\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]\Z")


class StreamingCitationParser:
    """Pass through prose, preserve valid citations, and remove invalid references.

    Citation syntax is recognized only outside Markdown inline and fenced code
    spans. At most twelve undecided citation characters are retained. Delimiter
    runs are represented by a count until their length and code-span role are
    known, so splitting a token across provider deltas does not change output.
    """

    def __init__(self, source_count: int) -> None:
        if isinstance(source_count, bool) or not isinstance(source_count, int) or source_count < 0:
            raise ValueError("source_count must be a non-negative integer")
        self.source_count = source_count
        self._candidate = ""
        self._pending_delimiter: str | None = None
        self._pending_delimiter_count = 0
        self._pending_at_fence_position = False
        self._fence_delimiter: str | None = None
        self._fence_length: int | None = None
        self._inline_ticks: int | None = None
        self._line_start = True
        self._line_start_spaces = 0
        self._used_sources: list[int] = []
        self._used_set: set[int] = set()
        self._hallucinated_count = 0
        self._finished = False

    @property
    def used_sources(self) -> tuple[int, ...]:
        """Return unique cited source numbers in first-use order."""
        return tuple(self._used_sources)

    @property
    def hallucinated_count(self) -> int:
        """Count out-of-range numbers removed from citation expressions."""
        return self._hallucinated_count

    def feed(self, text: str) -> str:
        """Consume one arbitrary provider delta and return safe text immediately."""
        if self._finished:
            raise RuntimeError("cannot feed a finished citation parser")
        if not isinstance(text, str):
            raise TypeError("citation parser input must be text")
        output: list[str] = []
        for character in text:
            if character in {"`", "~"}:
                self._consume_delimiter_character(character, output)
                continue
            self._resolve_delimiter_run(output)
            self._consume_character(character, output)
        return "".join(output)

    def finish(self) -> str:
        """Flush a trailing delimiter run or incomplete bracket as ordinary text."""
        if self._finished:
            return ""
        self._finished = True
        output: list[str] = []
        self._resolve_delimiter_run(output)
        if self._candidate:
            output.append(self._candidate)
            self._candidate = ""
        return "".join(output)

    def _consume_delimiter_character(self, character: str, output: list[str]) -> None:
        """Buffer adjacent Markdown delimiter characters across arbitrary chunks."""
        if self._pending_delimiter is not None and character != self._pending_delimiter:
            self._resolve_delimiter_run(output)
        if self._pending_delimiter is None:
            if self._candidate:
                output.append(self._candidate)
                self._candidate = ""
            self._pending_delimiter = character
            self._pending_at_fence_position = self._line_start and self._line_start_spaces <= 3
        self._pending_delimiter_count += 1
        self._advance_line_position(character)

    def _resolve_delimiter_run(self, output: list[str]) -> None:
        """Apply a complete backtick or tilde run to Markdown code-span state."""
        delimiter = self._pending_delimiter
        run_length = self._pending_delimiter_count
        at_fence_position = self._pending_at_fence_position
        self._pending_delimiter = None
        self._pending_delimiter_count = 0
        self._pending_at_fence_position = False
        if delimiter is None or run_length == 0:
            return

        output.append(delimiter * run_length)
        if self._fence_delimiter is not None:
            if (
                at_fence_position
                and delimiter == self._fence_delimiter
                and self._fence_length is not None
                and run_length >= self._fence_length
            ):
                self._fence_delimiter = None
                self._fence_length = None
            return
        if self._inline_ticks is not None:
            if delimiter == "`" and run_length == self._inline_ticks:
                self._inline_ticks = None
            return
        if at_fence_position and run_length >= 3:
            self._fence_delimiter = delimiter
            self._fence_length = run_length
        elif delimiter == "`":
            self._inline_ticks = run_length

    def _consume_character(self, character: str, output: list[str]) -> None:
        """Handle one non-delimiter character in the current Markdown state."""
        if self._fence_delimiter is not None or self._inline_ticks is not None:
            output.append(character)
            self._advance_line_position(character)
            return
        if not self._candidate:
            if character == "[":
                self._candidate = character
            else:
                output.append(character)
            self._advance_line_position(character)
            return

        possible = self._candidate + character
        if character == "]":
            self._resolve_candidate(possible, output)
            self._candidate = ""
            self._advance_line_position(character)
            return
        if character == "[":
            output.append(self._candidate)
            self._candidate = "["
            self._advance_line_position(character)
            return
        if len(possible) > _MAX_CITATION_TAIL or not _CITATION_PREFIX_RE.fullmatch(possible):
            output.append(possible)
            self._candidate = ""
            self._advance_line_position(character)
            return
        self._candidate = possible
        self._advance_line_position(character)

    def _advance_line_position(self, character: str) -> None:
        """Track whether a delimiter run occurs at a Markdown fence position."""
        if character in {"\r", "\n"}:
            self._line_start = True
            self._line_start_spaces = 0
        elif self._line_start and character == " ":
            self._line_start_spaces += 1
        else:
            self._line_start = False

    def _resolve_candidate(self, candidate: str, output: list[str]) -> None:
        """Validate a complete bracket expression and preserve only valid cites."""
        match = _CITATION_RE.fullmatch(candidate)
        if match is None:
            output.append(candidate)
            return
        numbers = [int(number.strip()) for number in match.group(1).split(",")]
        valid = [number for number in numbers if 1 <= number <= self.source_count]
        self._hallucinated_count += len(numbers) - len(valid)
        for number in valid:
            if number not in self._used_set:
                self._used_set.add(number)
                self._used_sources.append(number)
        if len(valid) == len(numbers):
            output.append(candidate)
        elif valid:
            output.append("[" + ", ".join(str(number) for number in valid) + "]")
