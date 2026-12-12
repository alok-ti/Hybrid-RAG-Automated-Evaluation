"""Deterministic normalization and repository-query hint extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.ingestion.sparse import tokenize_code

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LANGUAGE_RE = re.compile(
    r"\b(?:in|using|written\s+in)\s+(?P<language>c\+\+|c#|python|py|javascript|js|"
    r"typescript|ts|tsx|jsx|go|golang|rust|rs|java|cpp|csharp|cs|ruby|rb|php|"
    r"kotlin|kt|swift|scala|sql|bash|shell|yaml|yml|json|toml|markdown|md)"
    r"(?=\b|[\s.,;:!?]|$)",
    re.IGNORECASE,
)
_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z_$][A-Za-z0-9_$]*\.)*" r"[A-Za-z_$][A-Za-z0-9_$]*(?:\([^()\n]*\))?"
)
_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:\.{0,2}/)?[A-Za-z0-9_.@+-]+"
    r"(?:/[A-Za-z0-9_.@+-]+)+(?:\.[A-Za-z0-9_.+-]+)?"
)
_LANGUAGE_ALIASES = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "c#": "csharp",
    "cs": "csharp",
    "rb": "ruby",
    "kt": "kotlin",
    "yml": "yaml",
    "md": "markdown",
    "shell": "bash",
}
_ALLOWED_LANGUAGES = frozenset(
    {
        "python",
        "javascript",
        "typescript",
        "tsx",
        "jsx",
        "go",
        "rust",
        "java",
        "cpp",
        "csharp",
        "ruby",
        "php",
        "kotlin",
        "swift",
        "scala",
        "sql",
        "bash",
        "yaml",
        "json",
        "toml",
        "markdown",
    }
)


@dataclass(frozen=True, slots=True)
class QueryAnalysis:
    """Safe, deterministic hints found in a user's repository question."""

    clean_query: str
    language: str | None
    symbols: tuple[str, ...]
    paths: tuple[str, ...]
    sparse_tokens: tuple[str, ...]


def analyze_query(query: str) -> QueryAnalysis:
    """Normalize control whitespace; extract only explicit and indexed languages."""
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    normalized = query.replace("\r\n", "\n").replace("\r", "\n")
    clean_query = " ".join(_CONTROL_RE.sub(" ", normalized).split())
    language_match = _LANGUAGE_RE.search(clean_query)
    language: str | None = None
    language_span: tuple[int, int] | None = None
    if language_match is not None:
        candidate = language_match.group("language").casefold()
        candidate = _LANGUAGE_ALIASES.get(candidate, candidate)
        if candidate in _ALLOWED_LANGUAGES:
            language = candidate
            language_span = language_match.span("language")

    path_matches = list(_PATH_RE.finditer(clean_query))
    paths = tuple(dict.fromkeys(match.group(0).rstrip(".,;:") for match in path_matches))
    symbols_list: list[str] = []
    for match in _SYMBOL_RE.finditer(clean_query):
        symbol = match.group(0).rstrip(".,;:")
        identifier = symbol.removesuffix("()")
        has_code_shape = (
            "." in symbol
            or "(" in symbol
            or "_" in symbol
            or "$" in symbol
            or (
                any(char.islower() for char in identifier[:-1])
                and any(char.isupper() for char in identifier[1:])
            )
            or (identifier.isupper() and len(identifier) > 1)
        )
        overlaps_path = any(
            match.start() < path_match.end() and match.end() > path_match.start()
            for path_match in path_matches
        )
        overlaps_language = (
            language_span is not None
            and match.start() < language_span[1]
            and match.end() > language_span[0]
        )
        if has_code_shape and not overlaps_path and not overlaps_language:
            symbols_list.append(symbol)
    symbols = tuple(dict.fromkeys(symbols_list))
    sparse_tokens = tuple(dict.fromkeys(tokenize_code(" ".join((clean_query, *symbols)))))
    return QueryAnalysis(
        clean_query=clean_query,
        language=language,
        symbols=symbols,
        paths=paths,
        sparse_tokens=sparse_tokens,
    )


def validate_history(history: Sequence[tuple[str, str]] | None) -> tuple[tuple[str, str], ...]:
    """Validate and normalize conversation turns before optional LLM condensation."""
    if history is None:
        return ()
    turns: list[tuple[str, str]] = []
    for index, turn in enumerate(history):
        if (
            not isinstance(turn, tuple | list)
            or len(turn) != 2
            or any(not isinstance(value, str) for value in turn)
        ):
            raise TypeError(f"history turn {index} must be a pair of strings")
        user, assistant = (value.strip() for value in turn)
        if not user or not assistant:
            raise ValueError(f"history turn {index} must contain non-empty messages")
        turns.append((user, assistant))
    return tuple(turns)


class HistoryCondensor(Protocol):
    """Optional LLM interface that condenses history for a retrieval query."""

    async def condense(self, query: str, history: Sequence[tuple[str, str]]) -> str:
        """Return a standalone query preserving the current question's intent."""


async def rewrite_query(
    query: str,
    history: Sequence[tuple[str, str]] | None,
    *,
    enabled: bool,
    condensor: HistoryCondensor | None = None,
) -> str:
    """Use an LLM only for multi-turn history; otherwise return deterministic cleanup."""
    analysis = analyze_query(query)
    turns = validate_history(history)
    if not enabled or not turns:
        return analysis.clean_query
    if condensor is None:
        raise ValueError("history condensation is enabled but no condensor was supplied")
    bounded_turns = tuple((user[-2000:], assistant[-2000:]) for user, assistant in turns[-6:])
    condensed = await condensor.condense(analysis.clean_query, bounded_turns)
    cleaned = analyze_query(condensed).clean_query
    if not cleaned:
        raise ValueError("history condensor returned an empty query")
    return cleaned
