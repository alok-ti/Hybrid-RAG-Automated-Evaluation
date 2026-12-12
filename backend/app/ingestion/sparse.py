"""Deterministic code tokenization and Qdrant sparse-vector construction."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_]+")
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_K1 = 1.2
_UINT32_LIMIT = 1 << 32


def tokenize_code(text: str) -> list[str]:
    """Split code identifiers and also retain each identifier as one token.

    For example, ``getUserById`` yields ``get``, ``user``, ``by``, ``id``,
    and ``getuserbyid``. Tokens are lowercased and emitted in source order.
    """
    tokens: list[str] = []
    for identifier in _IDENTIFIER_RE.findall(text):
        pieces: list[str] = []
        for underscore_part in identifier.split("_"):
            if not underscore_part:
                continue
            spaced = _ACRONYM_BOUNDARY_RE.sub(r"\1 \2", underscore_part)
            spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", spaced)
            pieces.extend(piece.casefold() for piece in spaced.split() if piece)

        seen_for_identifier: set[str] = set()
        for piece in pieces:
            if piece not in seen_for_identifier:
                tokens.append(piece)
                seen_for_identifier.add(piece)

        combined = "".join(pieces)
        if combined and combined not in seen_for_identifier:
            tokens.append(combined)
    return tokens


def sparse_index(token: str) -> int:
    """Map a token to a stable unsigned 32-bit index using BLAKE2b."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    index = int.from_bytes(digest, byteorder="big", signed=False)
    if not 0 <= index < _UINT32_LIMIT:
        raise RuntimeError("BLAKE2b sparse index was outside the unsigned 32-bit range")
    return index


def to_sparse(
    tokens: list[str] | tuple[str, ...], *, query: bool = False
) -> tuple[list[int], list[float]]:
    """Return sorted sparse indices and BM25-TF values for document or query tokens.

    Indexing uses ``tf * (k1 + 1) / (tf + k1)`` with ``k1=1.2``. Query
    vectors use one unit per unique token. Index collisions are merged by
    summing values, and IDF remains Qdrant's responsibility.
    """
    frequencies = Counter(set(tokens) if query else tokens)
    values_by_index: dict[int, float] = {}
    for token, term_frequency in frequencies.items():
        index = sparse_index(token)
        value = 1.0 if query else term_frequency * (_K1 + 1.0) / (term_frequency + _K1)
        values_by_index[index] = values_by_index.get(index, 0.0) + value

    indices = sorted(values_by_index)
    return indices, [values_by_index[index] for index in indices]


def sparse_vector_for_text(
    text: str,
    *,
    query: bool = False,
    additional_tokens: list[str] | tuple[str, ...] = (),
) -> tuple[list[int], list[float]]:
    """Share one tokenizer/vector path between document indexing and queries."""
    tokens = tokenize_code(text)
    if additional_tokens:
        tokens.extend(tokenize_code(" ".join(additional_tokens)))
    return to_sparse(tokens, query=query)
