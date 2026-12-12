"""Tests for identifier tokenization and deterministic sparse hashing."""

import json
import subprocess
import sys

import pytest

from app.ingestion.sparse import (
    sparse_index,
    sparse_vector_for_text,
    to_sparse,
    tokenize_code,
)


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("getUserById", ["get", "user", "by", "id", "getuserbyid"]),
        ("HTTPServer", ["http", "server", "httpserver"]),
        ("snake_case", ["snake", "case", "snakecase"]),
        ("PascalCaseName", ["pascal", "case", "name", "pascalcasename"]),
        ("one-word", ["one", "word"]),
    ],
)
def test_identifiers_split_on_case_and_separators(identifier: str, expected: list[str]) -> None:
    assert tokenize_code(identifier) == expected


def test_document_term_frequency_uses_bm25_tf_formula() -> None:
    indices, values = to_sparse(["repeat", "repeat", "single"])

    assert indices == sorted(indices)
    assert len(indices) == 2
    assert values == pytest.approx([1.375, 1.0]) or values == pytest.approx([1.0, 1.375])


def test_query_uses_unique_tokens_with_unit_values_and_shared_path() -> None:
    query_text = "getUserById getUserById"
    expected = to_sparse(tokenize_code(query_text), query=True)

    assert sparse_vector_for_text(query_text, query=True) == expected
    assert set(expected[1]) == {1.0}
    assert len(expected[0]) == 5


def test_sparse_query_additional_symbols_use_the_same_identifier_tokenizer() -> None:
    indices, values = sparse_vector_for_text(
        "find user",
        query=True,
        additional_tokens=("getUserById",),
    )
    expected = to_sparse(tokenize_code("find user getUserById"), query=True)

    assert indices == expected[0]
    assert values == expected[1]
    assert len(indices) == len(set(indices))
    assert set(values) == {1.0}


def test_sparse_index_is_unsigned_32_bit() -> None:
    assert 0 <= sparse_index("getuserbyid") < 2**32


def test_hashes_are_stable_in_separate_python_processes() -> None:
    script = (
        "import json; from app.ingestion.sparse import sparse_vector_for_text; "
        "print(json.dumps(sparse_vector_for_text('getUserById getUserById')))"
    )
    first = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    ).stdout
    second = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    ).stdout

    assert json.loads(first) == json.loads(second)
