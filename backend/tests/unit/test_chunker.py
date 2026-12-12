"""Line-accuracy, token-limit, grammar, and determinism tests for chunkers."""

from collections.abc import Iterable
from itertools import pairwise
from uuid import NAMESPACE_URL, uuid5

import pytest

from app.core.errors import ChunkingError
from app.ingestion.chunker.ast_chunker import AstChunker
from app.ingestion.chunker.fallback import chunk_lines
from app.ingestion.chunker.languages import GRAMMAR_BY_EXTENSION, language_for_path, parser_for_path
from app.ingestion.chunker.markdown_chunker import MarkdownChunker
from app.ingestion.chunker.models import Chunk, TokenCounter

REPO_ID = str(uuid5(NAMESPACE_URL, "https://github.com/example/mini"))
COMMIT_SHA = "a" * 40


def char_counter(maximum: int = 512) -> TokenCounter:
    return TokenCounter(encode=lambda value: list(value), max_sequence_length=maximum)


def assert_exact_line_ranges(source: str, chunks: Iterable[Chunk]) -> None:
    lines = source.splitlines()
    covered: set[int] = set()
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        covered.update(range(chunk.start_line, chunk.end_line + 1))
    for line_number, line in enumerate(lines, start=1):
        if line.strip():
            assert line_number in covered


# The tests below exercise each supported Tree-sitter language through the pinned grammar packages.
def test_language_map_loads_each_pinned_grammar() -> None:
    expected = {".py", ".js", ".ts", ".tsx", ".go", ".java", ".rs"}

    assert expected <= set(GRAMMAR_BY_EXTENSION)
    for extension in expected:
        parser_and_spec = parser_for_path(f"src/file{extension}")
        assert parser_and_spec is not None
        parser, spec = parser_and_spec
        assert parser is not None
        assert spec.name
    assert language_for_path("README.md") is None


@pytest.mark.parametrize(
    ("path", "source"),
    [
        (
            "src/auth.py",
            "from dataclasses import dataclass\n\n"
            "def verify_user(name):\n    return name == 'admin'\n\n"
            "class UserService:\n    def get_user(self, user_id):\n        return user_id\n",
        ),
        (
            "src/auth.ts",
            "export function verifyUser(name: string): boolean {\n"
            "  return name === 'admin';\n}\n\n"
            "export class UserService {\n  getUser(userId: string) {\n    return userId;\n  }\n}\n",
        ),
    ],
)
def test_code_chunks_cover_every_nonblank_line_and_match_source(path: str, source: str) -> None:
    chunks = AstChunker(char_counter()).chunk(
        source, repo_id=REPO_ID, path=path, commit_sha=COMMIT_SHA
    )

    assert chunks
    assert_exact_line_ranges(source, chunks)
    assert all(chunk.token_count <= 512 for chunk in chunks)


def test_long_function_is_split_at_statement_boundaries_under_model_limit() -> None:
    body = "\n".join(f"    value_{index} = input_value + {index}" for index in range(24))
    source = f"def calculate(input_value):\n{body}\n    return value_23\n"
    token_counter = char_counter(190)

    chunks = AstChunker(token_counter, tiny_sibling_tokens=0).chunk(
        source, repo_id=REPO_ID, path="src/long_function.py", commit_sha=COMMIT_SHA
    )

    assert len(chunks) > 1
    assert all(chunk.token_count <= token_counter.max_sequence_length for chunk in chunks)
    assert all(chunk.symbol_kind == "function" for chunk in chunks)
    assert_exact_line_ranges(source, chunks)


def test_large_class_becomes_method_chunks_with_class_context() -> None:
    methods = "\n".join(
        f"    def method_{index}(self, value):\n        return value + {index}\n"
        for index in range(9)
    )
    source = f"class UserService:\n{methods}"
    token_counter = char_counter(210)

    chunks = AstChunker(token_counter, tiny_sibling_tokens=0).chunk(
        source, repo_id=REPO_ID, path="src/user_service.py", commit_sha=COMMIT_SHA
    )

    method_chunks = [chunk for chunk in chunks if chunk.symbol_kind == "method"]
    assert len(method_chunks) == 9
    assert all("class UserService | def method_" in chunk.header for chunk in method_chunks)
    assert all(chunk.token_count <= token_counter.max_sequence_length for chunk in chunks)
    assert_exact_line_ranges(source, chunks)


def test_class_that_fits_stays_a_single_class_chunk() -> None:
    source = "class Tiny:\n    def value(self):\n        return 1\n"

    chunks = AstChunker(char_counter()).chunk(
        source, repo_id=REPO_ID, path="src/tiny.py", commit_sha=COMMIT_SHA
    )

    assert len(chunks) == 1
    assert chunks[0].symbol_kind == "class"
    assert chunks[0].symbol_name == "Tiny"


def test_tiny_adjacent_functions_merge_when_the_contextual_input_fits() -> None:
    source = "def first():\n    return 1\n\ndef second():\n    return 2\n"

    chunks = AstChunker(char_counter(), tiny_sibling_tokens=512).chunk(
        source, repo_id=REPO_ID, path="src/tiny_functions.py", commit_sha=COMMIT_SHA
    )

    assert len(chunks) == 1
    assert chunks[0].symbol_kind == "function"
    assert "first + second" in chunks[0].symbol_name
    assert_exact_line_ranges(source, chunks)


def test_markdown_keeps_heading_path_and_never_splits_fenced_code() -> None:
    source = (
        "# Guide\n\n"
        "Intro text.\n\n"
        "## Example\n\n"
        "```python\n"
        "def login(user):\n"
        "    return user.is_active\n"
        "```\n\n"
        "End of example.\n"
    )
    chunks = MarkdownChunker(char_counter(1024)).chunk(
        source, repo_id=REPO_ID, path="README.md", commit_sha=COMMIT_SHA
    )

    assert_exact_line_ranges(source, chunks)
    assert any("Guide > Example" in chunk.header for chunk in chunks)
    fence_start = source.splitlines().index("```python") + 1
    fence_end = source.splitlines().index("```") + 1
    assert any(chunk.start_line <= fence_start and chunk.end_line >= fence_end for chunk in chunks)


def test_markdown_refuses_to_split_an_oversized_fenced_block() -> None:
    code_lines = "".join(f"line_{index:03d}_with_content\n" for index in range(20))
    source = f"# Example\n\n```text\n{code_lines}```\n"

    with pytest.raises(ChunkingError, match="without splitting a fenced block"):
        MarkdownChunker(char_counter(140)).chunk(
            source, repo_id=REPO_ID, path="README.md", commit_sha=COMMIT_SHA
        )


def test_parse_failure_uses_overlapping_line_fallback() -> None:
    source = "if ( this is not valid Python\n  ???\nplain text\n"
    token_counter = char_counter(150)

    chunks = AstChunker(token_counter).chunk(
        source, repo_id=REPO_ID, path="src/broken.py", commit_sha=COMMIT_SHA
    )

    assert chunks
    assert_exact_line_ranges(source, chunks)
    assert all(chunk.token_count <= token_counter.max_sequence_length for chunk in chunks)


def test_unknown_extension_uses_line_fallback_and_overlap() -> None:
    source = "first line\nsecond line\nthird line\nfourth line\n"
    chunks = chunk_lines(
        source,
        repo_id=REPO_ID,
        path="notes.unknown",
        language="text",
        commit_sha=COMMIT_SHA,
        token_counter=char_counter(80),
        overlap_lines=1,
    )

    assert len(chunks) > 1
    assert any(first.end_line >= second.start_line for first, second in pairwise(chunks))
    assert_exact_line_ranges(source, chunks)


def test_chunk_identity_and_content_are_deterministic() -> None:
    source = "def greet(name):\n    return f'Hello {name}'\n"
    chunker = AstChunker(char_counter())

    first = chunker.chunk(source, repo_id=REPO_ID, path="src/greeting.py", commit_sha=COMMIT_SHA)
    second = chunker.chunk(source, repo_id=REPO_ID, path="src/greeting.py", commit_sha=COMMIT_SHA)

    assert first == second
    assert first[0].point_id == second[0].point_id
    assert len(first[0].content_hash) == 64


def test_chunk_payload_contains_shared_contract_fields() -> None:
    source = "def verify():\n    return True\n"
    chunk = AstChunker(char_counter()).chunk(
        source, repo_id=REPO_ID, path="tests/test_auth.py", commit_sha=COMMIT_SHA
    )[0]

    payload = chunk.to_payload()
    assert set(payload) == {
        "repo_id",
        "path",
        "language",
        "symbol_name",
        "symbol_kind",
        "start_line",
        "end_line",
        "content_hash",
        "commit_sha",
        "is_test",
        "token_count",
        "text",
        "header",
    }
    assert payload["is_test"] is True
    assert chunk.header.startswith("# tests/test_auth.py | def verify")
