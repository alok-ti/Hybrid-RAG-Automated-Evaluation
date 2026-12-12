"""Citation parser properties across token, code-span, and stream boundaries."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.generation.citations import StreamingCitationParser


def _parse(chunks: Sequence[str], source_count: int) -> tuple[str, tuple[int, ...], int]:
    parser = StreamingCitationParser(source_count)
    text = "".join(parser.feed(chunk) for chunk in chunks)
    return text + parser.finish(), parser.used_sources, parser.hallucinated_count


@pytest.mark.parametrize(
    ("source_text", "expected_text", "expected_sources", "hallucinated"),
    [
        (
            "A[1] B[2, 4] C[9] D`[8]` E\n```python\n[7]\n```\nF\n~~~js\n[6]\n~~~\nG[3]",
            "A[1] B[2, 4] C D`[8]` E\n```python\n[7]\n```\nF\n~~~js\n[6]\n~~~\nG[3]",
            (1, 2, 4, 3),
            1,
        ),
        (
            "Claim [ 1 ] and [3, 2, 1] with a repeated [2].",
            "Claim [ 1 ] and [3, 2, 1] with a repeated [2].",
            (1, 3, 2),
            0,
        ),
    ],
)
def test_parser_output_is_invariant_to_every_single_split_and_character_chunks(
    source_text: str,
    expected_text: str,
    expected_sources: tuple[int, ...],
    hallucinated: int,
) -> None:
    chunkings: list[list[str]] = [[source_text], list(source_text)]
    chunkings.extend(
        [source_text[:split], source_text[split:]] for split in range(len(source_text) + 1)
    )
    for width in range(2, 11):
        chunkings.append(
            [source_text[start : start + width] for start in range(0, len(source_text), width)]
        )

    expected = (expected_text, expected_sources, hallucinated)
    assert all(_parse(chunks, source_count=4) == expected for chunks in chunkings)


def test_parser_flushes_incomplete_bracket_and_ignores_bracket_like_code_text() -> None:
    parser = StreamingCitationParser(source_count=1)
    output = parser.feed("literal [1")
    output += parser.finish()

    assert output == "literal [1"
    assert parser.used_sources == ()
    assert parser.hallucinated_count == 0
    with pytest.raises(RuntimeError, match="finished"):
        parser.feed("]")


def test_parser_removes_only_out_of_range_numbers_from_a_group() -> None:
    parser = StreamingCitationParser(source_count=3)

    output = parser.feed("A[1, 9, 2, 0] B[99]") + parser.finish()

    assert output == "A[1, 2] B"
    assert parser.used_sources == (1, 2)
    assert parser.hallucinated_count == 3


def test_parser_bounds_an_unclosed_candidate_buffer() -> None:
    parser = StreamingCitationParser(source_count=10)

    output = parser.feed("[" + "1" * 100)

    assert len(parser._candidate) <= 12
    assert len(output) > 0
    assert output + parser.finish() == "[" + "1" * 100
