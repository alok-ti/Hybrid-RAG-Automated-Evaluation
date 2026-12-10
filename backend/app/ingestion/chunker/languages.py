"""Pinned Tree-sitter grammar mappings for supported source extensions."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tree_sitter import Parser


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    """Installed grammar module and declaration node families."""

    name: str
    module: str
    language_function: str
    function_types: frozenset[str]
    class_types: frozenset[str]
    method_types: frozenset[str]


PYTHON = LanguageSpec(
    name="python",
    module="tree_sitter_python",
    language_function="language",
    function_types=frozenset({"function_definition"}),
    class_types=frozenset({"class_definition"}),
    method_types=frozenset({"function_definition"}),
)
JAVASCRIPT = LanguageSpec(
    name="javascript",
    module="tree_sitter_javascript",
    language_function="language",
    function_types=frozenset({"function_declaration", "generator_function_declaration"}),
    class_types=frozenset({"class_declaration", "class"}),
    method_types=frozenset({"method_definition"}),
)
TYPESCRIPT = LanguageSpec(
    name="typescript",
    module="tree_sitter_typescript",
    language_function="language_typescript",
    function_types=frozenset({"function_declaration", "generator_function_declaration"}),
    class_types=frozenset(
        {"class_declaration", "abstract_class_declaration", "interface_declaration"}
    ),
    method_types=frozenset({"method_definition", "abstract_method_signature"}),
)
TSX = LanguageSpec(
    name="tsx",
    module="tree_sitter_typescript",
    language_function="language_tsx",
    function_types=frozenset({"function_declaration", "generator_function_declaration"}),
    class_types=frozenset(
        {"class_declaration", "abstract_class_declaration", "interface_declaration"}
    ),
    method_types=frozenset({"method_definition", "abstract_method_signature"}),
)
GO = LanguageSpec(
    name="go",
    module="tree_sitter_go",
    language_function="language",
    function_types=frozenset({"function_declaration"}),
    class_types=frozenset({"type_declaration", "type_spec"}),
    method_types=frozenset({"method_declaration"}),
)
JAVA = LanguageSpec(
    name="java",
    module="tree_sitter_java",
    language_function="language",
    function_types=frozenset(),
    class_types=frozenset(
        {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}
    ),
    method_types=frozenset({"method_declaration", "constructor_declaration"}),
)
RUST = LanguageSpec(
    name="rust",
    module="tree_sitter_rust",
    language_function="language",
    function_types=frozenset({"function_item"}),
    class_types=frozenset({"struct_item", "enum_item", "trait_item", "impl_item"}),
    method_types=frozenset({"function_item"}),
)

GRAMMAR_BY_EXTENSION: dict[str, LanguageSpec] = {
    ".py": PYTHON,
    ".pyi": PYTHON,
    ".js": JAVASCRIPT,
    ".jsx": JAVASCRIPT,
    ".mjs": JAVASCRIPT,
    ".cjs": JAVASCRIPT,
    ".ts": TYPESCRIPT,
    ".mts": TYPESCRIPT,
    ".cts": TYPESCRIPT,
    ".tsx": TSX,
    ".go": GO,
    ".java": JAVA,
    ".rs": RUST,
}


def language_for_path(path: str) -> LanguageSpec | None:
    """Return the pinned grammar specification for a path extension."""
    return GRAMMAR_BY_EXTENSION.get(PurePosixPath(path).suffix.casefold())


def parser_for_path(path: str) -> tuple[Parser, LanguageSpec] | None:
    """Construct a fresh Tree-sitter parser for a supported file extension."""
    spec = language_for_path(path)
    if spec is None:
        return None
    tree_sitter = import_module("tree_sitter")
    grammar_module = import_module(spec.module)
    language_capsule: Any = getattr(grammar_module, spec.language_function)()
    language: Any = tree_sitter.Language(language_capsule)
    parser: Any = tree_sitter.Parser(language)
    return parser, spec
