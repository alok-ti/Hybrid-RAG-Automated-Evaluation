"""Tree-sitter declaration-aware chunking with safe line fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.core.errors import ChunkingError
from app.core.logging import get_logger
from app.ingestion.chunker.fallback import chunk_lines
from app.ingestion.chunker.languages import LanguageSpec, parser_for_path
from app.ingestion.chunker.models import Chunk, TokenCounter, build_header, make_chunk

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)
_DECLARATION_WRAPPERS = {"decorated_definition", "export_statement", "export_declaration"}
_ARROW_DECLARATIONS = {"lexical_declaration", "variable_declaration"}
_BODY_NODE_TYPES = {
    "block",
    "statement_block",
    "declaration_list",
    "class_body",
    "field_declaration_list",
}


@dataclass(frozen=True, slots=True)
class _Declaration:
    outer: Any
    node: Any
    kind: str
    name: str
    class_name: str | None = None


class AstChunker:
    """Produce AST-aware chunks while preserving exact inclusive source ranges."""

    def __init__(
        self,
        token_counter: TokenCounter,
        *,
        fallback_overlap_lines: int = 2,
        tiny_sibling_tokens: int = 32,
    ) -> None:
        if tiny_sibling_tokens < 0:
            raise ValueError("tiny_sibling_tokens must not be negative")
        self.token_counter = token_counter
        self.fallback_overlap_lines = fallback_overlap_lines
        self.tiny_sibling_tokens = tiny_sibling_tokens

    def chunk(
        self,
        source: str,
        *,
        repo_id: str,
        path: str,
        commit_sha: str,
    ) -> list[Chunk]:
        """Chunk a supported source file, falling back on parse failure."""
        if not source:
            return []
        lines = source.splitlines()
        if not lines or not any(line.strip() for line in lines):
            return []
        parser_info = parser_for_path(path)
        if parser_info is None:
            return self._fallback(
                source, repo_id=repo_id, path=path, language="text", commit_sha=commit_sha
            )

        parser, spec = parser_info
        try:
            tree = parser.parse(source.encode("utf-8"))
        except Exception as exc:
            logger.warning(
                "tree_sitter_parse_failed",
                path=path,
                language=spec.name,
                stage="chunk_parse",
                error_type=type(exc).__name__,
            )
            return self._fallback(
                source, repo_id=repo_id, path=path, language=spec.name, commit_sha=commit_sha
            )

        if tree is None or tree.root_node.has_error or not tree.root_node.named_children:
            logger.warning(
                "tree_sitter_parse_fallback",
                path=path,
                language=spec.name,
                stage="chunk_parse",
                parse_error=tree is None or tree.root_node.has_error,
            )
            return self._fallback(
                source, repo_id=repo_id, path=path, language=spec.name, commit_sha=commit_sha
            )

        try:
            chunks = self._chunk_tree(
                source=source,
                repo_id=repo_id,
                path=path,
                commit_sha=commit_sha,
                spec=spec,
                root=tree.root_node,
            )
        except ChunkingError:
            raise
        except Exception as exc:
            logger.exception(
                "tree_sitter_chunking_failed",
                path=path,
                language=spec.name,
                stage="chunk_ast",
                error_type=type(exc).__name__,
            )
            return self._fallback(
                source, repo_id=repo_id, path=path, language=spec.name, commit_sha=commit_sha
            )
        if not chunks:
            return self._fallback(
                source, repo_id=repo_id, path=path, language=spec.name, commit_sha=commit_sha
            )
        return self._merge_tiny_siblings(chunks, lines, repo_id, path, spec.name, commit_sha)

    def _chunk_tree(
        self,
        *,
        source: str,
        repo_id: str,
        path: str,
        commit_sha: str,
        spec: LanguageSpec,
        root: Any,
    ) -> list[Chunk]:
        lines = source.splitlines()
        source_bytes = source.encode("utf-8")
        covered: set[int] = set()
        chunks: list[Chunk] = []

        for child in root.named_children:
            declarations = _top_level_declarations(child, spec, source_bytes)
            for declaration in declarations:
                start_line = _start_line(declaration.outer)
                end_line = _end_line(declaration.outer)
                if declaration.kind == "class":
                    class_chunks = self._chunk_class(
                        declaration=declaration,
                        lines=lines,
                        repo_id=repo_id,
                        path=path,
                        language=spec.name,
                        commit_sha=commit_sha,
                    )
                    chunks.extend(class_chunks)
                elif declaration.kind == "method":
                    chunks.extend(
                        self._chunk_range(
                            lines=lines,
                            repo_id=repo_id,
                            path=path,
                            language=spec.name,
                            commit_sha=commit_sha,
                            start_line=start_line,
                            end_line=end_line,
                            symbol_name=declaration.name,
                            symbol_kind="method",
                            class_name=declaration.class_name,
                            boundaries=_statement_boundaries(
                                declaration.node, start_line, end_line
                            ),
                        )
                    )
                else:
                    chunks.extend(
                        self._chunk_range(
                            lines=lines,
                            repo_id=repo_id,
                            path=path,
                            language=spec.name,
                            commit_sha=commit_sha,
                            start_line=start_line,
                            end_line=end_line,
                            symbol_name=declaration.name,
                            symbol_kind="function",
                            boundaries=_statement_boundaries(
                                declaration.node, start_line, end_line
                            ),
                        )
                    )
                covered.update(range(start_line, end_line + 1))

        for line_start, line_end in _uncovered_nonblank_runs(lines, covered):
            chunks.extend(
                self._chunk_range(
                    lines=lines,
                    repo_id=repo_id,
                    path=path,
                    language=spec.name,
                    commit_sha=commit_sha,
                    start_line=line_start,
                    end_line=line_end,
                    symbol_name="module",
                    symbol_kind="module",
                    boundaries=_blank_line_boundaries(lines, line_start, line_end),
                )
            )
        return sorted(chunks, key=lambda item: (item.start_line, item.end_line, item.symbol_kind))

    def _chunk_class(
        self,
        *,
        declaration: _Declaration,
        lines: list[str],
        repo_id: str,
        path: str,
        language: str,
        commit_sha: str,
    ) -> list[Chunk]:
        start_line = _start_line(declaration.outer)
        end_line = _end_line(declaration.outer)
        if _range_fits(
            lines=lines,
            start_line=start_line,
            end_line=end_line,
            path=path,
            symbol_name=declaration.name,
            symbol_kind="class",
            class_name=None,
            token_counter=self.token_counter,
        ):
            return [
                make_chunk(
                    repo_id=repo_id,
                    path=path,
                    language=language,
                    symbol_name=declaration.name,
                    symbol_kind="class",
                    start_line=start_line,
                    end_line=end_line,
                    source_lines=lines,
                    commit_sha=commit_sha,
                    token_counter=self.token_counter,
                )
            ]

        methods = _class_methods(declaration.node, declaration.name, language)
        covered: set[int] = set()
        chunks: list[Chunk] = []
        for method in methods:
            method_start = _start_line(method.outer)
            method_end = _end_line(method.outer)
            chunks.extend(
                self._chunk_range(
                    lines=lines,
                    repo_id=repo_id,
                    path=path,
                    language=language,
                    commit_sha=commit_sha,
                    start_line=method_start,
                    end_line=method_end,
                    symbol_name=method.name,
                    symbol_kind="method",
                    class_name=declaration.name,
                    boundaries=_statement_boundaries(method.node, method_start, method_end),
                )
            )
            covered.update(range(method_start, method_end + 1))

        class_lines = set(range(start_line, end_line + 1))
        for body_start, body_end in _uncovered_nonblank_runs(lines, covered, class_lines):
            chunks.extend(
                self._chunk_range(
                    lines=lines,
                    repo_id=repo_id,
                    path=path,
                    language=language,
                    commit_sha=commit_sha,
                    start_line=body_start,
                    end_line=body_end,
                    symbol_name=declaration.name,
                    symbol_kind="class_body",
                    class_name=declaration.name,
                    boundaries=_blank_line_boundaries(lines, body_start, body_end),
                )
            )
        if not chunks:
            chunks.extend(
                self._chunk_range(
                    lines=lines,
                    repo_id=repo_id,
                    path=path,
                    language=language,
                    commit_sha=commit_sha,
                    start_line=start_line,
                    end_line=end_line,
                    symbol_name=declaration.name,
                    symbol_kind="class",
                    boundaries=_statement_boundaries(declaration.node, start_line, end_line),
                )
            )
        return chunks

    def _chunk_range(
        self,
        *,
        lines: list[str],
        repo_id: str,
        path: str,
        language: str,
        commit_sha: str,
        start_line: int,
        end_line: int,
        symbol_name: str,
        symbol_kind: str,
        class_name: str | None = None,
        boundaries: set[int] | None = None,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_start = start_line
        safe_boundaries = boundaries or set()
        while current_start <= end_line:
            fitting_end = _largest_fitting_end(
                lines=lines,
                start_line=current_start,
                final_line=end_line,
                path=path,
                symbol_name=symbol_name,
                symbol_kind=symbol_kind,
                class_name=class_name,
                token_counter=self.token_counter,
                preferred_boundaries=safe_boundaries,
            )
            chunks.append(
                make_chunk(
                    repo_id=repo_id,
                    path=path,
                    language=language,
                    symbol_name=symbol_name,
                    symbol_kind=symbol_kind,
                    start_line=current_start,
                    end_line=fitting_end,
                    source_lines=lines,
                    commit_sha=commit_sha,
                    token_counter=self.token_counter,
                    class_name=class_name,
                )
            )
            current_start = fitting_end + 1
            while current_start <= end_line and not lines[current_start - 1].strip():
                current_start += 1
        return chunks

    def _merge_tiny_siblings(
        self,
        chunks: list[Chunk],
        lines: list[str],
        repo_id: str,
        path: str,
        language: str,
        commit_sha: str,
    ) -> list[Chunk]:
        merged: list[Chunk] = []
        for current in chunks:
            if not merged:
                merged.append(current)
                continue
            previous = merged[-1]
            siblings = previous.symbol_kind in {"function", "module"} and current.symbol_kind in {
                "function",
                "module",
            }
            close_in_source = previous.end_line < current.start_line
            tiny = (
                previous.token_count <= self.tiny_sibling_tokens
                or current.token_count <= self.tiny_sibling_tokens
            )
            if not siblings or not close_in_source or not tiny:
                merged.append(current)
                continue
            combined_name = f"{previous.symbol_name} + {current.symbol_name}"
            combined_kind = (
                "module" if "module" in {previous.symbol_kind, current.symbol_kind} else "function"
            )
            if not _range_fits(
                lines=lines,
                start_line=previous.start_line,
                end_line=current.end_line,
                path=path,
                symbol_name=combined_name,
                symbol_kind=combined_kind,
                class_name=None,
                token_counter=self.token_counter,
            ):
                merged.append(current)
                continue
            merged[-1] = make_chunk(
                repo_id=repo_id,
                path=path,
                language=language,
                symbol_name=combined_name,
                symbol_kind=combined_kind,
                start_line=previous.start_line,
                end_line=current.end_line,
                source_lines=lines,
                commit_sha=commit_sha,
                token_counter=self.token_counter,
            )
        return merged

    def _fallback(
        self,
        source: str,
        *,
        repo_id: str,
        path: str,
        language: str,
        commit_sha: str,
    ) -> list[Chunk]:
        return chunk_lines(
            source,
            repo_id=repo_id,
            path=path,
            language=language,
            commit_sha=commit_sha,
            token_counter=self.token_counter,
            overlap_lines=self.fallback_overlap_lines,
        )


def _top_level_declarations(node: Any, spec: LanguageSpec, source: bytes) -> list[_Declaration]:
    if node.type in _DECLARATION_WRAPPERS:
        inner = _first_declaration(node, spec)
        if inner is not None:
            return [_declaration(node, inner, spec, source)]
        wrapped: list[_Declaration] = []
        for child in node.named_children:
            for declaration in _top_level_declarations(child, spec, source):
                wrapped.append(
                    _Declaration(
                        outer=node,
                        node=declaration.node,
                        kind=declaration.kind,
                        name=declaration.name,
                        class_name=declaration.class_name,
                    )
                )
        return wrapped
    if node.type in spec.class_types:
        if node.type == "type_declaration" and spec.name == "go":
            type_specs = [child for child in node.named_children if child.type == "type_spec"]
            return [_declaration(child, child, spec, source) for child in type_specs]
        return [_declaration(node, node, spec, source)]
    if node.type in spec.function_types:
        return [_declaration(node, node, spec, source)]
    if spec.name == "go" and node.type in spec.method_types:
        return [_declaration(node, node, spec, source)]
    if spec.name == "rust" and node.type == "impl_item":
        return [_declaration(node, node, spec, source)]
    if node.type in _ARROW_DECLARATIONS:
        declarator = _find_descendant(node, {"variable_declarator"})
        arrow = _find_descendant(node, {"arrow_function", "function_expression"})
        if declarator is not None and arrow is not None:
            return [_declaration(node, declarator, spec, source, fallback_name="function")]
    return []


def _declaration(
    outer: Any,
    node: Any,
    spec: LanguageSpec,
    source: bytes,
    *,
    fallback_name: str = "anonymous",
) -> _Declaration:
    if spec.name == "go" and node.type == "method_declaration":
        name = _node_name(node, source, fallback_name)
        receiver = node.child_by_field_name("receiver")
        receiver_types = _descendants_by_type(receiver, {"type_identifier"})
        class_name = _node_text(receiver_types[-1], source) if receiver_types else "receiver"
        return _Declaration(outer=outer, node=node, kind="method", name=name, class_name=class_name)

    if node.type in spec.class_types:
        name_node = node.child_by_field_name("name")
        if name_node is None and node.type == "impl_item":
            type_node = node.child_by_field_name("type")
            name = _last_type_name(type_node, source) or "impl"
        else:
            name = _node_text(name_node, source) if name_node is not None else fallback_name
        return _Declaration(outer=outer, node=node, kind="class", name=name)

    if node.type == "variable_declarator":
        name_node = node.child_by_field_name("name")
        name = _node_text(name_node, source) if name_node is not None else fallback_name
        return _Declaration(outer=outer, node=node, kind="function", name=name)

    name = _node_name(node, source, fallback_name)
    return _Declaration(outer=outer, node=node, kind="function", name=name)


def _first_declaration(node: Any, spec: LanguageSpec) -> Any | None:
    pending = list(reversed(node.named_children))
    while pending:
        candidate = pending.pop()
        if candidate.type in spec.class_types or candidate.type in spec.function_types:
            return candidate
        if candidate.type in _DECLARATION_WRAPPERS:
            pending.extend(reversed(candidate.named_children))
    return None


def _class_methods(class_node: Any, class_name: str, language: str) -> list[_Declaration]:
    body = class_node.child_by_field_name("body")
    if body is None:
        body = _find_descendant(class_node, {"block", "class_body", "declaration_list"})
    if body is None:
        return []
    if language == "python":
        method_types = {"function_definition"}
    elif language in {"javascript", "typescript", "tsx"}:
        method_types = {"method_definition", "method_signature", "abstract_method_signature"}
    elif language == "java":
        method_types = {"method_declaration", "constructor_declaration"}
    elif language == "rust":
        method_types = {"function_item"}
    else:
        method_types = set()

    methods: list[_Declaration] = []
    for child in body.named_children:
        method_node = child
        if child.type in _DECLARATION_WRAPPERS:
            inner = _find_descendant(child, method_types)
            if inner is not None:
                method_node = inner
        if method_node.type not in method_types:
            continue
        name = _node_name(method_node, b"", "method")
        if language == "python" and method_node.child_by_field_name("name") is not None:
            name = _node_text(method_node.child_by_field_name("name"), b"")
        if language == "java" and method_node.child_by_field_name("name") is not None:
            name = _node_text(method_node.child_by_field_name("name"), b"")
        methods.append(
            _Declaration(
                outer=child,
                node=method_node,
                kind="method",
                name=name,
                class_name=class_name,
            )
        )
    return methods


def _chunk_header(
    path: str,
    start_line: int,
    end_line: int,
    symbol_name: str,
    symbol_kind: str,
    class_name: str | None,
) -> str:
    return build_header(
        path=path,
        symbol_name=symbol_name,
        symbol_kind=symbol_kind,
        start_line=start_line,
        end_line=end_line,
        class_name=class_name,
    )


def _range_fits(
    *,
    lines: list[str],
    start_line: int,
    end_line: int,
    path: str,
    symbol_name: str,
    symbol_kind: str,
    class_name: str | None,
    token_counter: TokenCounter,
) -> bool:
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        return False
    header = _chunk_header(path, start_line, end_line, symbol_name, symbol_kind, class_name)
    text = "\n".join(lines[start_line - 1 : end_line])
    return token_counter.fits(header, text)


def _largest_fitting_end(
    *,
    lines: list[str],
    start_line: int,
    final_line: int,
    path: str,
    symbol_name: str,
    symbol_kind: str,
    class_name: str | None,
    token_counter: TokenCounter,
    preferred_boundaries: set[int],
) -> int:
    low = start_line
    high = final_line
    fitting_end = start_line - 1
    while low <= high:
        candidate = (low + high) // 2
        if _range_fits(
            lines=lines,
            start_line=start_line,
            end_line=candidate,
            path=path,
            symbol_name=symbol_name,
            symbol_kind=symbol_kind,
            class_name=class_name,
            token_counter=token_counter,
        ):
            fitting_end = candidate
            low = candidate + 1
        else:
            high = candidate - 1

    if fitting_end < start_line:
        raise ChunkingError(f"Source line {start_line} cannot fit the embedding model token limit")

    for candidate in range(fitting_end + 1, min(final_line, fitting_end + 3) + 1):
        if _range_fits(
            lines=lines,
            start_line=start_line,
            end_line=candidate,
            path=path,
            symbol_name=symbol_name,
            symbol_kind=symbol_kind,
            class_name=class_name,
            token_counter=token_counter,
        ):
            fitting_end = candidate
        else:
            break
    preferred = [
        boundary for boundary in preferred_boundaries if start_line <= boundary <= fitting_end
    ]
    return max(preferred) if preferred else fitting_end


def _statement_boundaries(node: Any, start_line: int, end_line: int) -> set[int]:
    boundaries: set[int] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in _BODY_NODE_TYPES:
            for child in current.named_children:
                boundary = _end_line(child)
                if start_line <= boundary < end_line:
                    boundaries.add(boundary)
                stack.append(child)
        else:
            stack.extend(current.named_children)
    return boundaries


def _blank_line_boundaries(lines: list[str], start_line: int, end_line: int) -> set[int]:
    return {
        line_number
        for line_number in range(start_line, end_line + 1)
        if not lines[line_number - 1].strip()
    }


def _uncovered_nonblank_runs(
    lines: list[str], covered: set[int], allowed: set[int] | None = None
) -> list[tuple[int, int]]:
    permitted = allowed if allowed is not None else set(range(1, len(lines) + 1))
    runs: list[tuple[int, int]] = []
    run_start: int | None = None
    run_end = 0
    has_nonblank = False
    for line_number, line in enumerate(lines, start=1):
        is_uncovered = line_number in permitted and line_number not in covered
        if is_uncovered:
            if run_start is None:
                run_start = line_number
            run_end = line_number
            has_nonblank = has_nonblank or bool(line.strip())
            continue
        if run_start is not None and has_nonblank:
            runs.append((run_start, run_end))
        run_start = None
        has_nonblank = False
    if run_start is not None and has_nonblank:
        runs.append((run_start, run_end))
    return runs


def _start_line(node: Any) -> int:
    return int(node.start_point.row) + 1


def _end_line(node: Any) -> int:
    row = int(node.end_point.row)
    column = int(node.end_point.column)
    return max(_start_line(node), row + (1 if column > 0 else 0))


def _node_name(node: Any, source: bytes, fallback: str) -> str:
    name_node = node.child_by_field_name("name")
    return _node_text(name_node, source) if name_node is not None else fallback


def _node_text(node: Any, source: bytes) -> str:
    if node is None:
        return ""
    raw = source[node.start_byte : node.end_byte] if source else node.text or b""
    return raw.decode("utf-8", errors="replace").strip()


def _find_descendant(node: Any, node_types: set[str]) -> Any | None:
    stack = list(reversed(node.named_children))
    while stack:
        current = stack.pop()
        if current.type in node_types:
            return current
        stack.extend(reversed(current.named_children))
    return None


def _descendants_by_type(node: Any, node_types: set[str]) -> list[Any]:
    if node is None:
        return []
    matches: list[Any] = []
    stack = [node]
    while stack:
        current = stack.pop()
        if current.type in node_types:
            matches.append(current)
        stack.extend(current.named_children)
    return matches


def _last_type_name(node: Any, source: bytes) -> str | None:
    type_nodes = _descendants_by_type(node, {"type_identifier", "identifier"})
    return _node_text(type_nodes[-1], source) if type_nodes else None
