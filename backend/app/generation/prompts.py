"""Load versioned answer prompts from Markdown files."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from app.clients.llm import ChatMessage
from app.core.errors import PromptError

_PROMPT_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_USER_SECTION_SEPARATOR = "\n--- USER ---\n"
_SYSTEM_PLACEHOLDER = "{{INSUFFICIENT_SOURCES_MESSAGE}}"
_QUESTION_PLACEHOLDER = "{{QUESTION}}"
_SOURCES_PLACEHOLDER = "{{SOURCES}}"
_USER_PLACEHOLDER_RE = re.compile(r"{{(?:QUESTION|SOURCES)}}")
_DEFAULT_PROMPT_DIRECTORY = Path(__file__).resolve().parents[2] / "prompts"


@dataclass(frozen=True, slots=True)
class AnswerPrompt:
    """Validated system and user templates plus content-derived cache version."""

    name: str
    format_version: int
    prompt_version: str
    system_template: str
    user_template: str

    def messages(
        self,
        *,
        question: str,
        sources: str,
        insufficient_sources_message: str,
        strict_grounding: bool = False,
    ) -> list[ChatMessage]:
        """Render a system/user pair without placing prompt text in Python code."""
        if not question.strip():
            raise ValueError("question must not be empty")
        if not insufficient_sources_message.strip():
            raise ValueError("insufficient_sources_message must not be empty")
        system = self.system_template.replace(
            _SYSTEM_PLACEHOLDER,
            insufficient_sources_message,
        )
        if strict_grounding:
            system += (
                "\n\nStrict citation retry: provide an answer only when each factual claim "
                "is directly supported by the numbered sources and at least one valid "
                "[n] citation is included. If the sources are insufficient, return only "
                "the exact insufficient-sources sentence; do not guess or add uncited claims."
            )
        replacements = {
            _QUESTION_PLACEHOLDER: question,
            _SOURCES_PLACEHOLDER: sources,
        }
        user = _USER_PLACEHOLDER_RE.sub(
            lambda match: replacements[match.group(0)],
            self.user_template,
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]


def load_answer_prompt(
    name: str = "answer_v1",
    *,
    prompt_directory: Path | None = None,
) -> AnswerPrompt:
    """Read front matter and derive the prompt version from the complete file bytes."""
    if not isinstance(name, str) or _PROMPT_NAME_RE.fullmatch(name) is None:
        raise PromptError("Answer prompt name is invalid")
    directory = _DEFAULT_PROMPT_DIRECTORY if prompt_directory is None else prompt_directory
    prompt_path = (directory / f"{name}.md").resolve()
    try:
        prompt_path.relative_to(directory.resolve())
        raw = prompt_path.read_bytes()
    except (OSError, ValueError) as exc:
        raise PromptError(f"Answer prompt {name!r} could not be loaded") from exc
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise PromptError(f"Answer prompt {name!r} is not valid UTF-8") from exc
    if not text.startswith("---\n"):
        raise PromptError("Answer prompt must begin with YAML-style front matter")
    front_matter, separator, body = text[4:].partition("\n---\n")
    if not separator:
        raise PromptError("Answer prompt front matter is not closed")
    metadata = _parse_front_matter(front_matter)
    if metadata.get("name") != name:
        raise PromptError("Answer prompt front-matter name does not match its filename")
    version_text = metadata.get("version")
    if version_text is None or not version_text.isdecimal() or int(version_text) < 1:
        raise PromptError("Answer prompt front matter requires a positive integer version")
    system_template, user_separator, user_template = body.partition(_USER_SECTION_SEPARATOR)
    if not user_separator:
        raise PromptError("Answer prompt is missing its USER section")
    system_template = system_template.strip()
    user_template = user_template.strip()
    if system_template.count(_SYSTEM_PLACEHOLDER) != 1:
        raise PromptError("Answer prompt must include the insufficient-sources sentence once")
    if (
        user_template.count(_QUESTION_PLACEHOLDER) != 1
        or user_template.count(_SOURCES_PLACEHOLDER) != 1
    ):
        raise PromptError("Answer prompt USER section must include question and source variables")
    digest = hashlib.sha256(raw).hexdigest()
    return AnswerPrompt(
        name=name,
        format_version=int(version_text),
        prompt_version=f"{name}:{digest[:8]}",
        system_template=system_template,
        user_template=user_template,
    )


def _parse_front_matter(front_matter: str) -> dict[str, str]:
    """Parse the deliberately small key/value front-matter subset used here."""
    metadata: dict[str, str] = {}
    for line in front_matter.splitlines():
        key, separator, value = line.partition(":")
        if not separator or not key.strip() or not value.strip():
            raise PromptError("Answer prompt front matter contains a malformed field")
        normalized_key = key.strip()
        if normalized_key in metadata:
            raise PromptError("Answer prompt front matter contains a duplicate field")
        metadata[normalized_key] = value.strip()
    if set(metadata) != {"name", "version"}:
        raise PromptError("Answer prompt front matter may contain only name and version")
    return metadata
