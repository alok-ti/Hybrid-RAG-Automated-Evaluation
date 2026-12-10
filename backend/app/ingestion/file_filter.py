"""Deterministic path/content filters for repository ingestion."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath


class SkipReason(StrEnum):
    """Reportable reasons why a tracked repository file was not indexed."""

    UNSAFE_PATH = "unsafe_path"
    EXCLUDED_DIRECTORY = "excluded_directory"
    LOCKFILE = "lockfile"
    ENVIRONMENT_FILE = "environment_file"
    PRIVATE_KEY_FILE = "private_key_file"
    GENERATED = "generated"
    BINARY = "binary"
    TOO_LARGE = "too_large"
    SECRET_DETECTED = "secret_detected"
    SYMLINK = "symlink"
    SUBMODULE = "submodule"
    CHUNK_TOO_LARGE = "chunk_too_large"


_EXCLUDED_DIRECTORIES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "vendor",
    "dist",
    "build",
    "target",
}
_LOCKFILE_NAMES = {
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "go.sum",
    "package-lock.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "uv.lock",
    "yarn.lock",
}
_GENERATED_NAME_PATTERNS = (
    re.compile(r".*\.min\.(?:js|mjs|cjs|css|html)$", re.IGNORECASE),
    re.compile(r".*\.bundle\.(?:js|css)$", re.IGNORECASE),
    re.compile(r".*\.map$", re.IGNORECASE),
    re.compile(r".*\.generated\.[^.]+$", re.IGNORECASE),
    re.compile(r".*\.g\.[^.]+$", re.IGNORECASE),
    re.compile(r".*_pb2\.py$", re.IGNORECASE),
    re.compile(r".*_pb2_grpc\.py$", re.IGNORECASE),
    re.compile(r"^generated_.*$", re.IGNORECASE),
)
_GENERATED_HEADER_RE = re.compile(
    r"\b(?:generated\s+by|generated\s+from|auto[- ]generated|code generated|do not edit)\b",
    re.IGNORECASE,
)
_SECRET_PATTERNS = (
    re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?(?:ENCRYPTED )?PRIVATE KEY-----",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b"),
    re.compile(r"(?i)aws_secret_access_key\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{32,}"),
    re.compile(r"(?i)AccountKey\s*=\s*['\"]?[A-Za-z0-9+/]{40,}={0,2}"),
)


def path_skip_reason(path: str) -> SkipReason | None:
    """Return a path-based exclusion reason, if any."""
    normalized = path.replace("\\", "/")
    pure_path = PurePosixPath(normalized)
    raw_parts = normalized.split("/")
    if (
        not normalized
        or pure_path.is_absolute()
        or any(part in {"", ".", ".."} for part in raw_parts)
    ):
        return SkipReason.UNSAFE_PATH

    parts = pure_path.parts
    directories = {part.casefold() for part in parts[:-1]}
    if directories & {"generated", "__generated__"}:
        return SkipReason.GENERATED
    if directories & _EXCLUDED_DIRECTORIES:
        return SkipReason.EXCLUDED_DIRECTORY

    filename = parts[-1]
    lowered = filename.casefold()
    if lowered.startswith(".env"):
        return SkipReason.ENVIRONMENT_FILE
    if lowered in _LOCKFILE_NAMES or lowered.endswith(".lock"):
        return SkipReason.LOCKFILE
    if lowered.endswith((".pem", ".key")) or lowered.startswith(
        ("id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")
    ):
        return SkipReason.PRIVATE_KEY_FILE
    if any(pattern.fullmatch(filename) for pattern in _GENERATED_NAME_PATTERNS):
        return SkipReason.GENERATED
    return None


def content_skip_reason(content: bytes) -> SkipReason | None:
    """Return a binary/generated/secret content reason, if any."""
    if b"\x00" in content:
        return SkipReason.BINARY
    try:
        decoded = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return SkipReason.BINARY
    if any(
        (ord(character) < 32 and character not in "\t\n\r\f") or 0x7F <= ord(character) <= 0x9F
        for character in decoded
    ):
        return SkipReason.BINARY

    first_lines = "\n".join(decoded[:8192].splitlines()[:12])
    if _GENERATED_HEADER_RE.search(first_lines):
        return SkipReason.GENERATED

    if any(pattern.search(decoded) for pattern in _SECRET_PATTERNS):
        return SkipReason.SECRET_DETECTED
    return None


def file_skip_reason(
    path: str,
    *,
    size_bytes: int,
    max_file_bytes: int,
    content: bytes | None = None,
) -> SkipReason | None:
    """Return the first applicable skip reason for a repository file."""
    path_reason = path_skip_reason(path)
    if path_reason is not None:
        return path_reason
    if size_bytes > max_file_bytes:
        return SkipReason.TOO_LARGE
    if content is None:
        return None
    return content_skip_reason(content)
