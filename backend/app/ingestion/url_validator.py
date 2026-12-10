"""Strict validation and canonical identity for public GitHub repository URLs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5

from app.core.errors import InvalidRepositoryUrlError

_COMPONENT_RE = re.compile(r"[A-Za-z0-9._-]{1,100}", re.ASCII)
_PATH_RE = re.compile(r"/([A-Za-z0-9._-]{1,100})/([A-Za-z0-9._-]{1,104})/?", re.ASCII)


@dataclass(frozen=True, slots=True)
class GitHubRepository:
    """Normalized identity parsed from an accepted GitHub URL."""

    owner: str
    name: str
    canonical_url: str
    repo_id: str


def parse_github_url(url: str) -> GitHubRepository:
    """Validate, normalize, and identify a GitHub repository URL.

    Only ``https://github.com/{owner}/{repo}[.git][/]`` is accepted. Host,
    scheme, port, userinfo, query, fragment, percent escapes, and whitespace
    are validated before a repository ID is generated.
    """
    if not url or url != url.strip() or any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise InvalidRepositoryUrlError("Expected a canonical GitHub HTTPS repository URL")

    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise InvalidRepositoryUrlError("Expected a canonical GitHub HTTPS repository URL") from exc

    if (
        parsed.scheme != "https"
        or parsed.netloc != "github.com"
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
    ):
        raise InvalidRepositoryUrlError(
            "Only https://github.com/{owner}/{repo}[.git][/] is accepted"
        )

    path_match = _PATH_RE.fullmatch(parsed.path)
    if path_match is None:
        raise InvalidRepositoryUrlError("Expected exactly one GitHub owner and repository path")

    owner, raw_name = path_match.groups()
    name = raw_name[:-4] if raw_name.endswith(".git") else raw_name
    if not _valid_component(owner) or not _valid_component(name):
        raise InvalidRepositoryUrlError(
            "GitHub owner and repository names must be valid ASCII components"
        )

    normalized_owner = owner.lower()
    normalized_name = name.lower()
    canonical_url = f"https://github.com/{normalized_owner}/{normalized_name}"
    return GitHubRepository(
        owner=normalized_owner,
        name=normalized_name,
        canonical_url=canonical_url,
        repo_id=str(uuid5(NAMESPACE_URL, canonical_url)),
    )


def normalize_github_url(url: str) -> str:
    """Return the canonical URL for a valid GitHub repository URL."""
    return parse_github_url(url).canonical_url


def _valid_component(value: str) -> bool:
    return (
        _COMPONENT_RE.fullmatch(value) is not None
        and not value.startswith("-")
        and value not in {".", ".."}
    )
