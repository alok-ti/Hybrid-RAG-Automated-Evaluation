"""Security tests for GitHub repository URL validation."""

from uuid import NAMESPACE_URL, uuid5

import pytest

from app.core.errors import InvalidRepositoryUrlError
from app.ingestion.url_validator import normalize_github_url, parse_github_url


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ssh://git@github.com/owner/repo.git",
        "git@github.com:owner/repo.git",
        "http://github.com/owner/repo",
        "https://127.0.0.1/owner/repo",
        "https://localhost/owner/repo",
        "https://github.com.evil.com/owner/repo",
        "https://user@github.com/owner/repo",
        "https://github.com@evil.com/owner/repo",
        "https://github.com:443/owner/repo",
        "https://github.com/--upload-pack/repo",
        "https://github.com/owner/--upload-pack",
        "https://g\u0456thub.com/owner/repo",
        "https://github.com/own\u0435r/repo",
        "https://github.com/owner/r\u0435po",
        "https://github.com/owner/repo?redirect=example.com",
        "https://github.com/owner/repo#fragment",
        "https://github.com/owner/repo/extra",
        "https://github.com/owner//repo",
        "https://github.com/./repo",
        "https://github.com/../repo",
        "https://github.com/owner/.",
        "https://github.com/owner/..",
        "https://github.com/" + "a" * 101 + "/repo",
        "https://github.com/owner/" + "a" * 101,
        "https://github.com/owner/repo\n",
        " https://github.com/owner/repo",
        "https://github.com/owner/re%2Fpo",
    ],
)
def test_rejects_unsafe_or_malformed_urls(url: str) -> None:
    with pytest.raises(InvalidRepositoryUrlError):
        parse_github_url(url)


def test_accepts_git_suffix_and_trailing_slash_and_uses_contract_uuid() -> None:
    parsed = parse_github_url("https://github.com/Example.Owner/Code-Repo.git/")

    expected_url = "https://github.com/example.owner/code-repo"
    assert parsed.owner == "example.owner"
    assert parsed.name == "code-repo"
    assert parsed.canonical_url == expected_url
    assert parsed.repo_id == str(uuid5(NAMESPACE_URL, expected_url))
    assert normalize_github_url("https://github.com/EXAMPLE.OWNER/CODE-REPO/") == expected_url


def test_accepts_exactly_one_hundred_character_components() -> None:
    owner = "a" * 100
    name = "b" * 100
    parsed = parse_github_url(f"https://github.com/{owner}/{name}")

    assert parsed.owner == owner
    assert parsed.name == name
