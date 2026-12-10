"""Minimal authentication helpers for ingestion acceptance checks."""


def authenticate(user: object) -> bool:
    """Return whether a user may sign in."""
    return bool(getattr(user, "is_active", False))


def display_name(first: str, last: str) -> str:
    """Format a display name without changing either input value."""
    return f"{first.strip()} {last.strip()}".strip()
