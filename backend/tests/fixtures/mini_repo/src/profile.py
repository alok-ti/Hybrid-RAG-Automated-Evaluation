"""Small profile helper used as an unchanged path in incremental runs."""


def profile_label(user_id: str) -> str:
    """Build a stable label for a user's profile."""
    return f"profile:{user_id}"
