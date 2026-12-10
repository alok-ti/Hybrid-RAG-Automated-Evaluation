"""Example test module for fixture coverage and test-file payload metadata."""

from src.auth import authenticate


def test_active_user_can_authenticate() -> None:
    user = type("User", (), {"is_active": True})()
    assert authenticate(user) is True
