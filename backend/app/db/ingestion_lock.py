"""Owner-token Redis locks used as the ingestion concurrency authority."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

_RELEASE_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""
_RENEW_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


class RedisLockClient(Protocol):
    """Redis commands required for lease ownership and compare-and-release."""

    async def set(
        self,
        name: str,
        value: str,
        *,
        nx: bool,
        ex: int,
    ) -> object: ...

    async def get(self, name: str) -> str | bytes | None: ...

    async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> object: ...


class RedisIngestionLock:
    """Manage ``lock:ingest:{repo_id}`` leases with a unique owner token."""

    def __init__(self, redis: RedisLockClient) -> None:
        self.redis = redis

    @staticmethod
    def key_for(repo_id: str) -> str:
        """Return the lock key after normalizing the repository UUID."""
        try:
            normalized_id = str(UUID(repo_id))
        except (ValueError, TypeError) as exc:
            raise ValueError("Repository identity must be a UUID") from exc
        return f"lock:ingest:{normalized_id}"

    async def owner(self, repo_id: str) -> str | None:
        """Return the current lease owner, if one exists."""
        value = await self.redis.get(self.key_for(repo_id))
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    async def acquire(self, repo_id: str, owner_token: str, *, ttl_seconds: int) -> bool:
        """Acquire a new lease atomically; return false when another owner holds it."""
        _validate_lease(owner_token, ttl_seconds)
        result = await self.redis.set(self.key_for(repo_id), owner_token, nx=True, ex=ttl_seconds)
        return result is True or result == "OK" or result == b"OK"

    async def ensure_owned(self, repo_id: str, owner_token: str, *, ttl_seconds: int) -> bool:
        """Confirm ownership, reacquiring an expired lease only when the key is empty."""
        _validate_lease(owner_token, ttl_seconds)
        key = self.key_for(repo_id)
        current = await self.owner(repo_id)
        if current == owner_token:
            return await self.renew(repo_id, owner_token, ttl_seconds=ttl_seconds)
        if current is not None:
            return False
        result = await self.redis.set(key, owner_token, nx=True, ex=ttl_seconds)
        return result is True or result == "OK" or result == b"OK"

    async def renew(self, repo_id: str, owner_token: str, *, ttl_seconds: int) -> bool:
        """Extend a lease only if the stored owner token still matches."""
        _validate_lease(owner_token, ttl_seconds)
        result = await self.redis.eval(
            _RENEW_SCRIPT,
            1,
            self.key_for(repo_id),
            owner_token,
            ttl_seconds * 1000,
        )
        return result == 1 or result == b"1"

    async def release(self, repo_id: str, owner_token: str) -> bool:
        """Delete a lease only if this caller still owns it."""
        if not owner_token:
            raise ValueError("Lock owner token must not be empty")
        result = await self.redis.eval(
            _RELEASE_SCRIPT,
            1,
            self.key_for(repo_id),
            owner_token,
        )
        return result == 1 or result == b"1"


def _validate_lease(owner_token: str, ttl_seconds: int) -> None:
    if not owner_token or len(owner_token) > 128:
        raise ValueError("Lock owner token must contain 1 to 128 characters")
    if isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
        raise ValueError("Lock TTL must be a positive number of seconds")
