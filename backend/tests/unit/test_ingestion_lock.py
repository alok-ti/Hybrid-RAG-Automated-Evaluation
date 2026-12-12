"""Redis lock ownership and compare-and-delete unit coverage."""

from __future__ import annotations

import asyncio

import pytest

from app.db.ingestion_lock import RedisIngestionLock

REPO_ID = "2ca56b8a-ff38-5033-a6d8-03ecfe5c4576"


class FakeRedis:
    """Minimal deterministic Redis test double for NX leases and Lua scripts."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expirations: dict[str, int] = {}

    async def set(self, name: str, value: str, *, nx: bool, ex: int) -> str | None:
        if nx and name in self.values:
            return None
        self.values[name] = value
        self.expirations[name] = ex
        return "OK"

    async def get(self, name: str) -> str | None:
        return self.values.get(name)

    async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> int:
        assert numkeys == 1
        key = str(keys_and_args[0])
        owner = str(keys_and_args[1])
        if self.values.get(key) != owner:
            return 0
        if "PEXPIRE" in script:
            self.expirations[key] = int(keys_and_args[2]) // 1000
            return 1
        del self.values[key]
        self.expirations.pop(key, None)
        return 1


@pytest.mark.asyncio
async def test_only_one_concurrent_owner_acquires_a_repository_lease() -> None:
    redis = FakeRedis()
    lock = RedisIngestionLock(redis)

    acquired = await asyncio.gather(
        lock.acquire(REPO_ID, "job-a", ttl_seconds=60),
        lock.acquire(REPO_ID, "job-b", ttl_seconds=60),
    )

    assert sum(acquired) == 1
    assert await lock.owner(REPO_ID) in {"job-a", "job-b"}
    assert list(redis.values) == [f"lock:ingest:{REPO_ID}"]


@pytest.mark.asyncio
async def test_release_and_renew_only_succeed_for_the_lock_owner() -> None:
    redis = FakeRedis()
    lock = RedisIngestionLock(redis)
    assert await lock.acquire(REPO_ID, "owner", ttl_seconds=60)

    assert await lock.release(REPO_ID, "not-owner") is False
    assert await lock.renew(REPO_ID, "not-owner", ttl_seconds=90) is False
    assert await lock.renew(REPO_ID, "owner", ttl_seconds=90) is True
    assert redis.expirations[lock.key_for(REPO_ID)] == 90
    assert await lock.release(REPO_ID, "owner") is True
    assert await lock.owner(REPO_ID) is None


@pytest.mark.asyncio
async def test_worker_can_reacquire_only_an_expired_lease() -> None:
    redis = FakeRedis()
    lock = RedisIngestionLock(redis)

    assert await lock.ensure_owned(REPO_ID, "same-job", ttl_seconds=30) is True
    assert await lock.ensure_owned(REPO_ID, "same-job", ttl_seconds=60) is True
    assert await lock.ensure_owned(REPO_ID, "new-job", ttl_seconds=60) is False
    assert await lock.release(REPO_ID, "same-job") is True
    assert await lock.ensure_owned(REPO_ID, "new-job", ttl_seconds=60) is True


def test_lock_keys_require_a_uuid_repository_identity() -> None:
    assert RedisIngestionLock.key_for(REPO_ID) == f"lock:ingest:{REPO_ID}"
    with pytest.raises(ValueError, match="UUID"):
        RedisIngestionLock.key_for("../other-repo")
