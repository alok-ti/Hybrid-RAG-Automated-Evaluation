"""Unit tests for the graceful idle worker shutdown signal."""

import asyncio
import signal
from collections.abc import Callable

from app.workers.idle import idle_until_shutdown


async def test_worker_waits_until_a_shutdown_signal() -> None:
    handlers: dict[signal.Signals, Callable[[], None]] = {}

    def register(sig: signal.Signals, callback: Callable[[], None]) -> None:
        handlers[sig] = callback

    task = asyncio.create_task(idle_until_shutdown(register))
    await asyncio.sleep(0)

    assert signal.SIGINT in handlers
    assert signal.SIGTERM in handlers
    assert not task.done()

    handlers[signal.SIGTERM]()
    await task
    assert task.done()
