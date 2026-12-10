"""Graceful Phase 0 worker process that waits until work is scheduled."""

import asyncio
import signal
from collections.abc import Callable

from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


async def idle_until_shutdown(
    register_signal_handler: Callable[[signal.Signals, Callable[[], None]], None],
) -> None:
    """Wait without polling until SIGINT or SIGTERM requests shutdown."""
    stop_event = asyncio.Event()
    stop = stop_event.set
    register_signal_handler(signal.SIGINT, stop)
    register_signal_handler(signal.SIGTERM, stop)
    logger.info("idle_worker_started")
    await stop_event.wait()
    logger.info("idle_worker_stopped")


async def run_worker() -> None:
    """Run the idle worker with the current event loop's signal handlers."""
    loop = asyncio.get_running_loop()
    await idle_until_shutdown(loop.add_signal_handler)


def main() -> None:
    """Configure JSON logs and run the worker process."""
    configure_logging("INFO")
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
