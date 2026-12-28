"""The clones' background work while the server is up: their body clocks and the message loop.

It runs once there is a clone's database and the data can be read, which in encrypted mode is from the start with the
key kept on this machine, or else from the owner's next sign-in (Harness.keep_key). Of several servers on the same
data, one runs it; another takes over when that one ends.
"""

import asyncio

from filelock import FileLock, Timeout
from loguru import logger

from weclone.harness import tasks
from weclone.harness.interaction import loop
from weclone.harness.interaction.runs import Interaction
from weclone.utils import secure_storage

CHECK_SECONDS = 1
ERROR_SLEEP_SECONDS = 60
LOCK_NAME = "harness.server.lock"


async def run(interaction: Interaction, started: asyncio.Event) -> None:
    """Sets `started` once the work has begun, or is known to have to wait."""
    harness = interaction.harness
    lock = FileLock(str(harness.store.data_dir / LOCK_NAME))
    told = False

    def readable() -> bool:
        return harness.store.exists() and secure_storage.is_unlocked()

    while True:
        sleep = CHECK_SECONDS
        if readable():
            try:
                with lock.acquire(blocking=False):
                    told = False
                    await work(interaction, readable, started)
            except Timeout:
                if not told:
                    told = True
                    logger.info("另一个 WeClone 服务正在运行 AI 分身，它退出后由这个服务接上")
            except Exception:
                logger.exception("AI 分身的后台任务出错，稍后再试")
                sleep = ERROR_SLEEP_SECONDS
        started.set()
        await asyncio.sleep(sleep)


async def work(interaction: Interaction, readable, started: asyncio.Event) -> None:
    """Works for as long as the data can be read."""
    harness = interaction.harness
    await asyncio.to_thread(tasks.recover, harness)
    running = [asyncio.create_task(tasks.run_clocks(harness)), asyncio.create_task(loop.run(interaction))]
    harness.serving = True
    started.set()
    try:
        while readable():
            done, _ = await asyncio.wait(running, timeout=CHECK_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
    finally:
        harness.serving = False
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
