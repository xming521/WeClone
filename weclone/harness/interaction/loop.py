"""The message loop: starts the runs and sends the messages that are due, then sleeps until the next one is, or until
something new comes in (a message, an ack, the owner's word on a draft, a channel connecting).

It keeps nothing of its own but what it is working on: what is due is asked of the business database each time.
Writing a reply and touching the database run in worker threads; a pair's runs go one at a time (the pair lock), and
REPLY_WORKERS of them at once.
"""

import asyncio
import contextlib

from loguru import logger

from weclone.harness.interaction.runs import Interaction
from weclone.harness.runtime import REPLY_WORKERS

MAX_SLEEP_SECONDS = 60
ERROR_SLEEP_SECONDS = 5


async def run(interaction: Interaction) -> None:
    loop = asyncio.get_running_loop()
    woken = asyncio.Event()
    interaction.waker = lambda: loop.call_soon_threadsafe(woken.set)
    writers = asyncio.Semaphore(REPLY_WORKERS)
    working: set[asyncio.Task] = set()

    def spawn(item: str, work) -> None:
        if not interaction.claim(item):
            return

        async def go():
            try:
                await work()
            except Exception:
                logger.exception("回合处理出错")
            finally:
                interaction.release(item)
                woken.set()

        task = asyncio.create_task(go())
        working.add(task)
        task.add_done_callback(working.discard)

    async def generate(run_id: str):
        async with writers:
            await asyncio.to_thread(interaction.generate, run_id)

    async def send(message_id: str):
        frame = await asyncio.to_thread(interaction.take, message_id)
        if frame is None:
            return
        connection = interaction.hub.get(frame.pop("channel_id"))
        ack = await connection.deliver(frame) if connection is not None else None
        # The frame may be of the notice that goes before the message.
        await asyncio.to_thread(interaction.delivered, frame["id"], ack)

    try:
        await asyncio.to_thread(interaction.recover)
        while True:
            woken.clear()
            try:
                due = await asyncio.to_thread(interaction.due)
            except Exception:
                logger.exception("读不到到点的回合和消息，稍后再试")
                await asyncio.sleep(ERROR_SLEEP_SECONDS)
                continue
            for run_id in due.runs:
                spawn(run_id, lambda run_id=run_id: generate(run_id))
            for message_id in due.messages:
                spawn(message_id, lambda message_id=message_id: send(message_id))
            sleep = MAX_SLEEP_SECONDS
            if due.wake is not None:
                sleep = min(max((due.wake - interaction.harness.now()).total_seconds(), 0), sleep)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(woken.wait(), sleep)
    finally:
        interaction.waker = None
        for task in working:
            task.cancel()
        await asyncio.gather(*working, return_exceptions=True)
