"""One WeClone channel's connection: its WebSocket, kept up, and the messages on it.

The plugin only carries messages. When to answer, what to merge and what to drop is decided in WeClone, so a message
of the clone is sent on the moment it comes. The frames are described in WeClone's weclone/harness/channels/hub.py.

A contact's message is kept until WeClone says it has it, and what is left is sent again after a reconnect: WeClone
stores one that comes twice once. Nothing here depends on AstrBot.
"""

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import aiohttp

# Seconds between tries to connect: doubled each time up to the last.
RETRY_SECONDS = (1, 60)
# A bot not there yet is worth a word only after this wait: AstrBot starts its plugins before its bots.
BOT_START_SECONDS = 4
# How often the connection is checked, so that one gone silent is noticed.
HEARTBEAT_SECONDS = 30
# How many messages are kept while WeClone is away; the oldest go first.
KEPT_MESSAGES = 1000
# How long a message on a platform that cannot push is held open for its reply: as long as AstrBot's own adapter for
# WeChat official accounts waits for one.
HOLD_SECONDS = 180
# WeClone's close code when another connection took this one's place.
REPLACED = 4000


@dataclass
class Held:
    """A message held open for its reply, which goes out as one message, since some platforms take only one."""

    lines: list[str] = field(default_factory=list)
    complete: asyncio.Event = field(default_factory=asyncio.Event)
    sent: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class Link:
    def __init__(
        self,
        address: str,
        token: str,
        hello: Callable[[], dict | None],
        send: Callable[[str, str], Awaitable[None]],
        log,
    ):
        """`hello` gives the bot's platform and whether it can push, None while the bot is not running; `send`
        sends a text to a reply address and raises when it cannot."""
        self.address, self.token = address, token
        self.hello, self.send, self.log = hello, send, log
        self.websocket: aiohttp.ClientWebSocketResponse | None = None
        self.kept: dict[str, dict] = {}
        self.held: dict[str, Held] = {}
        self.sending: set[asyncio.Task] = set()
        self.trouble = ""

    # The connection.

    async def run(self) -> None:
        """Keeps the connection up until cancelled, or until another one takes its place."""
        wait = RETRY_SECONDS[0]
        async with aiohttp.ClientSession() as session:
            while True:
                hello = self.hello()
                if hello is None:
                    if wait > BOT_START_SECONDS:
                        self.report("机器人没有在运行，或者需要在插件设置里填写它的 ID")
                else:
                    try:
                        async with session.ws_connect(
                            self.address,
                            headers={"Authorization": f"Bearer {self.token}"},
                            heartbeat=HEARTBEAT_SECONDS,
                        ) as websocket:
                            wait, self.trouble = RETRY_SECONDS[0], ""
                            self.log.info("已连接 WeClone")
                            await self.talk(websocket, hello)
                        if websocket.close_code == REPLACED:
                            self.log.error("另一个程序用同一个渠道的令牌连接了 WeClone，这里不再连接")
                            return
                        self.report("和 WeClone 的连接断开")
                    except aiohttp.WSServerHandshakeError as exc:
                        if exc.status == 403:
                            self.report(
                                "WeClone 拒绝连接：请检查连接地址和令牌，并确认 WeClone 启动时带了 --harness"
                            )
                        else:
                            self.report(f"连接不上 WeClone：HTTP {exc.status}")
                    except Exception as exc:
                        self.report(f"连接不上 WeClone：{type(exc).__name__}")
                await asyncio.sleep(wait)
                wait = min(wait * 2, RETRY_SECONDS[1])

    def report(self, trouble: str) -> None:
        """Logs what is wrong once, not at every try."""
        if trouble != self.trouble:
            self.log.warning(f"{trouble}，会自动重试")
            self.trouble = trouble

    async def talk(self, websocket: aiohttp.ClientWebSocketResponse, hello: dict) -> None:
        await websocket.send_json({"type": "hello", **hello})
        self.websocket = websocket
        try:
            for message in list(self.kept.values()):
                await websocket.send_json(self.event(message))
            async for message in websocket:
                if message.type == aiohttp.WSMsgType.TEXT:
                    self.take(websocket, message.json())
        finally:
            self.websocket = None

    def take(self, websocket: aiohttp.ClientWebSocketResponse, frame: dict) -> None:
        kind, message_id = frame.get("type"), frame.get("message_id")
        if kind == "received":
            self.kept.pop(message_id, None)
            if not frame.get("answering") and message_id in self.held:
                self.held[message_id].complete.set()
        elif kind == "error":
            self.kept.pop(message_id, None)
            self.log.warning(f"WeClone 没有接受一条消息：{frame.get('error')}")
        elif kind == "send":
            # On its own, so that a slow platform does not keep the other contacts waiting.
            task = asyncio.create_task(self.deliver(websocket, frame))
            self.sending.add(task)
            task.add_done_callback(self.sending.discard)

    async def deliver(self, websocket: aiohttp.ClientWebSocketResponse, frame: dict) -> None:
        """Sends a message of the clone and tells WeClone how that went."""
        ack = {"type": "ack", "id": frame["id"], "ok": True}
        try:
            if self.pushes():
                await self.send(frame["reply_address"], frame["text"])
            else:
                await self.reply(frame)
        except Exception as exc:
            self.log.warning(f"一条回复没有发出去：{exc}")
            ack.update(ok=False, error=str(exc) or type(exc).__name__)
        with contextlib.suppress(Exception):
            # Gone meanwhile: WeClone takes the message as sent.
            await websocket.send_json(ack)

    # The contacts' messages.

    def pushes(self) -> bool:
        return bool((self.hello() or {}).get("can_push"))

    async def submit(self, message: dict) -> None:
        """Hands a contact's message to WeClone, now or once it is back."""
        self.kept[message["message_id"]] = message
        while len(self.kept) > KEPT_MESSAGES:
            del self.kept[next(iter(self.kept))]
        if self.websocket is not None:
            with contextlib.suppress(Exception):
                await self.websocket.send_json(self.event(message))

    @staticmethod
    def event(message: dict) -> dict:
        """The frame of a message, whose `at`, when it came by this machine's clock, goes as how long ago that is."""
        rest = {key: value for key, value in message.items() if key != "at"}
        return {"type": "event", **rest, "seconds_ago": max(time.time() - message["at"], 0)}

    async def exchange(self, message: dict, answer: Callable[[str], Awaitable[None]]) -> None:
        """For a platform that cannot push: hands the message over and holds it open, since the reply can only go
        out as the answer to it."""
        held = self.held[message["message_id"]] = Held()
        try:
            await self.submit(message)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(held.complete.wait(), HOLD_SECONDS)
            held.complete.set()
            if held.lines:
                await answer("\n".join(held.lines))
            held.sent.set_result(None)
        except Exception as exc:
            held.sent.set_exception(exc)
            held.sent.exception()  # Told to WeClone when a line still waits for it; else there is nobody to tell.
            self.log.warning(f"一条回复没有发出去：{exc}")
        finally:
            del self.held[message["message_id"]]

    async def reply(self, frame: dict) -> None:
        """Adds a line to the reply of the message held for it. The last one waits for the reply to go out; the ones
        before it are acked at once, since WeClone sends a line only after the ack of the one before."""
        held = self.held.get(frame.get("in_reply_to"))
        if held is None or held.complete.is_set():
            raise RuntimeError("已经过了可以回复的时间")
        held.lines.append(frame["text"])
        if not frame.get("more"):
            held.complete.set()
            await asyncio.shield(held.sent)
