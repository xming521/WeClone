"""The adapters' connections, one per channel: a newer one takes an older one's place.

Frames are JSON objects with a `type`:

    adapter -> harness  hello  the platform's name (the prompt says it) and whether the platform lets it push
    adapter -> harness  event  a message from a contact: platform message id, sender id and name, reply address,
                               kind, text, the quoted text of a quote, and how many seconds ago it was sent
    harness -> adapter  received  an event is stored: its platform message id, and whether a reply will be made
    harness -> adapter  send   a message of the clone that is due: its id, the reply address, the text, and for a
                               channel that answers at once the platform id of the message it answers and whether
                               more of the reply follows
    adapter -> harness  ack    a send's result: sent, with the platform's message id, or failed
    harness -> adapter  error  a frame that could not be taken, with an event's platform message id

An event is stored once, however often it comes: an adapter keeps each until it is received or refused, and sends
what is left again after a reconnect. Each message of the clone is sent once: one whose ack does not come in time,
or whose connection goes before it does, is left unknown and not sent again.
"""

import asyncio
import contextlib

from loguru import logger

# How long a send waits for its ack before the message is left unknown.
ACK_SECONDS = 30
# Close codes: another connection took this one's place; the channel's token changed or it was disabled; no valid
# token; a browser's request.
REPLACED, TOKEN_CHANGED, UNAUTHORIZED, FROM_BROWSER = 4000, 4001, 4401, 4403


class Connection:
    def __init__(self, websocket, channel_id: str):
        self.websocket = websocket
        self.channel_id = channel_id
        self.acks: dict[str, asyncio.Future] = {}
        self.ready = False  # once the hello came

    async def deliver(self, frame: dict) -> dict | None:
        """Sends a message and waits for its ack; None when none came in time or the connection went."""
        future = asyncio.get_running_loop().create_future()
        self.acks[frame["id"]] = future
        try:
            await self.websocket.send_json(frame)
            return await asyncio.wait_for(future, ACK_SECONDS)
        except Exception as exc:
            logger.warning(f"渠道 {self.channel_id} 的消息没有确认：{type(exc).__name__}")
            return None
        finally:
            self.acks.pop(frame["id"], None)

    def acked(self, frame: dict) -> None:
        future = self.acks.get(str(frame.get("id")))
        if future is not None and not future.done():
            future.set_result(frame)

    def lost(self) -> None:
        for future in self.acks.values():
            if not future.done():
                future.set_result(None)

    async def close(self, code: int) -> None:
        self.lost()
        with contextlib.suppress(Exception):
            await self.websocket.close(code)


class Hub:
    def __init__(self):
        self.connections: dict[str, Connection] = {}
        self.loop: asyncio.AbstractEventLoop | None = None

    def attach(self, connection: Connection) -> Connection | None:
        """Makes `connection` the channel's; returns the one it replaces."""
        self.loop = asyncio.get_running_loop()
        old = self.connections.get(connection.channel_id)
        self.connections[connection.channel_id] = connection
        return old

    def detach(self, connection: Connection) -> None:
        connection.lost()
        if self.connections.get(connection.channel_id) is connection:
            del self.connections[connection.channel_id]

    def get(self, channel_id: str | None) -> Connection | None:
        found = self.connections.get(channel_id) if channel_id else None
        return found if found is not None and found.ready else None

    def connected(self, channel_id: str) -> bool:
        return self.get(channel_id) is not None

    def drop(self, channel_id: str) -> None:
        """Closes the channel's connection, from any thread: its token is no longer good."""
        connection = self.connections.pop(channel_id, None)
        if connection is not None and self.loop is not None and not self.loop.is_closed():
            asyncio.run_coroutine_threadsafe(connection.close(TOKEN_CHANGED), self.loop)
