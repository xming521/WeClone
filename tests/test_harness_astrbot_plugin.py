"""The AstrBot plugin as an owner installs it, from the zip the server hands out, against a real WeClone server. Only
AstrBot itself is a stand-in: the few names the plugin imports, and platforms that record what is sent through them."""

import asyncio
import importlib
import io
import logging
import socket
import sys
import threading
import time
import types
import zipfile
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

from tests.test_harness_chat import said
from tests.test_harness_interaction import clone  # noqa: F401
from weclone.harness import ai_notice
from weclone.prompts import harness as prompts
from weclone.server.app import create_app

pytest.importorskip("aiohttp")


def component(name, **fields):
    return type(name, (SimpleNamespace,), {})(**fields)


class Chain:
    def __init__(self):
        self.text, self.use_markdown_ = "", None

    def message(self, text):
        self.text += text
        return self


class Star:
    def __init__(self, context, config=None):
        self.context = context


class Platform:
    """A platform of AstrBot's; `sent` is what went out through it, as (address or None for an answer, text)."""

    def __init__(self, name, id, **meta):
        self.sent, self.online = [], True
        self.info = SimpleNamespace(name=name, id=id, **{"support_proactive_message": True, **meta})

    def meta(self):
        return self.info


class Context:
    def __init__(self, *platforms):
        self.platform_manager = SimpleNamespace(platform_insts=list(platforms))

    async def send_message(self, address, chain):
        for platform in self.platform_manager.platform_insts:
            if platform.meta().id == address.split(":")[0]:
                if not platform.online:
                    raise RuntimeError("ApiNotAvailable")
                platform.sent.append((address, chain.text))
                return True
        return False


class Event:
    def __init__(self, platform, text, number, sender="10001", chain=None):
        self.platform, self.session_id, self.stopped = platform, sender, False
        self.sender, self.created_at = sender, time.time()
        self.message_obj = SimpleNamespace(message_id=number)
        self.chain = [component("Plain", text=text)] if chain is None else chain
        self.unified_msg_origin = f"{platform.meta().id}:FriendMessage:{sender}"

    def get_platform_id(self):
        return self.platform.meta().id

    def get_messages(self):
        return self.chain

    def get_sender_id(self):
        return self.sender

    def get_sender_name(self):
        return "阿明"

    def get_self_id(self):
        return "bot"

    def stop_event(self):
        self.stopped = True

    async def send(self, chain):
        self.platform.sent.append((None, chain.text))


@pytest.fixture
def server(clone):  # noqa: F811
    """A WeClone server that can be stopped and started again on the same port, answering without delays."""
    runtime, _, _, _, script = clone
    runtime.args.interaction.latency = "fast"
    runtime.args.interaction.wait_seconds = 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    running = []

    def start():
        app = create_app(static_dir=runtime.store.path.parent / "no-static", harness=runtime)
        served = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
        thread = threading.Thread(target=served.run)
        thread.start()
        while not served.started:
            time.sleep(0.01)
        running.append((served, thread))

    def stop():
        served, thread = running.pop()
        served.should_exit = True
        thread.join()

    start()
    http = httpx.Client(
        base_url=f"http://127.0.0.1:{port}", headers={"X-WeClone-Request": "1"}, trust_env=False
    )
    http.post("/api/auth/setup", json={"password": "harness-test", "confirmation": "harness-test"})
    yield SimpleNamespace(http=http, port=port, script=script, start=start, stop=stop, runtime=runtime)
    http.close()
    if running:
        stop()


@pytest.fixture
def plugin(server, tmp_path, monkeypatch):
    """The plugin's module, from the zip, and quick to connect again."""
    api = types.ModuleType("astrbot.api")
    api.logger = logging.getLogger("astrbot")
    event = types.ModuleType("astrbot.api.event")
    event.AstrMessageEvent, event.MessageChain = Event, Chain
    event.filter = SimpleNamespace(
        EventMessageType=SimpleNamespace(PRIVATE_MESSAGE="private"),
        event_message_type=lambda kind, priority: lambda handler: handler,
    )
    star = types.ModuleType("astrbot.api.star")
    star.Context, star.Star = Context, Star
    for name, module in (
        ("astrbot", types.ModuleType("astrbot")),
        ("astrbot.api", api),
        ("astrbot.api.event", event),
        ("astrbot.api.star", star),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    packed = server.http.get("/api/v1/channels/astrbot-plugin.zip")
    assert packed.headers["content-disposition"] == 'attachment; filename="astrbot_plugin_weclone.zip"'
    with zipfile.ZipFile(io.BytesIO(packed.content)) as archive:
        assert {"metadata.yaml", "main.py", "link.py", "_conf_schema.json"} <= {
            name.removeprefix("astrbot_plugin_weclone/") for name in archive.namelist()
        }
        archive.extractall(tmp_path / "plugins")
    monkeypatch.syspath_prepend(str(tmp_path / "plugins"))
    main = importlib.import_module("astrbot_plugin_weclone.main")
    link = sys.modules["astrbot_plugin_weclone.link"]
    monkeypatch.setattr(link, "RETRY_SECONDS", (0.05, 0.1))
    yield main
    for name in [n for n in sys.modules if n.startswith("astrbot_plugin_weclone")]:
        del sys.modules[name]


async def until(check, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = await asyncio.to_thread(check)
        if found:
            return found
        await asyncio.sleep(0.02)
    raise AssertionError("timed out")


def channel(server, name="小号"):
    made = server.http.post("/api/v1/channels", json={"character_id": "c1", "name": name}).json()
    return {
        "address": f"ws://127.0.0.1:{server.port}/api/v1/channels/{made['id']}/ws",
        "token": made["token"],
    }


def shown(server, name="小号"):
    listed = server.http.get("/api/v1/channels", params={"character_id": "c1"}).json()
    return next(c for c in listed if c["name"] == name)


def answer_everyone(server):
    """Puts every contact on automatic replies."""
    users = server.http.get("/api/v1/users", params={"character_id": "c1"}).json()
    for user in users:
        server.http.patch(
            f"/api/v1/users/{user['id']}/state", json={"character_id": "c1", "reply_mode": "auto"}
        )
    return users


def contents(server):
    """What was said in the chats, without the notices."""
    users = server.http.get("/api/v1/users", params={"character_id": "c1"}).json()
    return [
        (m["author"], m["content"], m["status"])
        for user in users
        for m in server.http.get(
            "/api/v1/chat/messages", params={"user_id": user["id"], "character_id": "c1"}
        ).json()
        if m["kind"] != "notice"
    ]


def test_a_bot_chats_as_the_clone_and_loses_nothing_while_weclone_is_away(server, plugin):
    async def chat():
        qq, other = Platform("aiocqhttp", "qq-1"), Platform("telegram", "tg-1")
        star = plugin.WeClonePlugin(Context(qq, other), {"channels": [{**channel(server), "bot": "qq-1"}]})
        await star.initialize()
        try:
            listed = await until(lambda: (c := shown(server))["connected"] and c)
            assert (listed["platform"], listed["effective_strategy"]) == ("QQ", "im")

            # Another bot of this AstrBot is not the clone's.
            left = Event(other, "你好", 1)
            await star.on_private_message(left)
            assert not left.stopped
            # Someone new is kept and not answered, by AstrBot either.
            first = Event(qq, "在吗", 1)
            await star.on_private_message(first)
            assert first.stopped
            await until(lambda: contents(server) == [("contact", "在吗", "received")])
            await until(lambda: not star.links[0][1].kept)

            await asyncio.to_thread(answer_everyone, server)
            server.script.append(said("在呢\n咋了"))
            await star.on_private_message(Event(qq, "周末有空吗", 2))
            address = "qq-1:FriendMessage:10001"
            notice = ai_notice.NOTICES["zh"]["auto"]
            await until(lambda: qq.sent == [(address, notice), (address, "在呢"), (address, "咋了")])
            await until(lambda: contents(server)[-1] == ("clone", "咋了", "sent"))

            # The bot is offline: WeClone hears that the message did not go out, and leaves it to the owner.
            qq.online = False
            server.script.append(said("好"))
            await star.on_private_message(Event(qq, "那就周六", 3))
            await until(lambda: contents(server)[-1] == ("clone", "好", "pending_approval"))
            qq.online = True

            # WeClone is away: what comes is kept, and handed over once it is back.
            await asyncio.to_thread(server.stop)
            await until(lambda: star.links[0][1].websocket is None)
            await star.on_private_message(Event(qq, "人呢", 4))
            await star.on_private_message(Event(qq, "睡了？", 5))
            server.script.append(said("刚看到"))
            await asyncio.to_thread(server.start)
            await until(lambda: qq.sent[-1] == (address, "刚看到"))
            assert [c[1] for c in contents(server)][-3:] == ["人呢", "睡了？", "刚看到"]
            assert not star.links[0][1].kept
        finally:
            await star.terminate()
        await until(lambda: not shown(server)["connected"])

    asyncio.run(chat())


def test_a_platform_that_cannot_push_gets_the_whole_reply_as_one_answer(server, plugin, monkeypatch):
    async def chat():
        bot = Platform("weixin_official_account", "mp")
        star = plugin.WeClonePlugin(
            Context(bot, Platform("webchat", "webchat")), {"channels": [channel(server)]}
        )
        await star.initialize()
        try:
            listed = await until(lambda: (c := shown(server))["connected"] and c)
            assert (listed["platform"], listed["effective_strategy"]) == ("微信公众号", "immediate")
            # Not answered: let go at once rather than held to the end.
            await asyncio.wait_for(star.on_private_message(Event(bot, "在吗", 1)), 5)
            assert bot.sent == []

            await asyncio.to_thread(answer_everyone, server)
            server.script.append(said("在呢\n咋了"))
            await asyncio.wait_for(star.on_private_message(Event(bot, "周末有空吗", 2)), 5)
            assert bot.sent == [(None, f"{ai_notice.NOTICES['zh']['auto']}\n在呢\n咋了")]
            await until(lambda: [c[2] for c in contents(server)][-2:] == ["sent", "sent"])

            await asyncio.wait_for(star.on_private_message(Event(bot, "weclone", 9)), 5)
            assert bot.sent.pop()[1].startswith(ai_notice.ANSWERS["zh"]["auto"])

            # Too late to answer: the reply is not sent, and WeClone is told.
            monkeypatch.setattr(sys.modules["astrbot_plugin_weclone.link"], "HOLD_SECONDS", 0)
            server.script.append(said("晚了"))
            await star.on_private_message(Event(bot, "喂", 3))
            await until(lambda: contents(server)[-1] == ("clone", "晚了", "failed"))
            assert len(bot.sent) == 1
        finally:
            await star.terminate()

    asyncio.run(chat())


def test_a_second_connection_with_the_same_token_ends_the_first(server, plugin):
    async def connect():
        settings = {"channels": [channel(server)]}
        first, second = (plugin.WeClonePlugin(Context(Platform("aiocqhttp", "qq")), settings) for _ in "ab")
        await first.initialize()
        await until(lambda: shown(server)["connected"])
        await second.initialize()
        try:
            # It gives way instead of taking the channel back, over and over.
            await asyncio.wait_for(first.tasks[0], 5)
            await until(lambda: second.links[0][1].websocket is not None)
        finally:
            await first.terminate()
            await second.terminate()

    asyncio.run(connect())


def test_a_wrong_token_and_a_bot_that_is_not_running_are_said_once(server, plugin, caplog):
    async def connect():
        good = channel(server)
        wrong, missing = {**good, "token": "wcch_wrong", "bot": "qq"}, {**good, "bot": "nobody"}
        star = plugin.WeClonePlugin(Context(Platform("aiocqhttp", "qq")), {"channels": [wrong, missing, {}]})
        sys.modules["astrbot_plugin_weclone.link"].BOT_START_SECONDS = 0
        await star.initialize()
        await asyncio.sleep(0.6)
        await star.terminate()
        assert not shown(server)["connected"]

    with caplog.at_level(logging.INFO, logger="astrbot"):
        asyncio.run(connect())
    lines = [record.getMessage() for record in caplog.records if record.name == "astrbot"]
    assert len(lines) == 3, lines
    assert any("令牌" in line and "[WeClone qq]" in line for line in lines)
    assert any("[WeClone nobody]" in line for line in lines)


def test_what_a_message_becomes(plugin):
    plain = lambda text: component("Plain", text=text)  # noqa: E731
    assert plugin.described([plain("你好")]) == ("text", "你好", None)
    assert plugin.described([component("Image")]) == ("image", "", None)
    assert plugin.described([component("Music")]) == ("other", "", None)
    assert plugin.described([plain("看这个"), component("Image"), component("At")]) == (
        "text",
        "看这个[图片]",
        None,
    )
    reply = component("Reply", message_str="周末去爬山吗", chain=[])
    assert plugin.described([reply, plain(" 去")]) == ("quote", "去", "周末去爬山吗")
    picture = component("Reply", message_str="", chain=[component("Image")])
    assert plugin.described([picture, plain("这是哪")]) == ("quote", "这是哪", "[图片]")
    # A typing notice, a nudge: nothing to read.
    assert (
        plugin.described([])
        is plugin.described([component("Poke")])
        is plugin.described([plain(" ")])
        is None
    )
    # The marks are the ones the clone's prompt uses.
    assert plugin.MARKS == {**prompts.MESSAGE_KINDS, "other": prompts.OTHER_KIND}


def test_which_platforms_can_push(plugin):
    assert plugin.can_push(Platform("aiocqhttp", "qq"))
    assert not plugin.can_push(Platform("some_new_one", "x", support_proactive_message=False))
    assert not plugin.can_push(Platform("wecom_ai_bot", "x"))
    wecom = Platform("wecom", "x")
    wecom.client = SimpleNamespace()
    assert plugin.can_push(wecom)
    wecom.client.kf_message = object()
    assert not plugin.can_push(wecom)
