"""WeClone's AI clone on a bot of AstrBot: the bot's private messages go to the clone, and it sends what the clone says.

Each entry of the settings is one bot and the WeClone channel it is on. The private chats of such a bot are the
clone's alone: AstrBot's own model, its commands and other plugins do not answer there, even while WeClone is away.
Group chats and other bots are left as they are.
"""

import asyncio
import sys

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star

from .link import Link

# What WeClone calls each kind of message component, by the component's class in AstrBot; any other is "other".
KINDS = {"Face": "sticker", "Image": "image", "Record": "voice", "Video": "video", "File": "file"}
# How a message that mixes text with others shows them: the marks the clone's prompt uses for a message of that kind
# (MESSAGE_KINDS and OTHER_KIND in WeClone's weclone/prompts/harness.py).
MARKS = {
    "sticker": "[表情]",
    "image": "[图片]",
    "voice": "[语音]",
    "video": "[视频]",
    "file": "[文件]",
    "other": "[消息]",
}
# Components that say nothing to read: a mention of the bot, a nudge.
SILENT = {"At", "AtAll", "Poke"}
# WeClone's limits on a message.
TEXT_CHARS, NAME_CHARS, ID_CHARS = 4000, 200, 200

# What people call the platform behind an AstrBot adapter, which the clone is told it chats on: for the adapters whose
# type is not already the name. Any other goes by its display name or its type.
PLATFORMS = {
    "aiocqhttp": "QQ",
    "qq_official": "QQ",
    "qq_official_webhook": "QQ",
    "weixin_oc": "微信",
    "weixin_official_account": "微信公众号",
    "wecom": "企业微信",
    "wecom_ai_bot": "企业微信",
    "lark": "飞书",
    "dingtalk": "钉钉",
    "telegram": "Telegram",
    "discord": "Discord",
    "slack": "Slack",
    "line": "LINE",
    "webchat": "网页聊天",
}
# AstrBot's own web chat, there beside the bots the owner added.
WEBCHAT = "webchat"


def can_push(platform) -> bool:
    """Whether a message can be sent to a contact at any time. A platform's adapter says so itself, but AstrBot's say
    it can on three where sending without a message to answer fails or goes elsewhere (as of 4.27.4, read from each
    adapter's send_by_session): WeChat official accounts, WeCom's AI bot, whose pushes go to a group's webhook, and
    WeCom in customer-service mode."""
    meta = platform.meta()
    if not getattr(meta, "support_proactive_message", True):
        return False
    if meta.name in ("weixin_official_account", "wecom_ai_bot"):
        return False
    return not (meta.name == "wecom" and hasattr(getattr(platform, "client", None), "kf_message"))


def described(chain) -> tuple[str, str, str | None] | None:
    """A message as WeClone takes it: its kind, its text and what it quotes; None when there is nothing to read, as in
    a notice from the platform."""
    kinds, words, quote = [], [], None
    for part in chain or []:
        name = type(part).__name__
        if name == "Plain":
            words.append(part.text or "")
            if words[-1].strip():
                kinds.append("text")
        elif name == "Reply":
            quoted = described(part.chain)
            quote = part.message_str or (quoted and (quoted[1] or MARKS[quoted[0]])) or None
        elif name not in SILENT:
            kinds.append(KINDS.get(name, "other"))
            words.append(MARKS[kinds[-1]])
    text = "".join(words).strip()[:TEXT_CHARS]
    if not kinds:
        return None
    if quote:
        return "quote", text, quote[:TEXT_CHARS]
    if len(kinds) == 1 and kinds[0] != "text":
        return kinds[0], "", None
    return "text", text, None


class WeClonePlugin(Star):
    def __init__(self, context: Context, config: dict):
        super().__init__(context)
        self.config = config
        self.links: list[tuple[str, Link]] = []  # the bot's ID as filled in, and its channel
        self.tasks: list[asyncio.Task] = []

    async def initialize(self) -> None:
        for entry in self.config.get("channels") or []:
            address, token, bot = ((entry.get(key) or "").strip() for key in ("address", "token", "bot"))
            if not address or not token:
                logger.warning("[WeClone] 有一个渠道没有填写连接地址或令牌，已跳过")
                continue
            if any(bot == other for other, _ in self.links):
                logger.warning(f"[WeClone] 机器人「{bot}」填写了多个渠道，只使用第一个")
                continue
            link = Link(address, token, lambda bot=bot: self.hello(bot), self.send, Log(bot))
            self.links.append((bot, link))
            self.tasks.append(asyncio.create_task(link.run()))

    async def terminate(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def platform(self, bot: str):
        """The bot an entry is for, None while it is not running: the one with the ID, or without one the only bot."""
        running = self.context.platform_manager.platform_insts
        if bot:
            return next((p for p in running if p.meta().id == bot), None)
        others = [p for p in running if p.meta().name != WEBCHAT]
        return others[0] if len(others) == 1 else None

    def hello(self, bot: str) -> dict | None:
        platform = self.platform(bot)
        if platform is None:
            return None
        meta = platform.meta()
        name = PLATFORMS.get(meta.name) or getattr(meta, "adapter_display_name", None) or meta.name
        return {"platform": name[:40], "can_push": can_push(platform)}

    async def send(self, address: str, text: str) -> None:
        if not await self.context.send_message(address, self.chain(text)):
            raise RuntimeError("机器人没有在运行")

    @staticmethod
    def chain(text: str) -> MessageChain:
        chain = MessageChain().message(text)
        chain.use_markdown_ = False  # People do not chat in Markdown.
        return chain

    # Before every other plugin and command.
    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE, priority=sys.maxsize)
    async def on_private_message(self, event: AstrMessageEvent):
        """把私聊消息交给 WeClone 的 AI 分身"""
        for bot, link in self.links:
            platform = self.platform(bot)
            if platform is not None and platform.meta().id == event.get_platform_id():
                break
        else:
            return
        event.stop_event()
        found = described(event.get_messages())
        sender = event.get_sender_id()
        if found is None or not sender or sender == event.get_self_id():
            return
        kind, text, quote = found
        message = {
            # With the chat's, since some platforms number the messages of each chat on their own.
            "message_id": f"{event.session_id}:{event.message_obj.message_id}"[-ID_CHARS:],
            "user_id": sender,
            "user_name": event.get_sender_name()[:NAME_CHARS],
            "reply_address": event.unified_msg_origin,
            "kind": kind,
            "text": text,
            "quote": quote,
            # When it reached AstrBot, which handles messages side by side: two in a row may get here out of order.
            "at": event.created_at,
        }
        if can_push(platform):
            await link.submit(message)
        else:
            await link.exchange(message, lambda reply: event.send(self.chain(reply)))


class Log:
    """AstrBot's log, each line saying which bot it is about."""

    def __init__(self, bot: str):
        self.prefix = f"[WeClone{f' {bot}' if bot else ''}] "

    def info(self, text: str) -> None:
        logger.info(self.prefix + text)

    def warning(self, text: str) -> None:
        logger.warning(self.prefix + text)

    def error(self, text: str) -> None:
        logger.error(self.prefix + text)
