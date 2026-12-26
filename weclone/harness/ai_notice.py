"""How a contact knows that they are talking to the clone: a notice that goes out before its first message to them on
a channel, unless the owner turned that off there, and the answer to the passphrase, a message that is only the
project's name.

Both are fixed texts sent by code, so neither the reply model nor the owner's rules can change them. They and the
passphrase are messages of kind `notice`, which are no part of the chat: the owner sees them, the clone does not.
"""

import re
import sqlite3
import unicodedata
from collections.abc import Iterable
from datetime import datetime, tzinfo

KIND = "notice"
# The project's name: whoever wonders whether this is WeClone knows it already, and hardly anyone sends it on its own
# for another reason.
PASSPHRASE = "weclone"

# Each text by language, then by reply mode.
NOTICES = {
    "zh": {
        "auto": "【自动消息】这个账号目前由 WeClone AI 分身回复，发送 weclone 可以随时确认。",
        "draft": "【自动消息】这个账号的回复由 WeClone AI 分身起草、本人确认后发出，发送 weclone 可以随时确认。",
    },
    "en": {
        "auto": "[Automatic message] A WeClone AI clone currently replies on this account. "
        "Send weclone at any time to check.",
        "draft": "[Automatic message] Replies on this account are drafted by a WeClone AI clone and approved by "
        "the owner. Send weclone at any time to check.",
    },
}
ANSWERS = {
    "zh": {
        "auto": "这个聊天由 WeClone AI 分身自动回复。",
        "draft": "这里的回复由 WeClone AI 分身起草、本人确认后发出。",
        "off": "AI 分身已关闭，现在不会自动回复。",
    },
    "en": {
        "auto": "A WeClone AI clone replies automatically in this chat.",
        "draft": "Replies here are drafted by a WeClone AI clone and approved by the owner.",
        "off": "The AI clone is turned off and does not reply automatically now.",
    },
}
LATEST = {"zh": "最近一条 AI 消息：{time}。", "en": " Latest AI message: {time}."}
# The fine-tuned clone's answer: /v1 is not told who is asking, nor whether a reply went out.
FINE_TUNED_ANSWERS = {
    "zh": "这个聊天由 WeClone 微调分身自动回复。",
    "en": "A fine-tuned WeClone clone replies automatically in this chat.",
}

# How many of a chat's latest messages tell its language.
LANGUAGE_MESSAGES = 20
LINK = re.compile(r"\S+://\S+")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# Kana one by one, as Japanese mixes them with Han; other scripts by the word.
OTHER = re.compile(r"[\u3040-\u30ff]|[^\W\d_\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]+")


def is_passphrase(text: str) -> bool:
    """Whether the whole message is the passphrase, whatever its case, width, spaces and punctuation."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in folded if char.isalnum()) == PASSPHRASE


def language(texts: Iterable[str]) -> str | None:
    """The language to tell someone in who chats like this: Chinese when most of it is, English for any other. None
    when nothing was said in words."""
    said = LINK.sub(" ", "\n".join(text for text in texts if not is_passphrase(text)))
    han, other = len(HAN.findall(said)), len(OTHER.findall(said))
    if not han and not other:
        return None
    return "zh" if han >= other else "en"


def chat_language(db: sqlite3.Connection, user_id: str, character_id: str) -> str | None:
    """The language of a chat, by what both sides wrote last, the reply about to go out among it."""
    rows = db.execute(
        "SELECT content FROM messages WHERE user_id=? AND character_id=? AND kind IN ('text', 'quote') "
        "ORDER BY sequence_no DESC LIMIT ?",
        (user_id, character_id, LANGUAGE_MESSAGES),
    )
    return language(row["content"] for row in rows)


def worded(by_language: dict[str, str], chosen: str | None) -> str:
    """The text in the chat's language, in every one when that is not known."""
    return by_language[chosen] if chosen else "\n".join(by_language.values())


def notice(reply_mode: str, chosen: str | None) -> str:
    """The notice to a contact in this reply mode; what the owner sends of the clone's in `off` they approved."""
    mode = "auto" if reply_mode == "auto" else "draft"
    return worded({name: texts[mode] for name, texts in NOTICES.items()}, chosen)


def told(db: sqlite3.Connection, user_id: str, character_id: str, channel_id: str, reply_mode: str) -> bool:
    """Whether the contact has been told on this channel, by the notice or an answer to the passphrase. Someone told
    that the owner approves the replies has not been told of automatic ones."""
    return bool(
        db.execute(
            "SELECT 1 FROM messages WHERE user_id=? AND character_id=? AND channel_id=? AND kind=? "
            "AND author='clone' AND status IN ('sent', 'unknown') "
            "AND (?!='auto' OR json_extract(metadata, '$.reply_mode')='auto')",
            (user_id, character_id, channel_id, KIND, reply_mode),
        ).fetchone()
    )


def last_said_at(db: sqlite3.Connection, user_id: str, character_id: str) -> str | None:
    """When the clone's latest message to the contact went out."""
    return db.execute(
        "SELECT MAX(sent_at) FROM messages WHERE user_id=? AND character_id=? AND kind!=? AND author='clone' "
        "AND status IN ('sent', 'unknown')",
        (user_id, character_id, KIND),
    ).fetchone()[0]


def answer(reply_mode: str, last_said: str | None, now: datetime, zone: tzinfo, chosen: str | None) -> str:
    """The answer to the passphrase: how this chat is answered now, and when the clone last said something."""
    texts = {name: by_mode[reply_mode] for name, by_mode in ANSWERS.items()}
    if last_said is not None:
        at = datetime.fromisoformat(last_said).astimezone(zone)
        this_year = at.year == now.astimezone(zone).year
        # Month and day alone read differently from one English-speaking country to another.
        times = {"zh": at.strftime("%m-%d %H:%M" if this_year else "%Y-%m-%d %H:%M")}
        times["en"] = at.strftime("%Y-%m-%d %H:%M")
        texts = {name: text + LATEST[name].format(time=times[name]) for name, text in texts.items()}
    return worded(texts, chosen)
