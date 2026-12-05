"""Android WhatsApp's backup (msgstore.db.crypt15), encrypted with the 64-digit key of an end-to-end encrypted backup.

wtsexporter (whatsapp-chat-exporter) decrypts it and lists its chats, each named by the phone number of the other side:
it maps the ids newer WhatsApp gives some contacts (`@lid`) back to their numbers. The messages themselves are read
from the decrypted database, where the text is as it was written and the forwarded mark is kept.
"""

import json
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from weclone.utils.log import logger

KEY = re.compile(r"[0-9a-f]{64}")
# message_type values of msgstore.db's message table, as wtsexporter reads them. A message of another type is a text
# message when it has text and is left out when it has none.
SYSTEM_TYPES = {7}
DELETED_TYPE = 15
MEDIA_TYPES = {
    1: "图片",
    2: "语音",
    3: "视频",
    5: "位置",
    9: "文件",
    13: "动画表情",
    16: "位置",
    20: "动画表情",
}
ONE_TO_ONE = ("@s.whatsapp.net", "@lid")
GROUP = "@g.us"
# Generous for listing the chats of a large backup, to end a run that hangs.
LIST_TIMEOUT = 30 * 60


class KeyWrong(ValueError):
    """The key opens no backup: a wrong one, or a backup encrypted with a password or passkey instead."""


@dataclass
class Row:
    id: str
    from_me: bool
    time: datetime
    type_name: str
    text: str
    forwarded: bool


@dataclass
class Backup:
    owner: str  # the owner's WhatsApp name, or "" when the backup has none
    chats: dict[
        str, list[Row]
    ]  # by the chat's WhatsApp id: the other side's number@s.whatsapp.net, or an @lid id
    groups: int


def normalize_key(text: str) -> str | None:
    """The key as WhatsApp shows it, in groups of four, with or without spaces: 64 hex digits, or None."""
    key = re.sub(r"[\s-]", "", text).lower()
    return key if KEY.fullmatch(key) else None


def decrypt(path: Path, key: str, database: Path) -> None:
    # Imported here, so a missing wtsexporter fails a backup only, not everything that imports this package.
    try:
        from Whatsapp_Chat_Exporter.android_crypt import Crypt, DbType, DecryptionError, decrypt_backup
    except ImportError as exc:
        raise RuntimeError("wtsexporter (whatsapp-chat-exporter[crypt15]) is not installed") from exc
    try:
        # As wtsexporter's own command line passes it: as bytes, whatever its type hint says.
        key_bytes: Any = bytes.fromhex(key)
        decrypt_backup(path.read_bytes(), key_bytes, str(database), Crypt.CRYPT15, db_type=DbType.MESSAGE)
    except (DecryptionError, ValueError) as exc:
        raise KeyWrong(str(exc)) from exc


def list_chats(database: Path, directory: Path) -> dict[str, list[int]]:
    """The message ids of each chat, by the chat's WhatsApp id, as wtsexporter finds them."""
    output = directory / "json"
    command = [sys.executable, "-m", "Whatsapp_Chat_Exporter", "-a", "-d", str(database)]
    command += ["-w", str(directory / "wa.db"), "-m", str(directory / "media"), "-o", str(directory / "html")]
    command += ["-j", str(output), "--per-chat", "--no-html"]
    try:
        done = subprocess.run(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=LIST_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"wtsexporter did not finish reading the WhatsApp backup in {LIST_TIMEOUT} s"
        ) from exc
    if done.returncode != 0:
        logger.error(done.stdout[-4000:] + done.stderr[-4000:])
        raise RuntimeError(f"wtsexporter could not read the WhatsApp backup (exit {done.returncode})")
    chats: dict[str, list[int]] = {}
    for file in sorted(output.glob("*.json")):
        for jid, chat in json.loads(file.read_text(encoding="utf-8")).items():
            chats.setdefault(jid, []).extend(int(message_id) for message_id in chat.get("messages", {}))
    return chats


def _rows(connection: sqlite3.Connection, ids: list[int], forwarded: set[int]) -> list[Row]:
    found = []
    # Within SQLite's oldest limit on bound values.
    for start in range(0, len(ids), 900):
        part = ids[start : start + 900]
        found += connection.execute(
            "SELECT _id, key_id, from_me, timestamp, message_type, text_data FROM message "
            f"WHERE _id IN ({','.join('?' * len(part))})",
            part,
        ).fetchall()
    rows = []
    for row_id, key_id, from_me, timestamp, message_type, text in sorted(
        found, key=lambda row: (row[3], row[0])
    ):
        if message_type is None or message_type in SYSTEM_TYPES or not timestamp:
            continue
        text = (text or "").strip()
        base = {
            "from_me": bool(from_me),
            "time": datetime.fromtimestamp(timestamp / 1000),
            "forwarded": row_id in forwarded,
        }
        message_id = str(key_id or row_id)
        if message_type == DELETED_TYPE:
            rows.append(Row(message_id, type_name="消息撤回", text="消息撤回", **base))
        elif message_type in MEDIA_TYPES:
            kind = MEDIA_TYPES[message_type]
            rows.append(Row(message_id, type_name=kind, text=kind, **base))
            # A media message's text is its caption.
            if text:
                rows.append(Row(message_id + "-caption", type_name="文本", text=text, **base))
        elif text:
            rows.append(Row(message_id, type_name="文本", text=text, **base))
    return rows


def read(path: Path, key: str, directory: Path) -> Backup:
    """The one-to-one chats of a backup, decrypted and read in `directory`."""
    database = directory / "msgstore.db"
    decrypt(path, key, database)
    chats = list_chats(database, directory)
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        owner = connection.execute("SELECT value FROM props WHERE key = 'user_push_name'").fetchone()
        try:
            forwarded = {row[0] for row in connection.execute("SELECT message_row_id FROM message_forwarded")}
        except sqlite3.OperationalError:
            forwarded = set()
        result = Backup(owner[0] if owner and owner[0] else "", {}, 0)
        for jid, ids in chats.items():
            if jid.endswith(GROUP):
                result.groups += 1
            elif jid.endswith(ONE_TO_ONE):
                result.chats[jid] = _rows(connection, ids, forwarded)
    return result
