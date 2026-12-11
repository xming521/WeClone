"""Chats in the generic CSV format: one folder per chat, holding CSV chunks and an optional users.json.

make-dataset reads them under csv_folder and build-profile's chat snapshot under each source (weclone/data/sources.py),
both through here, so they see the same files and the same chat partner. Chats read from another app's files
(chat_parsers) are written here as such folders.
"""

import csv
import io
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import pandas as pd

from weclone.data.models import ChatMessage
from weclone.utils import secure_storage
from weclone.utils.log import logger

CHUNK_START = re.compile(r"_(\d+)_\d+\.csv$")
USERS_FILE = "users.json"
TEXT_TYPES = frozenset({"文本", "text"})
# The fewest text messages a chat must share with another, sent at the same times, to be taken for it. One proves
# nothing: a "hi" is in many chats, and any one message has some time offset to another. Two whose offsets agree are
# rarely a coincidence.
SAME_CHAT_MIN = 2
# A text message as chats are compared by it: whether the owner sent it, its text and its time.
Text = tuple[int, str, pd.Timestamp]
FIELDS = [
    "id",
    "MsgSvrID",
    "type_name",
    "is_sender",
    "talker",
    "room_name",
    "msg",
    "src",
    "CreateTime",
    "is_forward",
]


@dataclass
class Chat:
    """A chat read from another app's files, before it is written as a chat folder."""

    name: str
    messages: list[ChatMessage] = field(default_factory=list)
    talker: str = ""  # the other side's talker, which `remark` names
    remark: str = ""


@dataclass
class Imported:
    chats: list[Chat]
    skipped: int  # chats left out: those the owner wrote no text in, and those an app's full backup has of other kinds


def folder_name(name: str) -> str:
    """A chat's name as a folder name, with what file systems refuse replaced."""
    return re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", name).strip(" .") or "chat"


def write_chats(chats: list[Chat], folder: Path, csv_name: str) -> list[Path]:
    """Writes each chat into a folder of its name under `folder`, its messages in `csv_name`, and returns the chats'
    folders."""
    written = []
    for chat in chats:
        target = Path(folder) / folder_name(chat.name)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=FIELDS)
        writer.writeheader()
        for index, message in enumerate(chat.messages, start=1):
            writer.writerow(
                {
                    "id": index,
                    "MsgSvrID": message.MsgSvrID,
                    "type_name": message.type_name,
                    "is_sender": message.is_sender,
                    "talker": message.talker,
                    "room_name": message.room_name,
                    "msg": message.msg,
                    "src": message.src,
                    "CreateTime": message.CreateTime.strftime("%Y-%m-%d %H:%M:%S"),
                    "is_forward": message.is_forward,
                }
            )
        secure_storage.write_text(target / csv_name, buffer.getvalue())
        if chat.remark:
            secure_storage.write_json(target / USERS_FILE, {chat.talker: {"remark": chat.remark}})
        written.append(target)
    return written


def is_chat_file(name: str) -> bool:
    """Whether a chat folder's file of this name is read here: its CSV chunks and users.json."""
    name = secure_storage.logical_path(name).name
    return name == USERS_FILE or name.endswith(".csv")


def _chunk_start(path: str | Path) -> int:
    match = CHUNK_START.search(secure_storage.logical_path(path).name)
    return int(match.group(1)) if match else 0


def list_csv_files(csv_folder: str | Path, parsed_files: list[str] | None = None) -> list[str]:
    """CSV chunks of every chat folder (or the given parsed files), sorted by the starting sequence number in the name."""
    csv_files = list(parsed_files) if parsed_files is not None else []
    if parsed_files is None:
        for chat_folder in os.listdir(csv_folder):
            chat_folder_path = os.path.join(csv_folder, chat_folder)
            if not os.path.isdir(chat_folder_path):
                continue
            csv_files.extend(str(path) for path in secure_storage.iter_files(chat_folder_path, "*.csv"))
    return sorted(csv_files, key=_chunk_start)


def read_csv(file_path: str | Path) -> pd.DataFrame:
    imported_path = secure_storage.import_file(file_path)
    return pd.read_csv(
        BytesIO(secure_storage.read_bytes(imported_path)),
        encoding="utf-8",
        dtype={"msg": str, "src": str},
        escapechar=None,
        keep_default_na=False,
    )


def read_chat(folder: str | Path) -> pd.DataFrame:
    """Every CSV chunk of a chat folder as one table, in the order of their starting sequence numbers."""
    files = sorted(secure_storage.iter_files(folder, "*.csv"), key=_chunk_start)
    return pd.concat([read_csv(path) for path in files], ignore_index=True)


def load_users_data(folder_path: str | Path) -> dict:
    users_json_path = os.path.join(folder_path, USERS_FILE)
    if not secure_storage.file_exists(users_json_path):
        return {}
    try:
        imported_path = secure_storage.import_file(users_json_path)
        data = secure_storage.read_json(imported_path)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.warning(f"Failed to load users.json from {folder_path}: {e}")
        return {}


def find_partner_talker(folder_name: str, df: pd.DataFrame) -> str:
    """The non-self talker of a chat folder: the folder name if it received messages, else the only talker it
    received from, else the folder name."""
    received_talkers = []
    if "is_sender" in df.columns and "talker" in df.columns:
        is_received = df["is_sender"].astype(str) == "0"
        received_talkers = [
            str(talker).strip()
            for talker in df.loc[is_received, "talker"].dropna().astype(str).unique()
            if str(talker).strip()
        ]
    if folder_name not in received_talkers and len(received_talkers) == 1:
        return received_talkers[0]
    return folder_name


def message_texts(messages: Iterable[ChatMessage]) -> list[Text]:
    return [
        (int(message.is_sender), message.msg, pd.Timestamp(message.CreateTime))
        for message in messages
        if message.type_name.lower() in TEXT_TYPES
    ]


def frame_texts(rows: pd.DataFrame) -> list[Text]:
    """The text messages of a chat's CSV rows."""
    texts = rows[rows["type_name"].astype(str).str.lower().isin(TEXT_TYPES)]
    return list(
        zip(texts["is_sender"].astype(int), texts["msg"].astype(str), pd.to_datetime(texts["CreateTime"]))
    )


def shared(texts: list[Text], other: list[Text]) -> tuple[int, pd.Timedelta]:
    """How many of these text messages the other chat has at the same times, give or take one offset in whole
    minutes, and that offset, which added to their times gives the other chat's. Two copies of a chat can be off by
    whole hours: a WhatsApp backup's times are in the computer's time zone, an export's in the phone's."""
    times = defaultdict(set)
    for sender, text, time in other:
        times[(sender, text)].add(time.floor("min"))
    offsets: Counter = Counter()
    for sender, text, time in texts:
        minute = time.floor("min")
        offsets.update({other_time - minute for other_time in times[(sender, text)]})
    if not offsets:
        return 0, pd.Timedelta(0)
    offset, count = offsets.most_common(1)[0]
    return count, offset


def same_chat(texts: list[Text], chats: dict[Hashable, list[Text]]) -> tuple[Hashable, pd.Timedelta] | None:
    """Of these chats, the one holding at least half of these text messages at the same times, and at least
    SAME_CHAT_MIN of them, with the offset of its times to theirs. The first one wins a tie."""
    best, found = None, (0, pd.Timedelta(0))
    for key, other in chats.items():
        counted = shared(texts, other)
        if best is None or counted[0] > found[0]:
            best, found = key, counted
    if best is None or found[0] < SAME_CHAT_MIN or found[0] * 2 < len(texts):
        return None
    return best, found[1]
