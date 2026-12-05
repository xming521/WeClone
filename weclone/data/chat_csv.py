"""Chat exports under csv_folder: one folder per chat, holding CSV chunks and an optional users.json.

make-dataset and build-profile's chat snapshot both read chats through here, so they see the same files and the same
chat partner. Chats read from another app's files (chat_parsers) are written here as such folders.
"""

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import pandas as pd

from weclone.data.models import ChatMessage
from weclone.utils import secure_storage
from weclone.utils.log import logger

CHUNK_START = re.compile(r"_(\d+)_\d+\.csv$")
USERS_FILE = "users.json"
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


def list_csv_files(csv_folder: str | Path, parsed_files: list[str] | None = None) -> list[str]:
    """CSV chunks of every chat folder (or the given parsed files), sorted by the starting sequence number in the name."""
    csv_files = list(parsed_files) if parsed_files is not None else []
    if parsed_files is None:
        for chat_folder in os.listdir(csv_folder):
            chat_folder_path = os.path.join(csv_folder, chat_folder)
            if not os.path.isdir(chat_folder_path):
                continue
            csv_files.extend(str(path) for path in secure_storage.iter_files(chat_folder_path, "*.csv"))

    def start(path: str) -> int:
        match = CHUNK_START.search(secure_storage.logical_path(path).name)
        return int(match.group(1)) if match else 0

    return sorted(csv_files, key=start)


def read_csv(file_path: str | Path) -> pd.DataFrame:
    imported_path = secure_storage.import_file(file_path)
    return pd.read_csv(
        BytesIO(secure_storage.read_bytes(imported_path)),
        encoding="utf-8",
        dtype={"msg": str, "src": str},
        escapechar=None,
        keep_default_na=False,
    )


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
