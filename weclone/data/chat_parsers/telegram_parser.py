"""Telegram Desktop's JSON exports (result.json) as chats: written as CSV under csv_folder for make-dataset
(process_telegram_dataset), or read as a source of build-profile (read), which writes them as chat folders.

An export holds one chat, exported from the chat, or every chat of the account, exported from the settings with the
account's own id in it. Of the account's export only the one-to-one chats are kept, and of any export only the chats
the owner wrote text in. When no account export names the owner, the owner is the one sender every exported chat
shares, the other side of a one-to-one chat (whose id is the chat's) aside.

A source names each sender by account id, which stays when they rename themselves, so the contact does too; the
other side's name is the remark of a one-to-one chat. make-dataset keeps the names it has always used.
"""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Dict, List

from pandas import Timestamp

from weclone.data import chat_csv
from weclone.data.chat_csv import Chat, Imported
from weclone.data.models import ChatMessage
from weclone.data.privacy import chat_allowed
from weclone.utils import secure_storage
from weclone.utils.config_models import DataModality, MakeDatasetArgs
from weclone.utils.log import logger

SOURCE_NAME = "result.json"
CSV_NAME = "telegram.csv"
PERSONAL = "personal_chat"
# What an export lists besides chats with others: saved messages, Telegram's replies and its login codes.
NOT_CHATS = {"saved_messages", "replies", "verification_codes"}


@dataclass
class ParsedTelegramChat:
    """A Telegram export read into messages, with the CSV folder it would be written to."""

    csv_folder_path: str
    source_folder: str
    messages: list[ChatMessage]


class OwnerUnknown(ValueError):
    """The exports do not tell which sender is the owner: one of `names` is, the most frequent first."""

    def __init__(self, names: list[str]):
        super().__init__("Which sender in the Telegram exports is you is not clear")
        self.names = names


class TelegramChatParser:
    """Telegram chat parser that converts JSON format to data conforming to ChatMessage structure"""

    def __init__(self, my_user_id: str | None, include_type=(), *, talker_ids: bool = False):
        """`talker_ids`: name each sender by account id rather than by name, falling back to the name."""
        self.my_user_id = my_user_id
        self.include_type = include_type
        self.talker_ids = talker_ids
        self.message_counter = 0

        self.type_mapping = {
            "text": "text",
            "photo": "image",
            "video_file": "video",
            "animation": "video",
            "voice_message": "voice",
            "audio_file": "file",
            "sticker": "sticker",
            "file": "file",
            "location": "location",
            "poll": "(share) card link",
            "contact_information": "(share) card link",
        }

    def get_message_type_and_content(self, message: Dict) -> tuple[str, str, str, bool]:
        """
        Determine type_name, msg content, src and whether it's a forwarded message based on Telegram message content

        Returns
        -------
        tuple[str, str, str, bool]
            (type_name, msg_content, src_path, is_forward)
        """
        msg_content = ""
        src_path = ""
        msg_type = "text"
        is_forward = "forwarded_from" in message

        if "text" in message:
            msg_content = self.extract_text_content(message["text"])

        if "media_type" in message:
            media_type = message["media_type"]
            msg_type = media_type

            if media_type == "photo":
                src_path = message.get("photo", "")
            elif media_type in ["video_file", "animation"]:
                src_path = message.get("file", "")
            elif media_type == "voice_message":
                src_path = message.get("file", "")
            elif media_type == "audio_file":
                src_path = message.get("file", "")
            elif media_type == "sticker":
                src_path = message.get("file", "")
                # Only set sticker emoji as msg_content if STICKER is in include_type
                if DataModality.STICKER in self.include_type and not msg_content.strip():
                    msg_content = message.get("sticker_emoji", "")
            else:
                src_path = message.get("file", "")

        elif "photo" in message:
            msg_type = "photo"
            src_path = message["photo"]

        elif "file" in message:
            msg_type = "file"
            src_path = message["file"]
            if not msg_content.strip():
                msg_content = message.get("file_name", "")

        elif "location_information" in message:
            msg_type = "location"
            loc = message["location_information"]
            src_path = f"lat:{loc.get('latitude', 0)},lng:{loc.get('longitude', 0)}"
            if not msg_content.strip():
                msg_content = message.get("place_name", "") + message.get("address", "")

        # A kind of media this mapping does not know is kept as a file.
        type_name = self.type_mapping.get(msg_type, "file")

        return type_name, msg_content.strip(), src_path, is_forward

    def extract_text_content(self, text_field) -> str:
        content = ""
        if isinstance(text_field, str):
            content = text_field
        elif isinstance(text_field, list):
            for item in text_field:
                if isinstance(item, str):
                    content += item
                elif isinstance(item, dict) and "text" in item:
                    content += item["text"]

        return content.replace('\\"', "")

    def determine_sender_type(self, from_id: str) -> int:
        return 1 if from_id == self.my_user_id else 0

    def process_message(self, message: Dict) -> List[ChatMessage]:
        """
        Process a single message, may return multiple messages (original message + extracted text message)
        """
        if message.get("type") != "message":
            return []

        msg_id = message.get("id", 0)
        # A deleted account sends as null.
        sender_name = message.get("from") or ""
        from_id = message.get("from_id", "")
        date = message.get("date", "")
        talker = (from_id or sender_name) if self.talker_ids else sender_name

        type_name, msg_content, src_path, is_forward = self.get_message_type_and_content(message)

        try:
            dt = datetime.fromisoformat(date.replace("T", " ").replace("Z", ""))
            create_time = Timestamp(dt)
        except Exception as e:
            # A message without its time cannot be placed among the others.
            logger.warning(f"Time format conversion failed: {date}, error: {e}")
            return []

        is_sender = self.determine_sender_type(from_id)
        self.message_counter += 1

        result_messages = []
        # Save messages with content or media files
        if msg_content.strip() or src_path.strip():
            original_msg = ChatMessage(
                id=self.message_counter,  # Use global counter as sequential ID
                MsgSvrID=msg_id,  # Telegram message ID
                type_name=type_name,
                is_sender=is_sender,  # 0: other party 1: myself
                talker=talker,
                msg=msg_content.replace("\n", " ").strip() if msg_content.strip() else f"{type_name}",
                src=src_path,
                CreateTime=create_time,
                is_forward=is_forward,
            )
            result_messages.append(original_msg)

        # If it's a non-pure text message but contains text field, create additional text message
        if type_name not in ["text"] and "text" in message:
            text_content = self.extract_text_content(message["text"])
            if text_content.strip():
                self.message_counter += 1
                text_msg = ChatMessage(
                    id=self.message_counter,
                    MsgSvrID=msg_id,
                    type_name="text",
                    is_sender=is_sender,
                    talker=talker,
                    msg=text_content.replace("\n", " ").strip(),
                    src="",
                    CreateTime=create_time,
                    is_forward=is_forward,
                )
                result_messages.append(text_msg)

        return result_messages

    def process_chat(self, jdata: Dict) -> List[ChatMessage]:
        """
        Process chat data

        Parameters
        ----------
        jdata : Dict
            Telegram chat JSON object

        Returns
        -------
        List[ChatMessage]
            List of ChatMessage objects
        """
        chat_name = jdata.get("name", "Unknown Chat")
        messages = jdata.get("messages", [])

        chat_messages = []
        for message in messages:
            chat_msgs = self.process_message(message)
            chat_messages.extend(chat_msgs)

        for msg in chat_messages:
            msg.room_name = chat_name

        logger.info(f"Chat parsing completed, {len(chat_messages)} messages in total")
        return chat_messages

    def to_csv(self, chat_messages: List[ChatMessage], output_file: str):
        """
        Save ChatMessage list to CSV file

        Parameters
        ----------
        chat_messages : List[ChatMessage]
            List of ChatMessage objects
        output_file : str
            Output CSV file path
        """
        if not chat_messages:
            logger.warning("No messages to save")
            return

        fieldnames = [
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

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        csvfile = StringIO(newline="")
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for msg in chat_messages:
            writer.writerow(
                {
                    "id": msg.id,
                    "MsgSvrID": msg.MsgSvrID,
                    "type_name": msg.type_name,
                    "is_sender": msg.is_sender,
                    "talker": msg.talker,
                    "room_name": msg.room_name,
                    "msg": msg.msg,
                    "src": msg.src,
                    "CreateTime": msg.CreateTime,
                    "is_forward": msg.is_forward,
                }
            )
        output_file = str(secure_storage.write_text(output_file, csvfile.getvalue()))

        logger.info(f"CSV file saved: {output_file}")

    def copy_received_images(
        self, chat_messages: List[ChatMessage], base_path: str = "", target_dir: str = "dataset/media/images"
    ):
        """
        Copy all images with is_sender=0 to specified directory
        """
        os.makedirs(target_dir, exist_ok=True)

        copied_count = 0
        skipped_count = 0

        for msg in chat_messages:
            if msg.is_sender == 0 and msg.type_name == "image" and msg.src:
                if base_path:
                    full_src_path = os.path.join(base_path, msg.src)
                else:
                    full_src_path = msg.src

                normalized_src = full_src_path.replace("\\", "/")
                if not os.path.exists(normalized_src):
                    logger.warning(f"Source file does not exist: {normalized_src}")
                    skipped_count += 1
                    continue

                filename = os.path.basename(normalized_src)

                target_path = os.path.join(target_dir, filename)

                imported_path = secure_storage.import_file(normalized_src)
                secure_storage.write_bytes(target_path, secure_storage.read_bytes(imported_path))
                copied_count += 1

        logger.info(f"Image copying completed: successful {copied_count}, skipped {skipped_count}")


def parse_telegram_dataset(config: MakeDatasetArgs) -> list[ParsedTelegramChat]:
    """
    Read the Telegram exports under dataset/telegram into messages, without writing anything.

    Parameters
    ----------
    config : MakeDatasetArgs
        Dataset configuration, contains telegram_args.my_id for determining sender
    """
    telegram_dir = "dataset/telegram"
    csv_output_dir = getattr(config, "csv_folder", "dataset/csv")

    if not os.path.exists(telegram_dir):
        logger.error(f"Telegram data directory does not exist: {telegram_dir}")
        return []

    if not config.telegram_args or not config.telegram_args.my_id:
        logger.error("Telegram configuration missing, cannot process Telegram dataset")
        sys.exit(1)

    parsed_chats: list[ParsedTelegramChat] = []
    for folder_name in os.listdir(telegram_dir):
        folder_path = os.path.join(telegram_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        json_path = os.path.join(folder_path, "result.json")

        imported_path = secure_storage.import_file(json_path)
        jdata = secure_storage.read_json(imported_path)

        chat_name = jdata.get("name", "unknown")
        chat_type = jdata.get("type", "unknown")
        chat_id = jdata.get("id", "unknown")

        safe_name = "".join(c for c in str(chat_name) if c.isalnum() or c in "._-")
        safe_type = "".join(c for c in str(chat_type) if c.isalnum() or c in "._-")
        safe_id = "".join(c for c in str(chat_id) if c.isalnum() or c in "._-")

        if secure_storage.is_encrypted_mode():
            # Stable opaque IDs avoid disclosing contact names in directory listings.
            folder_id = hashlib.sha256(os.path.abspath(folder_path).encode("utf-8")).hexdigest()[:24]
            csv_folder_name = f"telegram_{folder_id}"
        else:
            csv_folder_name = f"{safe_name}-{safe_type}-{safe_id}"
        csv_folder_path = os.path.join(csv_output_dir, csv_folder_name)

        parser = TelegramChatParser(config.telegram_args.my_id, config.include_type)
        messages = parser.process_chat(jdata)

        if messages:
            parsed_chats.append(ParsedTelegramChat(csv_folder_path, folder_path, messages))
        else:
            logger.warning(f"Folder '{folder_name}' has no valid messages")

    return parsed_chats


def _load_consent(config: MakeDatasetArgs) -> set[str] | None:
    """Load allowed chat names from the consent manifest, or None when no manifest."""
    consent_file = getattr(getattr(config, "privacy_args", None), "consent_file", None)
    if not consent_file:
        return None
    from weclone.data.privacy import load_consent

    return load_consent(consent_file)


def process_telegram_dataset(
    config: MakeDatasetArgs, *, preview: bool = False, parsed_chats: list[ParsedTelegramChat] | None = None
) -> list[str]:
    """
    Process Telegram dataset, traverse all folders under dataset/telegram
    Create corresponding folders for each telegram folder under dataset/csv.

    In preview mode the exports are read but nothing is written, so the consent gate can run before any dataset
    or media files are created.

    Parameters
    ----------
    config : MakeDatasetArgs
        Dataset configuration, contains telegram_args.my_id for determining sender
    preview : bool
        Read the exports only, without writing CSV files or copying media
    parsed_chats : list[ParsedTelegramChat] | None
        Pre-parsed Telegram chats. If provided, skip re-parsing the dataset.
    """
    if parsed_chats is None:
        parsed_chats = parse_telegram_dataset(config)
    if preview:
        return []

    allowed = _load_consent(config)
    if allowed is not None:
        parsed_chats = [
            chat for chat in parsed_chats if chat_allowed(os.path.basename(chat.csv_folder_path), allowed)
        ]

    parser = TelegramChatParser(config.telegram_args.my_id, config.include_type)
    generated_csv_files: list[str] = []
    for chat in parsed_chats:
        csv_folder_name = os.path.basename(chat.csv_folder_path)
        csv_file_path = os.path.join(chat.csv_folder_path, f"{csv_folder_name}.csv")
        parser.to_csv(chat.messages, csv_file_path)
        generated_csv_files.append(csv_file_path)
        parser.copy_received_images(chat.messages, chat.source_folder)

    return generated_csv_files


def is_source(name: str) -> bool:
    """Whether a file of this name is read here: an export's result.json."""
    return Path(name).name.lower() == SOURCE_NAME


def _senders(chat: dict) -> Counter:
    """How many messages each sender id wrote in a chat."""
    return Counter(
        message["from_id"]
        for message in chat.get("messages", [])
        if message.get("type") == "message" and message.get("from_id")
    )


def _partner(chat: dict) -> str | None:
    """The other side's sender id of a one-to-one chat, whose id is theirs."""
    return f"user{chat.get('id')}" if chat.get("type") == PERSONAL else None


def _owner(chats: list[dict], answer: str | None, known: set[str]) -> str | None:
    """The owner's sender id in chats exported one by one: the one named in `answer`, else the one account export's
    owner, else the one sender every chat shares besides its other side. None when no chat has such a sender."""
    labels: dict[str, str] = {}
    counts: Counter = Counter()
    shared: set[str] | None = None
    names: dict[str, Counter] = {}
    for chat in chats:
        senders = _senders(chat)
        senders.pop(_partner(chat), None)
        if not senders:
            continue
        shared = set(senders) if shared is None else shared & set(senders)
        counts.update(senders)
        for message in chat["messages"]:
            if message.get("from_id") in senders:
                names.setdefault(message["from_id"], Counter())[
                    message.get("from") or message["from_id"]
                ] += 1
    taken = Counter(name.most_common(1)[0][0] for name in names.values())
    for sender, name in names.items():
        label = name.most_common(1)[0][0]
        # Two senders of one name are told apart by their ids.
        labels[sender] = label if taken[label] == 1 else f"{label} ({sender})"
    ordered = [labels[sender] for sender, _ in counts.most_common()]
    if answer is not None:
        found = [sender for sender, label in labels.items() if label == answer]
        if not found:
            raise OwnerUnknown(ordered)
        return found[0]
    if len(known) == 1:
        return next(iter(known))
    if shared is None:
        return None
    if len(shared) == 1:
        return next(iter(shared))
    raise OwnerUnknown(ordered)


def _spoke(messages: list[ChatMessage]) -> bool:
    return any(
        message.is_sender and message.type_name == "text" and message.msg.strip() for message in messages
    )


def read(files: list[tuple[str, Path]], *, owner: str | None = None) -> Imported:
    """The chats of Telegram exports given as (name as given, plaintext path of a result.json). `owner` is the
    owner's name as OwnerUnknown lists it, when the exports don't tell it themselves."""
    # (owner id or None, chat) of every chat to read; chats exported one by one wait for their owner.
    found: list[tuple[str | None, dict]] = []
    alone: list[dict] = []
    known: set[str] = set()
    skipped = 0
    for name, path in files:
        try:
            data = json.loads(path.read_bytes())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"{name} is not a Telegram export") from exc
        if isinstance(data, dict) and isinstance(data.get("chats"), dict):
            user = (data.get("personal_information") or {}).get("user_id")
            me = f"user{user}" if user else None
            if me:
                known.add(me)
            for chat in data["chats"].get("list", []):
                if chat.get("type") in NOT_CHATS:
                    continue
                if chat.get("type") != PERSONAL:
                    skipped += 1
                elif me:
                    found.append((me, chat))
                else:
                    alone.append(chat)
        elif isinstance(data, dict) and isinstance(data.get("messages"), list):
            if data.get("type") not in NOT_CHATS:
                alone.append(data)
        else:
            raise ValueError(f"{name} is not a Telegram export")
    if alone:
        me = _owner(alone, owner, known)
        found += [(me, chat) for chat in alone]
    # A chat exported more than once is read once, its messages joined by id.
    chats: dict[str, Chat] = {}
    for me, chat in found:
        key = str(chat.get("id"))
        name = chat.get("name") or f"Telegram {chat.get('id')}"
        messages = TelegramChatParser(me, talker_ids=True).process_chat(chat)
        for message in messages:
            message.room_name = name
        if key not in chats:
            # The other side of a one-to-one chat, named as the owner's Telegram shows them.
            partner = _partner(chat)
            remark = (chat.get("name") or "") if partner else ""
            chats[key] = Chat(name, messages, partner or "", remark)
            continue
        known_ids = {message.MsgSvrID for message in chats[key].messages}
        chats[key].messages += [message for message in messages if message.MsgSvrID not in known_ids]
        chats[key].messages.sort(key=lambda message: message.CreateTime)
    kept: dict[str, Chat] = {}
    for key, chat in chats.items():
        if not _spoke(chat.messages):
            skipped += 1
            continue
        # Two chats of one name are told apart by their ids.
        if chat_csv.folder_name(chat.name) in kept:
            chat.name = f"{chat.name} ({key})"
            for message in chat.messages:
                message.room_name = chat.name
        kept[chat_csv.folder_name(chat.name)] = chat
    return Imported(list(kept.values()), skipped)
