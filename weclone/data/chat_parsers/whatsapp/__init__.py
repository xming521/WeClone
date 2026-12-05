"""WhatsApp chats turned into chats in the generic CSV format (weclone/data/chat_csv.py): a folder per chat, named
after the other side, from chats exported on the phone (export.py) or from an Android backup (backup.py).

Only chats the owner wrote text in are kept, and of a backup only the one-to-one chats; a chat exported by hand is
kept whatever kind it is. A backup names a contact only by number: the address book (vcard.py) gives the name,
written as the contact's remark in users.json. When a chat comes both ways, the backup's copy is the one kept, under
the name the export gives it when the address book gives none. The two copies are known by their names, or by the
export's text messages, most of which the backup's copy holds at the same times.
"""

import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from pandas import Timestamp

from weclone.data.chat_csv import Chat, Imported, folder_name
from weclone.data.chat_parsers.whatsapp import backup, export, vcard
from weclone.data.models import ChatMessage
from weclone.utils import secure_storage

SUFFIXES = (".txt", ".crypt15", ".vcf")
CSV_NAME = "whatsapp.csv"
# For the owner's messages in a backup that carries no WhatsApp name.
OWNER_FALLBACK = "me"
# The fewest text messages an export must share with a backup's chat, sent at the same times, to be taken for it.
# One proves nothing: a "hi" is in many chats, and any one message has some time offset to another. Two whose
# offsets agree are rarely a coincidence.
SAME_CHAT_MIN = 2

KeyWrong = backup.KeyWrong


class KeyMissing(ValueError):
    """A backup came without its 64-digit key."""


class OwnerUnknown(ValueError):
    """The exports do not tell which name is the owner's: one of `names` is, the most frequent first."""

    def __init__(self, names: list[str]):
        super().__init__("Which name in the WhatsApp exports is yours is not clear")
        self.names = names


def is_source(name: str) -> bool:
    """Whether a file of this name is read here: an export's text, a backup, or an address book."""
    return name.lower().endswith(SUFFIXES)


def chat_name(name: str) -> str:
    """A contact's name as a chat is named: a number WhatsApp shows formatted (`+44 20 7946 0958`) as its digits,
    the way a backup names it, so both copies of a chat have one name."""
    if re.fullmatch(r"\+[\d\s().-]+", name):
        return "+" + re.sub(r"\D", "", name)
    return name


def _text(data: bytes) -> str:
    return data.decode("utf-8-sig", errors="replace")


def _gather(files: list[tuple[str, Path]]) -> tuple[list[tuple[str, str]], list[Path], list[str]]:
    """Export texts by name, backups and address books among (name, path) files; a zip is read as the folder it
    would unpack to."""
    texts, backups, cards = [], [], []
    for name, path in files:
        lower = name.lower()
        if lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(path) as archive:
                    for info in archive.infolist():
                        member = info.filename.lower()
                        if member.endswith(".txt"):
                            texts.append(
                                (f"{Path(name).with_suffix('')}/{info.filename}", _text(archive.read(info)))
                            )
                        elif member.endswith(".vcf"):
                            cards.append(_text(archive.read(info)))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"{name} is not a zip that can be opened") from exc
        elif lower.endswith(".txt"):
            texts.append((name, _text(path.read_bytes())))
        elif lower.endswith(".vcf"):
            cards.append(_text(path.read_bytes()))
        elif lower.endswith(".crypt15"):
            backups.append(path)
    return texts, backups, cards


def _spoke(messages: list[ChatMessage]) -> bool:
    return any(message.is_sender and message.type_name == "文本" for message in messages)


def _add(chats: dict[str, Chat], chat: Chat) -> None:
    """Adds a chat, merged into one of the same name without the messages that one has."""
    key = folder_name(chat.name)
    if key not in chats:
        chats[key] = chat
        return
    known = {message.MsgSvrID for message in chats[key].messages}
    chats[key].messages += [message for message in chat.messages if message.MsgSvrID not in known]
    chats[key].messages.sort(key=lambda message: message.CreateTime)


def _shared(texts: list[ChatMessage], chat: Chat) -> int:
    """How many of these text messages the chat has at the same times, give or take one offset in whole minutes: a
    backup's times are in this computer's time zone, an export's in the phone's."""
    times = defaultdict(set)
    for message in chat.messages:
        if message.type_name == "文本":
            times[(message.is_sender, message.msg)].add(message.CreateTime.floor("min"))
    offsets: Counter = Counter()
    for message in texts:
        minute = message.CreateTime.floor("min")
        offsets.update({minute - time for time in times[(message.is_sender, message.msg)]})
    return max(offsets.values(), default=0)


def _same_chat(messages: list[ChatMessage], chats: dict[str, Chat], keys: set[str]) -> str | None:
    """Of the chats of `keys`, the one holding at least half of these text messages at the same times, and at least
    SAME_CHAT_MIN of them."""
    texts = [message for message in messages if message.type_name == "文本"]
    counts = {key: _shared(texts, chats[key]) for key in keys}
    best = max(counts, key=counts.__getitem__, default=None)
    if best is None or counts[best] < SAME_CHAT_MIN or counts[best] * 2 < len(texts):
        return None
    return best


def _rename(chats: dict[str, Chat], key: str, name: str, remark: str) -> str:
    """Names a chat after the contact as the owner's phone shows it, and returns the chat's new key."""
    chat = chats.pop(key)
    chat.name, chat.remark = name, remark
    for message in chat.messages:
        message.room_name = name
    _add(chats, chat)
    return folder_name(name)


def _backup_chats(paths: list[Path], key: str, book: dict[str, str], chats: dict[str, Chat]) -> int:
    skipped = 0
    owner = ""
    # Each chat's rows by their ids, the chats by their WhatsApp ids: a chat in two backups is one chat, and two
    # contacts the address book names alike are two.
    found_chats: dict[str, dict[str, backup.Row]] = {}
    with secure_storage.runtime_directory("weclone-whatsapp-") as directory:
        for index, path in enumerate(paths):
            work = directory / str(index)
            work.mkdir()
            found = backup.read(path, key, work)
            skipped += found.groups
            owner = owner or found.owner
            for jid, rows in found.chats.items():
                found_chats.setdefault(jid, {}).update((row.id, row) for row in rows)
    owner = owner or OWNER_FALLBACK
    for jid, rows_by_id in found_chats.items():
        talker = jid.split("@")[0]
        phone = jid.endswith("@s.whatsapp.net")
        remark = vcard.find(talker, book) if phone else ""
        number = f"+{talker}" if phone else talker
        name = remark or number
        if folder_name(name) in chats:
            name = f"{name} ({number})"
        messages = [
            ChatMessage(
                id=0,
                MsgSvrID=row.id,
                type_name=row.type_name,
                is_sender=int(row.from_me),
                talker=owner if row.from_me else talker,
                msg=row.text,
                src="",
                CreateTime=Timestamp(row.time),
                room_name=name,
                is_forward=row.forwarded,
            )
            for row in sorted(rows_by_id.values(), key=lambda row: row.time)
        ]
        if _spoke(messages):
            chats[folder_name(name)] = Chat(name, messages, talker, remark)
        else:
            skipped += 1
    return skipped


def _export_owner(exports: list[export.Export], owner: str | None) -> str:
    me = export.clean_name(owner) if owner else export.find_owner(exports)
    senders = export.all_senders(exports)
    if me is None or me not in senders:
        raise OwnerUnknown(senders)
    return me


def _export_chats(exports: list[export.Export], me: str, chats: dict[str, Chat]) -> int:
    from_backup = set(chats)
    skipped = 0
    for item in exports:
        others = [sender for sender in item.senders() if sender != me]
        name = chat_name(others[0]) if len(others) == 1 else export.title(item, exports)
        seen: Counter = Counter()
        messages = []
        for message in item.messages:
            message_id = export.message_id(message, seen)
            for index, (type_name, text, src) in enumerate(export.classify(message.text)):
                messages.append(
                    ChatMessage(
                        id=0,
                        MsgSvrID=message_id if index == 0 else f"{message_id}-{index}",
                        type_name=type_name,
                        is_sender=int(message.sender == me),
                        talker=message.sender,
                        msg=text,
                        src=src,
                        CreateTime=Timestamp(message.time),
                        room_name=name,
                    )
                )
        # The name the owner's phone shows, which a CSV chat keeps as the contact's remark.
        partner = others[0] if len(others) == 1 else ""
        # A chat the backup has is counted there, kept or left out.
        if folder_name(name) in from_backup:
            continue
        if not _spoke(messages):
            skipped += 1
        elif (same := _same_chat(messages, chats, from_backup)) is None:
            _add(chats, Chat(name, messages, partner, partner))
        elif partner and not chats[same].remark:
            from_backup.remove(same)
            from_backup.add(_rename(chats, same, name, partner))
    return skipped


def read(files: list[tuple[str, Path]], *, key: str | None = None, owner: str | None = None) -> Imported:
    """The chats of WhatsApp files given as (name as given, plaintext path); a name keeps the folders and zip it came
    in, which tell chats apart. `key` opens a backup; `owner` is the owner's name in the exports, when they don't
    tell it themselves."""
    texts, backups, cards = _gather(files)
    # Everything the user is asked comes before the backup is read, which can take minutes.
    normalized = None
    if backups:
        if not key:
            raise KeyMissing("A WhatsApp backup needs its 64-digit key")
        normalized = backup.normalize_key(key)
        if normalized is None:
            raise KeyWrong("The key is not 64 hexadecimal digits")
    exports = export.parse(texts)
    me = _export_owner(exports, owner) if exports else None
    chats: dict[str, Chat] = {}
    skipped = 0
    if normalized:
        skipped += _backup_chats(backups, normalized, vcard.names(cards), chats)
    if me is not None:
        skipped += _export_chats(exports, me, chats)
    return Imported(list(chats.values()), skipped)
