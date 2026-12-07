"""The sources a profile is built from: each import of chats, from one app's files or as generic CSV, kept as a folder
of chats in the generic CSV format (chat_csv) and a source.json, under SOURCES_DIR. The folder's name, when it was
imported and its type, is the source's id. The web upload and the add-source command import through here alike.

An import collects its files in a staging directory first, written as the storage mode writes everything. The new
source is written into a hidden folder beside the others, which nothing reads, and renamed into place once complete;
removing a source renames it away before deleting it. Either way a build sees whole sources only.

A chat of a new source that an earlier source of the same type has too, known by its text messages sent at the same
times (chat_csv.same_chat), takes that chat's account for its other side and its clock, so both copies are one
contact, whose messages the snapshot reads once.
"""

import json
import secrets
import shutil
import stat
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd

from weclone.data import chat_csv
from weclone.data.chat_csv import Text
from weclone.data.chat_parsers import telegram_parser as telegram
from weclone.data.chat_parsers import whatsapp
from weclone.utils import secure_storage as secure
from weclone.utils.log import logger

SOURCES_DIR = secure.HOME / "dataset" / "sources"
SOURCE_FILE = "source.json"
CSV_TYPE = "csv"
LABELS = {"whatsapp": "WhatsApp", "telegram": "Telegram", CSV_TYPE: "CSV"}
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class SourceError(ValueError):
    """Why chats were not added: a code the web words in its own language, the message in Chinese for the command
    line and other clients, and what the message names."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.message = message
        self.params = params


def kept_parts(path: str) -> tuple[str, ...] | None:
    """The segments of an imported file's relative path, or None for a file the import leaves out: one hidden by the
    system or an archiver, or not read from a chat folder."""
    path = path.replace("\\", "/")
    parts = tuple(part for part in path.split("/") if part)
    # A colon in any segment: on Windows a drive there starts the path again from that drive.
    if not parts or path.startswith("/") or any(p in (".", "..") or "\0" in p or ":" in p for p in parts):
        raise SourceError("upload_path_invalid", "文件路径必须是相对路径")
    if any(part.startswith(".") or part == "__MACOSX" for part in parts):
        return None
    name = parts[-1]
    kept = (
        name.lower().endswith(".zip")
        or chat_csv.is_chat_file(name)
        or whatsapp.is_source(name)
        or telegram.is_source(name)
    )
    return parts if kept else None


def extract(archive: Path, staging: Path, parts: tuple[str, ...]) -> int:
    """Writes the chat files of a zip under its own name, as a folder of that name would be imported."""
    base = staging.joinpath(*parts[:-1], Path(parts[-1]).stem)
    try:
        with zipfile.ZipFile(archive) as zip_file:
            members = []
            for info in zip_file.infolist():
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    continue
                member = kept_parts(info.filename)
                if member is not None and not member[-1].lower().endswith(".zip"):
                    members.append((info, member))
            # The sizes a zip lists bound what reading it yields.
            if sum(info.file_size for info, _ in members) > shutil.disk_usage(staging).free:
                raise SourceError("upload_too_large", "解压后的文件超过磁盘剩余空间")
            for info, member in members:
                with zip_file.open(info) as source, secure.open_write(base.joinpath(*member)) as output:
                    while chunk := source.read(secure.CHUNK_SIZE):
                        output.write(chunk)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        # RuntimeError: a member needs a password. NotImplementedError: a compression zipfile cannot read.
        raise SourceError("upload_zip_invalid", f"无法读取 zip：{exc}") from exc
    return len(members)


def new_staging() -> Path:
    """An empty staging directory for an import from the command line, hidden beside the sources."""
    staging = SOURCES_DIR / f".staging-{secrets.token_hex(8)}"
    staging.mkdir(parents=True)
    return staging


def stage_paths(paths: list[Path], staging: Path) -> int:
    """Copies the chat files of these files and folders into `staging` as an upload brings them: a folder under its
    own name, a zip unpacked under its name. Returns how many files were kept."""
    kept = 0
    for given in paths:
        given = given.resolve()
        found = sorted(path for path in given.rglob("*") if path.is_file()) if given.is_dir() else [given]
        for path in found:
            parts = kept_parts(str(path.relative_to(given.parent)))
            if parts is None:
                continue
            if parts[-1].lower().endswith(".zip"):
                kept += extract(path, staging, parts)
                continue
            with path.open("rb") as source, secure.open_write(staging.joinpath(*parts)) as output:
                while chunk := source.read(secure.CHUNK_SIZE):
                    output.write(chunk)
            kept += 1
    return kept


def _plaintext(path: Path, directory: Path, staging: Path) -> Path:
    """A staged file as plaintext: itself, or decrypted into `directory` at its place in the staging directory."""
    if path.suffix != secure.ENCRYPTED_SUFFIX:
        return path
    target = directory / secure.logical_path(path.relative_to(staging))
    secure.decrypt_file(path, target)
    return target


def _app_files(staging: Path, is_source) -> list[Path]:
    return sorted(
        path for path in staging.rglob("*") if path.is_file() and is_source(secure.logical_path(path).name)
    )


def _named(paths: list[Path], directory: Path, staging: Path) -> list[tuple[str, Path]]:
    """Staged files as the readers take them: (name with the folders it came in, plaintext path)."""
    return [
        (str(secure.logical_path(path.relative_to(staging))), _plaintext(path, directory, staging))
        for path in paths
    ]


def _read_whatsapp(files: list[tuple[str, Path]], key: str | None, owner: str | None) -> chat_csv.Imported:
    try:
        return whatsapp.read(files, key=key, owner=owner)
    except whatsapp.KeyMissing as exc:
        raise SourceError("whatsapp_key_missing", "WhatsApp 备份需要 64 位密钥") from exc
    except whatsapp.KeyWrong as exc:
        raise SourceError(
            "whatsapp_key_wrong", "解不开这个 WhatsApp 备份：64 位密钥不对，或者备份是用密码加密的"
        ) from exc
    except whatsapp.OwnerUnknown as exc:
        raise SourceError("whatsapp_owner_unknown", "分不出哪个名字是你", names=exc.names) from exc
    except Exception as exc:
        # Imported files can break a reader anywhere: the user is told why, the log keeps where.
        logger.exception("Could not read the WhatsApp files")
        raise SourceError("whatsapp_unreadable", f"读不了这些 WhatsApp 记录：{exc}") from exc


def _read_telegram(files: list[tuple[str, Path]], owner: str | None) -> chat_csv.Imported:
    try:
        return telegram.read(files, owner=owner)
    except telegram.OwnerUnknown as exc:
        raise SourceError("telegram_owner_unknown", "分不出哪个名字是你", names=exc.names) from exc
    except Exception as exc:
        logger.exception("Could not read the Telegram files")
        raise SourceError("telegram_unreadable", f"读不了这些 Telegram 记录：{exc}") from exc


def _csv_chats(staging: Path) -> dict[str, Path]:
    """Every folder holding CSV chunks is a chat, named by the folder, whose name is the contact."""
    chats: dict[str, Path] = {}
    for folder in sorted(path for path in (staging, *staging.rglob("*")) if path.is_dir()):
        if next(secure.iter_files(folder, "*.csv"), None) is None:
            continue
        if folder == staging:
            raise SourceError("upload_no_chats", "CSV 要放在以聊天对象命名的文件夹里")
        if folder.name in chats:
            raise SourceError("upload_duplicate_chat", f"有两个聊天都叫 {folder.name}", name=folder.name)
        chats[folder.name] = folder
    return chats


def _source_type(staging: Path, csv_chats: dict[str, Path]) -> str:
    """The one kind of source the staged files hold. Text files and address books that hold no WhatsApp chat do not
    count as WhatsApp's."""
    found = [CSV_TYPE] if csv_chats else []
    if _app_files(staging, telegram.is_source):
        found.append("telegram")
    paths = _app_files(staging, whatsapp.is_source)
    if any(secure.logical_path(path).name.lower().endswith(whatsapp.BACKUP_SUFFIX) for path in paths):
        found.append("whatsapp")
    elif paths:
        # Only text files and address books, small enough to read twice.
        with secure.runtime_directory("weclone-import-") as directory:
            if whatsapp.holds_chats(_named(paths, directory, staging)):
                found.append("whatsapp")
    if len(found) > 1:
        raise SourceError("upload_mixed_sources", "一次只能添加一种来源的聊天记录")
    if not found:
        raise SourceError("upload_no_chats", "没有找到聊天记录")
    return found[0]


def _read_frame(path: Path) -> pd.DataFrame:
    """A CSV chunk with every value as the text it is written as, so writing it back changes only what is changed."""
    return pd.read_csv(BytesIO(secure.read_bytes(path)), dtype=str, keep_default_na=False)


def other_side(rows: pd.DataFrame) -> str | None:
    """The account of a chat's other side, when every message it received has one and the same."""
    if "talker" not in rows.columns:
        return None
    received = {
        str(talker).strip() for talker in rows.loc[rows["is_sender"].astype(str) == "0", "talker"]
    } - {""}
    return next(iter(received)) if len(received) == 1 else None


def chat_folders(source: Path) -> list[Path]:
    """A source's chat folders, by name."""
    return sorted(
        folder
        for folder in source.iterdir()
        if folder.is_dir() and next(secure.iter_files(folder, "*.csv"), None) is not None
    )


def _earlier_chats(source_type: str) -> dict[tuple[str, str], tuple[str, list[Text]]]:
    """The chats of the sources of this type with one account on the other side: that account and the chat's text
    messages, by source and chat."""
    found = {}
    for source in list_sources():
        if source["type"] != source_type:
            continue
        try:
            for folder in chat_folders(SOURCES_DIR / source["id"]):
                rows = pd.concat([_read_frame(path) for path in secure.iter_files(folder, "*.csv")])
                account = other_side(rows)
                if account is not None:
                    found[(source["id"], folder.name)] = (account, chat_csv.frame_texts(rows))
        except (OSError, ValueError, KeyError):
            # Deleted meanwhile, or not readable: no chat to take an account from.
            continue
    return found


def _join(folder: Path, earlier: dict[tuple[str, str], tuple[str, list[Text]]]) -> pd.Series:
    """Rewrites a new chat that an earlier source has with that chat's account and clock, and returns the times of
    its messages."""
    try:
        chunks = [(path, _read_frame(path)) for path in secure.iter_files(folder, "*.csv")]
        rows = pd.concat([frame for _, frame in chunks])
        times = pd.to_datetime(rows["CreateTime"])
        account = other_side(rows)
        found = (
            chat_csv.same_chat(
                chat_csv.frame_texts(rows), {key: texts for key, (_, texts) in earlier.items()}
            )
            if account is not None
            else None
        )
    except (KeyError, ValueError) as exc:
        raise SourceError(
            "upload_csv_invalid", f"读不了 {folder.name} 里的 CSV：{exc}", name=folder.name
        ) from exc
    if found is None:
        return times
    key, offset = found
    known = earlier[key][0]
    if known == account and not offset:
        return times
    for path, frame in chunks:
        received = (frame["is_sender"] == "0") & (frame["talker"].str.strip() == account)
        frame.loc[received, "talker"] = known
        if offset:
            frame["CreateTime"] = (pd.to_datetime(frame["CreateTime"]) + offset).dt.strftime(TIME_FORMAT)
        secure.write_text(secure.logical_path(path), frame.to_csv(index=False))
    users = chat_csv.load_users_data(folder)
    if account in users and known != account:
        users[known] = users.pop(account)
        secure.write_json(folder / chat_csv.USERS_FILE, users)
    return times + offset


def _iso(time) -> str | None:
    return None if pd.isna(time) else pd.Timestamp(time).isoformat()


def prepare(
    staging: Path,
    *,
    whatsapp_key: str | None = None,
    whatsapp_owner: str | None = None,
    telegram_owner: str | None = None,
    demo: bool = False,
) -> Path:
    """Reads the staged files as one source and writes it into a hidden folder of SOURCES_DIR, which `place` puts
    in place. Raises SourceError for files that cannot be added as they are, among them an app's that need a key
    or the owner's name first, which are asked for before anything long is read. `demo` marks the chats the demo
    comes with, listed by that name."""
    csv_chats = _csv_chats(staging)
    source_type = _source_type(staging, csv_chats)
    source_id = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{source_type}"
    folder = SOURCES_DIR / f".{source_id}"
    try:
        skipped = 0
        if source_type == CSV_TYPE:
            for name, chat in csv_chats.items():
                # Only the chat's own files: a chat folder can hold another one.
                (folder / name).mkdir(parents=True)
                for path in chat.iterdir():
                    if path.is_file() and chat_csv.is_chat_file(path.name):
                        shutil.copy2(path, folder / name / path.name)
        else:
            with secure.runtime_directory("weclone-import-") as directory:
                if source_type == "whatsapp":
                    files = _named(_app_files(staging, whatsapp.is_source), directory, staging)
                    imported = _read_whatsapp(files, whatsapp_key, whatsapp_owner)
                    csv_name = whatsapp.CSV_NAME
                else:
                    files = _named(_app_files(staging, telegram.is_source), directory, staging)
                    imported = _read_telegram(files, telegram_owner)
                    csv_name = telegram.CSV_NAME
            if not imported.chats:
                if imported.skipped:
                    label = LABELS[source_type]
                    raise SourceError(f"{source_type}_no_chats", f"{label} 记录里没有可导入的聊天")
                raise SourceError("upload_no_chats", "没有找到聊天记录")
            skipped = imported.skipped
            chat_csv.write_chats(imported.chats, folder, csv_name)
        earlier = _earlier_chats(source_type)
        chats = chat_folders(folder)
        times = pd.concat([_join(chat, earlier) for chat in chats])
        info = {
            "type": source_type,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "chats": len(chats),
            "first_at": _iso(times.min()),
            "last_at": _iso(times.max()),
            "skipped": skipped,
            "demo": demo,
        }
        # Plaintext in either storage mode, like a build's status: counts and times, never chat content. Listing
        # sources decrypts nothing.
        (folder / SOURCE_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def place(folder: Path) -> dict:
    """Puts a source `prepare` wrote in place, and returns it as `list_sources` lists it."""
    target = SOURCES_DIR / folder.name.removeprefix(".")
    folder.rename(target)
    return {**json.loads((target / SOURCE_FILE).read_text(encoding="utf-8")), "id": target.name}


def list_sources() -> list[dict]:
    """Each source's source.json and its id, in the order of their ids, which is the order they were added in."""
    if not SOURCES_DIR.is_dir():
        return []
    found = []
    for folder in sorted(SOURCES_DIR.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            info = json.loads((folder / SOURCE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Not a source, such as a folder put there by hand.
            continue
        found.append({**info, "id": folder.name})
    return found


def find(source_id: str) -> Path | None:
    """The folder of the source of this id, if there is one."""
    folder = SOURCES_DIR / source_id
    if Path(source_id).name != source_id or source_id.startswith(".") or not (folder / SOURCE_FILE).is_file():
        return None
    return folder


def remove(folder: Path) -> None:
    """Deletes a source, renamed away first so no build reads half of it."""
    hidden = folder.with_name(f".removing-{folder.name}")
    # Left by a removal that was cut short.
    shutil.rmtree(hidden, ignore_errors=True)
    folder.rename(hidden)
    shutil.rmtree(hidden)
