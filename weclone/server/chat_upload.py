"""Chats uploaded from the web, as files of folders or as zips, kept in their own folder apart from csv_folder.

An upload collects files in its own staging directory, written as the storage mode writes everything, and when it is
done places the chats it finds: folders of CSV chunks, and an app's files turned into such folders (WhatsApp's
exported chats, backup with its key and address book; Telegram's exports). Each chat comes from a source, an app or
plain CSV, and an upload replaces the uploaded chats of the sources it brings, so chats of each app are uploaded on
their own. Staging belongs to the server process and is cleared when it starts.
"""

import secrets
import shutil
import stat
import zipfile
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from weclone.data import chat_csv
from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.chat_parsers import telegram_parser as telegram
from weclone.data.chat_parsers import whatsapp
from weclone.server.errors import ApiError
from weclone.utils import secure_storage as secure
from weclone.utils.log import logger

STAGING_DIR = secure.ROOT / "dataset" / ".uploads"
# Where an upload's chats read from an app are written, a folder per app: a hidden name, which no uploaded path has.
IMPORTED_DIR = ".imported"
# The source of each uploaded chat, by its folder's name, kept beside them.
SOURCES_FILE = ".sources.json"
CSV_SOURCE = "csv"
# How a chat is named when another source's chat has its name.
SOURCE_LABELS = {"whatsapp": "WhatsApp", "telegram": "Telegram", CSV_SOURCE: "CSV"}


class UploadDone(BaseModel):
    whatsapp_key: str | None = None
    whatsapp_owner: str | None = None
    telegram_owner: str | None = None


def upload_parts(path: str) -> tuple[str, ...] | None:
    """The segments of an uploaded file's relative path, or None for a file the upload leaves out: one hidden by the
    system or an archiver, or not read from a chat folder."""
    path = path.replace("\\", "/")
    parts = tuple(part for part in path.split("/") if part)
    # A colon in any segment: on Windows a drive there starts the path again from that drive.
    if not parts or path.startswith("/") or any(p in (".", "..") or "\0" in p or ":" in p for p in parts):
        raise ApiError(422, "upload_path_invalid", "文件路径必须是相对路径")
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
    """Writes the chat files of a zip under its own name, as a folder of that name would be uploaded."""
    base = staging.joinpath(*parts[:-1], Path(parts[-1]).stem)
    try:
        with zipfile.ZipFile(archive) as zip_file:
            members = []
            for info in zip_file.infolist():
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    continue
                member = upload_parts(info.filename)
                if member is not None and not member[-1].lower().endswith(".zip"):
                    members.append((info, member))
            # The sizes a zip lists bound what reading it yields.
            if sum(info.file_size for info, _ in members) > shutil.disk_usage(STAGING_DIR).free:
                raise ApiError(422, "upload_too_large", "解压后的文件超过磁盘剩余空间")
            for info, member in members:
                with zip_file.open(info) as source, secure.open_write(base.joinpath(*member)) as output:
                    while chunk := source.read(secure.CHUNK_SIZE):
                        output.write(chunk)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
        # RuntimeError: a member needs a password. NotImplementedError: a compression zipfile cannot read.
        raise ApiError(422, "upload_zip_invalid", f"无法读取 zip：{exc}") from exc
    return len(members)


def plaintext(path: Path, directory: Path, staging: Path) -> Path:
    """An uploaded file as plaintext: itself, or decrypted into `directory` at its place in the upload."""
    if path.suffix != secure.ENCRYPTED_SUFFIX:
        return path
    target = directory / secure.logical_path(path.relative_to(staging))
    secure.decrypt_file(path, target)
    return target


def app_files(staging: Path, is_source) -> list[Path]:
    return sorted(
        path for path in staging.rglob("*") if path.is_file() and is_source(secure.logical_path(path).name)
    )


def read_whatsapp(files: list[tuple[str, Path]], done: UploadDone) -> chat_csv.Imported:
    try:
        return whatsapp.read(files, key=done.whatsapp_key, owner=done.whatsapp_owner)
    except whatsapp.KeyMissing as exc:
        raise ApiError(422, "whatsapp_key_missing", "WhatsApp 备份需要 64 位密钥") from exc
    except whatsapp.KeyWrong as exc:
        raise ApiError(
            422, "whatsapp_key_wrong", "解不开这个 WhatsApp 备份：64 位密钥不对，或者备份是用密码加密的"
        ) from exc
    except whatsapp.OwnerUnknown as exc:
        raise ApiError(422, "whatsapp_owner_unknown", "分不出哪个名字是你", names=exc.names) from exc
    except Exception as exc:
        # Uploaded files can break a reader anywhere: the user is told why, the log keeps where.
        logger.exception("Could not read the uploaded WhatsApp files")
        raise ApiError(422, "whatsapp_unreadable", f"读不了这些 WhatsApp 记录：{exc}") from exc


def read_telegram(files: list[tuple[str, Path]], done: UploadDone) -> chat_csv.Imported:
    try:
        return telegram.read(files, owner=done.telegram_owner)
    except telegram.OwnerUnknown as exc:
        raise ApiError(422, "telegram_owner_unknown", "分不出哪个名字是你", names=exc.names) from exc
    except Exception as exc:
        logger.exception("Could not read the uploaded Telegram files")
        raise ApiError(422, "telegram_unreadable", f"读不了这些 Telegram 记录：{exc}") from exc


# Each app: what its files are, how they are read, and its CSV file's name. Read in this order, so what Telegram asks
# comes before a WhatsApp backup is read, which takes long.
APPS = {
    "telegram": (telegram.is_source, read_telegram, telegram.CSV_NAME),
    "whatsapp": (whatsapp.is_source, read_whatsapp, whatsapp.CSV_NAME),
}


def import_apps(staging: Path, done: UploadDone) -> dict[str, int]:
    """Writes the chats of an upload's app files as chat folders into it, and returns how many chats each app with
    files there left out (text files of something else are passed over)."""
    skipped = {}
    for source, (is_source, read, csv_name) in APPS.items():
        paths = app_files(staging, is_source)
        if not paths:
            continue
        with secure.runtime_directory("weclone-upload-") as directory:
            files = [
                (str(secure.logical_path(path.relative_to(staging))), plaintext(path, directory, staging))
                for path in paths
            ]
            imported = read(files, done)
        if not imported.chats and not imported.skipped:
            continue
        chat_csv.write_chats(imported.chats, staging / IMPORTED_DIR / source, csv_name)
        skipped[source] = imported.skipped
    return skipped


def find_chats(staging: Path) -> dict[tuple[str, str], Path]:
    """Every folder holding CSV chunks is a chat, named by the folder, whose name is the contact, and keyed by its
    source and name: an app for the chats read from its files, CSV for the others."""
    chats: dict[tuple[str, str], Path] = {}
    for folder in sorted(path for path in (staging, *staging.rglob("*")) if path.is_dir()):
        if next(secure.iter_files(folder, "*.csv"), None) is None:
            continue
        if folder == staging:
            raise ApiError(422, "upload_no_chats", "CSV 要放在以聊天对象命名的文件夹里")
        parts = folder.relative_to(staging).parts
        source = parts[1] if parts[0] == IMPORTED_DIR else CSV_SOURCE
        if (source, folder.name) in chats:
            raise ApiError(422, "upload_duplicate_chat", f"有两个聊天都叫 {folder.name}", name=folder.name)
        chats[(source, folder.name)] = folder
    if not chats:
        raise ApiError(422, "upload_no_chats", "没有找到聊天记录")
    return chats


def uploaded_sources() -> dict[str, str]:
    """The source of each uploaded chat by its folder's name; a chat without one is CSV."""
    path = pipeline.UPLOAD_DIR / SOURCES_FILE
    sources = secure.read_json(path) if secure.file_exists(path) else {}
    return (
        {
            folder.name: sources.get(folder.name, CSV_SOURCE)
            for folder in sorted(pipeline.UPLOAD_DIR.iterdir())
            if folder.is_dir()
        }
        if pipeline.UPLOAD_DIR.is_dir()
        else {}
    )


class Uploads:
    def __init__(self, builds, *, demo: bool):
        self.builds = builds
        self.demo = demo
        self.active: set[str] = set()
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

    def start(self) -> str:
        if self.demo:
            raise ApiError(409, "demo_data_fixed", "演示模式不能上传聊天记录")
        if self.builds.running():
            raise ApiError(409, "build_running", "已经有一次构建在运行")
        upload_id = secrets.token_hex(8)
        (STAGING_DIR / upload_id).mkdir(parents=True)
        self.active.add(upload_id)
        return upload_id

    def staging(self, upload_id: str) -> Path:
        if upload_id not in self.active:
            raise ApiError(404, "upload_not_found", "这次上传已经结束")
        return STAGING_DIR / upload_id

    def finish(self, upload_id: str, done: UploadDone) -> dict:
        staging = self.staging(upload_id)
        # Hidden names, which no uploaded path has.
        placed, replaced = staging / ".placed", staging / ".replaced"
        # Asked again with a key or the owner's name after it was refused for want of one, or after it failed.
        for left in (staging / IMPORTED_DIR, placed):
            shutil.rmtree(left, ignore_errors=True)
        skipped = import_apps(staging, done)
        try:
            chats = find_chats(staging)
        except ApiError as exc:
            if skipped and exc.code == "upload_no_chats":
                source = next(iter(skipped))
                raise ApiError(
                    422, f"{source}_no_chats", f"{SOURCE_LABELS[source]} 记录里没有可导入的聊天"
                ) from exc
            raise
        incoming = {source for source, _ in chats}
        # A build starting now would read a folder half replaced.
        with self.builds.lock:
            # Before anything moves, so a refused upload is finished as it was once the build ends.
            if self.builds.running():
                raise ApiError(409, "build_running", "已经有一次构建在运行")
            # The chats uploaded before from the sources this upload does not bring stay.
            kept = {name: source for name, source in uploaded_sources().items() if source not in incoming}
            names = dict(kept)
            moves = []
            for (source, name), folder in chats.items():
                # A chat another source has a chat of the same name for is named with its source as well.
                target = name if name not in names else f"{name} ({SOURCE_LABELS[source]})"
                if target in names:
                    raise ApiError(422, "upload_duplicate_chat", f"有两个聊天都叫 {name}", name=name)
                names[target] = source
                moves.append((folder, target))
            # Everything is copied, so the uploaded folder stays whole until the one move that replaces it, and an
            # upload that fails here is finished again from what it was.
            for folder, target in moves:
                # Only the chat's own files: a chat folder can hold another one.
                chat = placed / target
                chat.mkdir(parents=True)
                for path in folder.iterdir():
                    if path.is_file():
                        shutil.copy2(path, chat / path.name)
            for name in kept:
                shutil.copytree(pipeline.UPLOAD_DIR / name, placed / name)
            secure.write_json(placed / SOURCES_FILE, names)
            pipeline.UPLOAD_DIR.parent.mkdir(parents=True, exist_ok=True)
            if pipeline.UPLOAD_DIR.exists():
                pipeline.UPLOAD_DIR.rename(replaced)
            try:
                placed.rename(pipeline.UPLOAD_DIR)
            except OSError:
                if replaced.exists():
                    replaced.rename(pipeline.UPLOAD_DIR)
                raise
        self.discard(upload_id)
        return {
            "chats": len(chats),
            "skipped": sum(skipped.values()),
            "sources": dict(Counter(names.values())),
        }

    def clear(self):
        """Removes the uploaded chats, as a new build starts from its own upload."""
        if self.demo:
            raise ApiError(409, "demo_data_fixed", "演示模式不能上传聊天记录")
        with self.builds.lock:
            if self.builds.running():
                raise ApiError(409, "build_running", "已经有一次构建在运行")
            shutil.rmtree(pipeline.UPLOAD_DIR, ignore_errors=True)

    def discard(self, upload_id: str):
        self.active.discard(upload_id)
        shutil.rmtree(STAGING_DIR / upload_id, ignore_errors=True)


def install_upload(app: FastAPI, builds, *, demo: bool) -> Uploads:
    uploads = Uploads(builds, demo=demo)

    @app.post("/api/data/uploads", status_code=201)
    def upload_start():
        return {"id": uploads.start()}

    @app.put("/api/data/uploads/{upload_id}/files")
    async def upload_file(upload_id: str, path: str, request: Request):
        staging = uploads.staging(upload_id)
        parts = upload_parts(path)
        if parts is None:
            return {"kept": 0}
        if not parts[-1].lower().endswith(".zip"):
            with secure.open_write(staging.joinpath(*parts)) as output:
                async for chunk in request.stream():
                    output.write(chunk)
            return {"kept": 1}
        # The zip itself is plaintext, so it waits where the storage mode keeps plaintext for a moment.
        with secure.runtime_directory("weclone-upload-") as directory:
            archive = directory / "upload.zip"
            with archive.open("wb") as output:
                async for chunk in request.stream():
                    output.write(chunk)
            kept = await run_in_threadpool(extract, archive, staging, parts)
        return {"kept": kept}

    @app.post("/api/data/uploads/{upload_id}/done")
    def upload_done(upload_id: str, done: UploadDone | None = None):
        return uploads.finish(upload_id, done or UploadDone())

    @app.delete("/api/data/uploads/{upload_id}")
    def upload_discard(upload_id: str):
        uploads.staging(upload_id)
        uploads.discard(upload_id)
        return {"ok": True}

    @app.delete("/api/data/uploaded")
    def uploaded_clear():
        uploads.clear()
        return {"ok": True}

    return uploads
