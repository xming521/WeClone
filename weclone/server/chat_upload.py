"""Chats added from the web, and the sources the profile is built from (weclone/data/sources.py).

An upload collects files, of folders or as zips, in its own staging directory, written as the storage mode writes
everything, and when it is done becomes a new source: folders of CSV chunks, or one app's files turned into such
folders (WhatsApp's exported chats, backup with its key and address book; Telegram's exports). Staging belongs to the
server process and is cleared when it starts.
"""

import secrets
import shutil
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from weclone.data import sources
from weclone.data.agent import chat_snapshot
from weclone.server.errors import ApiError
from weclone.utils import secure_storage as secure

STAGING_DIR = secure.HOME / "dataset" / ".uploads"


class UploadDone(BaseModel):
    whatsapp_key: str | None = None
    whatsapp_owner: str | None = None
    telegram_owner: str | None = None


@contextmanager
def refused():
    """Files that cannot be added, reported as the web reports a request it cannot do."""
    try:
        yield
    except sources.SourceError as exc:
        raise ApiError(422, exc.code, exc.message, **exc.params) from exc


def source_view(source: dict, in_profile: bool) -> dict:
    keys = ("id", "type", "imported_at", "chats", "first_at", "last_at")
    return {**{key: source[key] for key in keys}, "demo": source.get("demo", False), "in_profile": in_profile}


class Uploads:
    def __init__(self, builds):
        self.builds = builds
        self.active: set[str] = set()
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

    def refuse_changes(self):
        """Sources stay as they are while a build reads them."""
        if self.builds.running():
            raise ApiError(409, "build_running", "已经有一次构建在运行")

    def start(self) -> str:
        self.refuse_changes()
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
        # Before the files are read, which can take minutes, and again before the source takes its place. A refused
        # upload keeps its files, to be finished once the build ends.
        self.refuse_changes()
        with refused():
            folder = sources.prepare(
                staging,
                whatsapp_key=done.whatsapp_key,
                whatsapp_owner=done.whatsapp_owner,
                telegram_owner=done.telegram_owner,
            )
        try:
            with self.builds.lock:
                self.refuse_changes()
                source = sources.place(folder)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        self.discard(upload_id)
        return {"source": source_view(source, False), "chats": source["chats"], "skipped": source["skipped"]}

    def discard(self, upload_id: str):
        self.active.discard(upload_id)
        shutil.rmtree(STAGING_DIR / upload_id, ignore_errors=True)

    def sources(self) -> list[dict]:
        used = chat_snapshot.run_sources(self.builds.runs.run_dir())
        return [source_view(source, source["id"] in used) for source in sources.list_sources()]

    def remove(self, source_id: str):
        with self.builds.lock:
            folder = sources.find(source_id)
            if folder is None:
                raise ApiError(404, "source_not_found", "没有这个来源")
            self.refuse_changes()
            sources.remove(folder)


def install_upload(app: FastAPI, builds) -> Uploads:
    uploads = Uploads(builds)

    @app.post("/api/data/uploads", status_code=201)
    def upload_start():
        return {"id": uploads.start()}

    @app.put("/api/data/uploads/{upload_id}/files")
    async def upload_file(upload_id: str, path: str, request: Request):
        staging = uploads.staging(upload_id)
        with refused():
            parts = sources.kept_parts(path)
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
            with refused():
                kept = await run_in_threadpool(sources.extract, archive, staging, parts)
        return {"kept": kept}

    @app.post("/api/data/uploads/{upload_id}/done")
    def upload_done(upload_id: str, done: UploadDone | None = None):
        return uploads.finish(upload_id, done or UploadDone())

    @app.delete("/api/data/uploads/{upload_id}")
    def upload_discard(upload_id: str):
        uploads.staging(upload_id)
        uploads.discard(upload_id)
        return {"ok": True}

    @app.get("/api/sources")
    def source_list():
        return uploads.sources()

    @app.delete("/api/sources/{source_id}")
    def source_delete(source_id: str):
        uploads.remove(source_id)
        return {"ok": True}

    return uploads
