"""The harness's REST routes under /api/v1, behind the shared password like every /api route.

Handlers are plain functions, so FastAPI runs them in its thread pool and a database operation or a model call never
blocks the event loop. The router's lifespan runs the clones' background work (background.py) while the server is up.

The channels' WebSocket is the one route the password does not guard (the auth middleware sees HTTP only): it checks
the channel's own token, and turns away browsers as /v1 does.
"""

import asyncio
import contextlib
import io
import json
import random
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from weclone.data.agent.visibility import LEVELS
from weclone.harness import ai_notice, background, characters, history, knowledge, memory, tasks
from weclone.harness.channels import hub as channel_hub
from weclone.harness.channels import registry
from weclone.harness.chat import ChatService, pair
from weclone.harness.clock import iso
from weclone.harness.db import new_id, row_dict
from weclone.harness.interaction.runs import Event, Interaction
from weclone.harness.runtime import Harness
from weclone.server.client_access import bearer
from weclone.server.errors import ApiError

PAGE = 50
ASTRBOT_PLUGIN = Path(channel_hub.__file__).parent / "astrbot_plugin_weclone"


class NewCharacter(BaseModel):
    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, max_length=40)


class CharacterEdit(BaseModel):
    model_config = {"extra": "forbid"}

    name: str | None = Field(None, min_length=1, max_length=40)
    owner_rules: str | None = None
    model_config_: dict[str, Any] | None = Field(None, alias="model_config")


class ChatRequest(BaseModel):
    user_id: str
    character_id: str
    message: str = Field(min_length=1, max_length=4000)


class NewUser(BaseModel):
    model_config = {"extra": "forbid"}

    nickname: str = Field(min_length=1, max_length=40)
    contact_key: str | None = None


class ContactBinding(BaseModel):
    contact_key: str | None


class StateEdit(BaseModel):
    model_config = {"extra": "forbid"}

    character_id: str
    disclosure_tier: Literal[characters.TIERS] | None = None  # type: ignore[valid-type]
    reply_mode: Literal[characters.REPLY_MODES] | None = None  # type: ignore[valid-type]


class NewChannel(BaseModel):
    model_config = {"extra": "forbid"}

    character_id: str
    name: str = Field(min_length=1, max_length=40)


class ChannelEdit(BaseModel):
    model_config = {"extra": "forbid"}

    name: str | None = Field(None, min_length=1, max_length=40)
    # null: the default strategy.
    strategy: Literal[registry.STRATEGIES] | None = None  # type: ignore[valid-type]
    ai_notice: bool = True


class Approval(BaseModel):
    model_config = {"extra": "forbid"}

    # The owner's own text, in place of the draft's.
    text: str | None = Field(None, max_length=4000)


class MemorySearch(BaseModel):
    user_id: str
    character_id: str
    keywords: list[str] = Field(min_length=1)
    people: list[str] = []
    start: str | None = None
    end: str | None = None


class NewMemory(BaseModel):
    model_config = {"extra": "forbid"}

    user_id: str
    character_id: str
    subject_type: Literal[memory.KINDS]  # type: ignore[valid-type]
    value: str = Field(min_length=1)
    sensitivity: Literal[LEVELS]  # type: ignore[valid-type]


class MemoryEdit(BaseModel):
    model_config = {"extra": "forbid"}

    subject_type: Literal[memory.KINDS] | None = None  # type: ignore[valid-type]
    value: str | None = Field(None, min_length=1)
    sensitivity: Literal[LEVELS] | None = None  # type: ignore[valid-type]
    status: Literal["active", "superseded"] | None = None


def create_router(harness: Harness) -> APIRouter:
    chat_service = ChatService(harness)
    interaction = Interaction(harness, chat_service)
    hub = interaction.hub

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        started = asyncio.Event()
        work = asyncio.create_task(background.run(interaction, started))
        await started.wait()
        try:
            yield
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)

    router = APIRouter(prefix="/api/v1", lifespan=lifespan)

    def character_or_404(db, character_id: str) -> dict:
        found = characters.get_character(db, character_id)
        if found is None:
            raise ApiError(404, "character_not_found", "分身不存在")
        return found

    def user_or_404(db, user_id: str) -> dict:
        found = characters.get_user(db, user_id)
        if found is None:
            raise ApiError(404, "user_not_found", "用户不存在")
        return found

    def memory_or_404(db, memory_id: str) -> dict:
        found = memory.get_fact(db, memory_id)
        if found is None:
            raise ApiError(404, "memory_not_found", "这条记忆不存在")
        return found

    def channel_or_404(db, channel_id: str) -> dict:
        found = registry.get(db, channel_id)
        if found is None:
            raise ApiError(404, "channel_not_found", "这个渠道不存在")
        return found

    def channel_shown(channel: dict) -> dict:
        return {
            **channel,
            "effective_strategy": registry.strategy(channel, harness.args.interaction.strategy),
            "default_strategy": harness.args.interaction.strategy,
            "notice_texts": {name: texts["auto"] for name, texts in ai_notice.NOTICES.items()},
            "connected": hub.connected(channel["id"]),
        }

    def known_contact(db, contact_key: str) -> None:
        """A contact key some clone's library holds."""
        for character in characters.list_characters(db):
            library = harness.libraries.active(db, character["id"])
            if library and library.query("SELECT 1 FROM contacts WHERE contact_key=?", (contact_key,)):
                return
        raise ApiError(404, "contact_not_found", "画像里没有这个联系人")

    def import_profile(request: Request, character_id: str, new_name: str | None = None) -> dict:
        """Gives the clone the profile the web shows, or a quick build while there is none; a new clone when
        `new_name` is given."""
        run = request.app.state.runs.clone_run()
        if run is None:
            raise ApiError(404, "profile_missing", "画像数据尚未生成，请先完成抽取和整理")
        try:
            return knowledge.import_run(
                harness.store, run, character_id, harness.zone, harness.now_iso(), new_name=new_name
            )
        except knowledge.LibraryError as exc:
            raise ApiError(422, "profile_import_failed", f"导入失败：{exc}", reason=str(exc)) from None

    @router.get("/characters")
    def list_characters():
        """The clones, each with the profile it uses: its version and level, when it was imported, and whether it has
        the speaking style, more than the typing habits."""
        with harness.store.connect(write=False) as db:
            reports = {
                row["character_id"]: json.loads(row["report"])
                for row in db.execute(
                    "SELECT character_id, report FROM knowledge_snapshots WHERE status='active'"
                )
            }
            found = [(c, reports.get(c["id"], {})) for c in characters.list_characters(db)]
        return [
            {
                **character,
                "profile_imported_at": report.get("imported_at"),
                "profile_run": report.get("run"),
                "profile_level": report.get("level"),
                "profile_style": bool(report.get("style")),
            }
            for character, report in found
        ]

    @router.post("/characters")
    def create_character(body: NewCharacter, request: Request):
        """A clone with the profile the web shows."""
        character_id = new_id()
        import_profile(request, character_id, body.name.strip())
        harness.keep_key()
        with harness.store.connect(write=False) as db:
            return characters.get_character(db, character_id)

    @router.post("/characters/{character_id}/profile")
    def update_profile(character_id: str, request: Request):
        """Gives the clone the profile the web shows now, from its next reply on."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
        return import_profile(request, character_id)

    @router.patch("/characters/{character_id}")
    def edit_character(character_id: str, body: CharacterEdit):
        changes = body.model_dump(exclude_none=True, by_alias=True)
        limit = harness.args.prompt.owner_rules_chars
        if len(changes.get("owner_rules", "")) > limit:
            raise ApiError(422, "owner_rules_too_long", f"本人定的规则最多 {limit} 字", limit=limit)
        with harness.store.connect() as db:
            character_or_404(db, character_id)
            return characters.update_character(db, character_id, changes, harness.now_iso())

    @router.get("/contacts")
    def list_contacts(character_id: str):
        """The contacts of the clone's library, with the users bound to each and the unbound ones whose platform
        account is the contact's account in the chat history."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            library = harness.libraries.active(db, character_id)
            bound: dict[str, list[str]] = {}
            suggested: dict[str, list[str]] = {}
            for row in db.execute("SELECT id, contact_key, external_id FROM users WHERE deleted_at IS NULL"):
                if row["contact_key"] is not None:
                    bound.setdefault(row["contact_key"], []).append(row["id"])
                    continue
                for key in registry.suggested_keys(row["external_id"]):
                    suggested.setdefault(key, []).append(row["id"])
        if library is None:
            return []
        rows = library.query(
            "SELECT c.*, COUNT(e.episode_key) AS episodes FROM contacts c "
            "LEFT JOIN episodes e ON e.contact_key = c.contact_key GROUP BY c.contact_key ORDER BY c.last_at DESC"
        )
        return [
            {
                "contact_key": row["contact_key"],
                "contact_id": row["contact_id"],
                "name": row["chat_with"],
                "relation": row["relation"] or row["relation_label"],
                "first_at": row["first_at"],
                "last_at": row["last_at"],
                "episodes": row["episodes"],
                "user_ids": bound.get(row["contact_key"], []),
                "suggested_user_ids": suggested.get(row["contact_key"], []),
            }
            for row in rows
        ]

    @router.get("/users")
    def list_users(character_id: str):
        """Everyone the clone has chatted with or may, latest chat first: their settings, last message, and what
        waits for the owner."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            rows = db.execute(
                "SELECT u.id, u.nickname, u.contact_key, u.external_id, s.disclosure_tier, s.reply_mode, "
                "s.message_count, (SELECT COUNT(*) FROM reply_runs r WHERE r.user_id=u.id AND r.character_id=s.character_id "
                "AND r.status='pending_approval') AS drafts, "
                "(SELECT COUNT(*) FROM reply_runs r WHERE r.user_id=u.id AND r.character_id=s.character_id "
                "AND r.status='pending_approval' AND r.decision='hand_to_owner') AS handed, "
                "m.content AS last_content, m.kind AS last_kind, m.author AS last_author, "
                "COALESCE(m.sent_at, m.created_at) AS last_at, m.channel_id AS last_channel_id "
                "FROM user_character_states s JOIN users u ON u.id = s.user_id "
                "LEFT JOIN messages m ON m.id = (SELECT id FROM messages WHERE user_id=u.id AND character_id=s.character_id "
                f"AND status IN {history.SAID} ORDER BY COALESCE(sent_at, created_at) DESC, sequence_no DESC LIMIT 1) "
                "WHERE s.character_id=? AND u.deleted_at IS NULL ORDER BY COALESCE(last_at, s.created_at) DESC",
                (character_id,),
            ).fetchall()
        return [{**dict(row), "paused": bool(row["handed"])} for row in rows]

    @router.post("/users")
    def create_user(body: NewUser):
        """Someone for the owner to chat as on the web, a contact of the history when bound to one."""
        with harness.store.connect() as db:
            if body.contact_key is not None:
                known_contact(db, body.contact_key)
            return characters.create_user(
                db, harness.now_iso(), nickname=body.nickname, contact_key=body.contact_key
            )

    @router.put("/users/{user_id}/contact")
    def bind_contact(user_id: str, body: ContactBinding):
        with harness.store.connect() as db:
            user_or_404(db, user_id)
            if body.contact_key is not None:
                known_contact(db, body.contact_key)
            now = harness.now_iso()
            with interaction.turning_on(db, user_id, now):
                characters.bind_contact(db, user_id, body.contact_key, now)
            bound = characters.get_user(db, user_id)
        interaction.poke()
        return bound

    @router.patch("/users/{user_id}/state")
    def edit_state(user_id: str, body: StateEdit):
        changes = body.model_dump(exclude_none=True, exclude={"character_id"})
        with harness.store.connect() as db:
            user_or_404(db, user_id)
            character_or_404(db, body.character_id)
            now = harness.now_iso()
            with interaction.turning_on(db, user_id, now):
                state = characters.update_state(db, user_id, body.character_id, changes, now)
        interaction.poke()
        return state

    @router.get("/channels")
    def list_channels(character_id: str):
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            return [channel_shown(c) for c in registry.list_channels(db, character_id)]

    @router.post("/channels")
    def create_channel(body: NewChannel):
        """A new channel, with its token: shown this once."""
        with harness.store.connect() as db:
            character_or_404(db, body.character_id)
            channel, token = registry.create(db, body.character_id, body.name.strip(), harness.now_iso())
        return {**channel_shown(channel), "token": token}

    @router.get("/channels/astrbot-plugin.zip")
    def astrbot_plugin():
        """The AstrBot plugin that connects a bot to a channel, as the file AstrBot installs a plugin from."""
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(ASTRBOT_PLUGIN.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    archive.write(path, path.relative_to(ASTRBOT_PLUGIN.parent))
        return Response(
            packed.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{ASTRBOT_PLUGIN.name}.zip"'},
        )

    @router.patch("/channels/{channel_id}")
    def edit_channel(channel_id: str, body: ChannelEdit):
        changes = body.model_dump(exclude_unset=True)
        if changes.get("name", "") is None:
            raise ApiError(422, "channel_name_required", "渠道名称不能为空")
        with harness.store.connect() as db:
            channel_or_404(db, channel_id)
            channel = registry.update(db, channel_id, changes, harness.now_iso())
        return channel_shown(channel)

    @router.post("/channels/{channel_id}/token")
    def regenerate_channel_token(channel_id: str):
        """A new token for the channel; the old one stops working and its connection is closed."""
        with harness.store.connect() as db:
            channel_or_404(db, channel_id)
            token = registry.regenerate(db, channel_id, harness.now_iso())
        hub.drop(channel_id)
        return {"token": token}

    @router.delete("/channels/{channel_id}")
    def delete_channel(channel_id: str):
        """Stops the channel. Its chats stay."""
        with harness.store.connect(write=False) as db:
            channel_or_404(db, channel_id)
        interaction.disable(channel_id)
        return {"ok": True}

    @router.websocket("/channels/{channel_id}/ws")
    async def channel_socket(websocket: WebSocket, channel_id: str):
        # Without the background work, what comes in would wait unanswered; the adapter tries again.
        if "origin" in websocket.headers or not harness.serving:
            await websocket.close(channel_hub.FROM_BROWSER)
            return
        token = bearer(websocket)

        def match():
            with harness.store.connect(write=False) as db:
                return registry.match(db, channel_id, token)

        if await asyncio.to_thread(match) is None:
            await websocket.close(channel_hub.UNAUTHORIZED)
            return
        await websocket.accept()
        connection = channel_hub.Connection(websocket, channel_id)
        old = hub.attach(connection)
        if old is not None:
            await old.close(channel_hub.REPLACED)

        async def refuse(reason: str, frame: dict) -> None:
            await websocket.send_json(
                {
                    "type": "error",
                    "error": reason,
                    "frame_type": frame.get("type"),
                    "message_id": frame.get("message_id"),
                }
            )

        try:
            while True:
                try:
                    frame = json.loads(await websocket.receive_text())
                except (json.JSONDecodeError, KeyError):
                    await refuse("not_json", {})
                    continue
                if not isinstance(frame, dict):
                    await refuse("not_an_object", {})
                    continue
                kind = frame.get("type")
                if kind == "hello":
                    platform = frame.get("platform")
                    if not isinstance(platform, str) or not 0 < len(platform.strip()) <= 40:
                        await refuse("platform_required", frame)
                        continue
                    found = await asyncio.to_thread(
                        interaction.hello, channel_id, platform.strip(), frame.get("can_push") is True
                    )
                    if found is None:
                        break
                    connection.ready = True
                    interaction.poke()
                elif not connection.ready:
                    await refuse("hello_first", frame)
                elif kind == "event":
                    try:
                        event = Event.parse(frame)
                    except ValueError as exc:
                        await refuse(str(exc), frame)
                        continue
                    stored = await asyncio.to_thread(interaction.receive, channel_id, event)
                    if stored is None:
                        break
                    await websocket.send_json(
                        {
                            "type": "received",
                            "message_id": event.message_id,
                            "answering": stored["answering"],
                        }
                    )
                elif kind == "ack":
                    connection.acked(frame)
                else:
                    await refuse("unknown_type", frame)
        except WebSocketDisconnect:
            pass
        finally:
            hub.detach(connection)
        await connection.close(channel_hub.TOKEN_CHANGED)

    @router.get("/drafts")
    def list_drafts(character_id: str):
        """Replies waiting for the owner: drafts, replies that repeated the rules, and replies the clone handed to
        them."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
        return interaction.drafts(character_id)

    @router.post("/drafts/{run_id}/approve")
    def approve_draft(run_id: str, body: Approval | None = None):
        return interaction.approve(run_id, body.text if body else None)

    @router.post("/drafts/{run_id}/reject")
    def reject_draft(run_id: str):
        return interaction.reject(run_id)

    @router.post("/drafts/{run_id}/regenerate")
    def regenerate_draft(run_id: str):
        return interaction.regenerate(run_id)

    @router.get("/runs")
    def list_runs(character_id: str, user_id: str | None = None, status: str | None = None):
        """The clone's latest runs, without what went into them: what was decided, and why one failed or was
        dropped."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            rows = db.execute(
                "SELECT id, user_id, channel_id, trigger, status, decision, review_reason, handoff_reason, "
                "regenerations, cancel_reason, error_code, generation_started_at, generation_finished_at, created_at, "
                "updated_at FROM reply_runs WHERE character_id=? AND (? IS NULL OR user_id=?) "
                "AND (? IS NULL OR status=?) ORDER BY created_at DESC LIMIT ?",
                (character_id, user_id, user_id, status, status, PAGE),
            ).fetchall()
        return [row_dict(row) for row in rows]

    @router.post("/chat")
    def chat(body: ChatRequest):
        return chat_service.chat(body.user_id, body.character_id, body.message)

    @router.get("/chat/messages")
    def chat_messages(user_id: str, character_id: str, before: int | None = None):
        """A page of the pair's messages, oldest first, before a sequence number."""
        with harness.store.connect(write=False) as db:
            pair(db, character_id, user_id)
            rows = db.execute(
                "SELECT id, sequence_no, author, kind, content, metadata, channel_id, status, created_at, due_at, "
                "sent_at, run_id FROM messages "
                "WHERE user_id=? AND character_id=? AND sequence_no<? ORDER BY sequence_no DESC LIMIT ?",
                (user_id, character_id, before or 2**62, PAGE),
            ).fetchall()
        return [row_dict(row, "metadata") for row in reversed(rows)]

    @router.post("/memory/search")
    def memory_search(body: MemorySearch):
        """What recall finds for this contact now, as the reply model would get it."""
        conversation = chat_service.conversation(body.character_id, body.user_id)
        # On a copy of the draws, so that looking leaves the next reply's draw as it would be.
        rng = random.Random()
        rng.setstate(harness.random.getstate())
        tools = chat_service.tools(conversation, chat_service.compose(conversation, rng)[0])
        params = body.model_dump(include={"keywords", "people", "start", "end"})
        return {
            "result": tools.run("recall", json.dumps(params, ensure_ascii=False)),
            "keys": tools.calls[-1]["keys"],
        }

    @router.get("/memory/facts")
    def list_memory(user_id: str, character_id: str):
        """What the clone remembers of its online chats with this user, newest first."""
        with harness.store.connect(write=False) as db:
            pair(db, character_id, user_id)
            return memory.list_facts(db, user_id, character_id)

    @router.post("/memory/facts")
    def add_memory(body: NewMemory):
        with harness.store.connect() as db:
            pair(db, body.character_id, body.user_id)
            return memory.add_fact(
                db,
                body.user_id,
                body.character_id,
                body.subject_type,
                body.value,
                body.sensitivity,
                harness.now_iso(),
            )

    @router.patch("/memory/facts/{memory_id}")
    def edit_memory(memory_id: str, body: MemoryEdit):
        with harness.store.connect() as db:
            memory_or_404(db, memory_id)
            return memory.edit_fact(db, memory_id, body.model_dump(exclude_none=True), harness.now_iso())

    @router.delete("/memory/facts/{memory_id}")
    def delete_memory(memory_id: str):
        with harness.store.connect() as db:
            memory_or_404(db, memory_id)
            memory.delete_fact(db, memory_id, harness.now_iso())
        return {"ok": True}

    @router.get("/memory/status")
    def memory_status(character_id: str):
        """The clone's next scheduled tidy-up (a pair still chatting then is tidied once quiet) and its latest
        extraction jobs."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            jobs = db.execute(
                "SELECT id, user_id, status, attempts, max_attempts, run_after, error_code, result, created_at, "
                "completed_at FROM memory_jobs WHERE character_id=? ORDER BY created_at DESC LIMIT ?",
                (character_id, PAGE),
            ).fetchall()
        return {
            "next_dream_at": iso(tasks.BodyClock(harness, character_id).next_dream()),
            "jobs": [row_dict(row, "result") for row in jobs],
        }

    return router
