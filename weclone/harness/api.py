"""The harness's REST routes under /api/v1, behind the shared password like every /api route.

Handlers are plain functions, so FastAPI runs them in its thread pool and a database operation or a model call never
blocks the event loop. The router's lifespan runs the clones' body clocks while the server is up.
"""

import asyncio
import contextlib
import json
import random
from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from weclone.data.agent.visibility import LEVELS
from weclone.harness import characters, memory, tasks
from weclone.harness.chat import ChatService, pair
from weclone.harness.clock import iso
from weclone.harness.db import row_dict
from weclone.harness.runtime import Harness
from weclone.server.errors import ApiError

PAGE = 50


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
    @contextlib.asynccontextmanager
    async def lifespan(_app):
        await asyncio.to_thread(tasks.recover, harness)
        clocks = asyncio.create_task(tasks.run_clocks(harness))
        try:
            yield
        finally:
            clocks.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await clocks

    router = APIRouter(prefix="/api/v1", lifespan=lifespan)
    chat_service = ChatService(harness)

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

    def known_contact(db, contact_key: str) -> None:
        """A contact key some clone's library holds."""
        for character in characters.list_characters(db):
            library = harness.libraries.active(db, character["id"])
            if library and library.query("SELECT 1 FROM contacts WHERE contact_key=?", (contact_key,)):
                return
        raise ApiError(404, "contact_not_found", "画像里没有这个联系人")

    @router.get("/characters")
    def list_characters():
        with harness.store.connect(write=False) as db:
            return characters.list_characters(db)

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
        """The contacts of the clone's library, with the users bound to each."""
        with harness.store.connect(write=False) as db:
            character_or_404(db, character_id)
            library = harness.libraries.active(db, character_id)
            bound: dict[str, list[str]] = {}
            for row in db.execute(
                "SELECT id, contact_key FROM users WHERE contact_key IS NOT NULL AND deleted_at IS NULL"
            ):
                bound.setdefault(row["contact_key"], []).append(row["id"])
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
            }
            for row in rows
        ]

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
            characters.bind_contact(db, user_id, body.contact_key, harness.now_iso())
            return characters.get_user(db, user_id)

    @router.patch("/users/{user_id}/state")
    def edit_state(user_id: str, body: StateEdit):
        changes = body.model_dump(exclude_none=True, exclude={"character_id"})
        with harness.store.connect() as db:
            user_or_404(db, user_id)
            character_or_404(db, body.character_id)
            return characters.update_state(db, user_id, body.character_id, changes, harness.now_iso())

    @router.post("/chat")
    def chat(body: ChatRequest):
        return chat_service.chat(body.user_id, body.character_id, body.message)

    @router.get("/chat/messages")
    def chat_messages(user_id: str, character_id: str, before: int | None = None):
        """A page of the pair's messages, oldest first, before a sequence number."""
        with harness.store.connect(write=False) as db:
            pair(db, character_id, user_id)
            rows = db.execute(
                "SELECT id, sequence_no, author, content, status, created_at, sent_at, run_id FROM messages "
                "WHERE user_id=? AND character_id=? AND sequence_no<? ORDER BY sequence_no DESC LIMIT ?",
                (user_id, character_id, before or 2**62, PAGE),
            ).fetchall()
        return [row_dict(row) for row in reversed(rows)]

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
