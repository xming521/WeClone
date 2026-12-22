"""The chat module: a message in, the clone's reply out.

    [operation 1] store the contact's message, read the conversation
    PromptBuilder: blocks 1-7
    reply model, with at most two rounds of tools
    [operation 2] store the run and the clone's messages

`make` is the part in the middle, shared by /api/v1/chat and the interaction layer, which store it differently.
/chat is the owner trying the clone on the web: it answers at once, whatever the pair's reply mode, with the
disclosure tier of the user it speaks as. Each operation is one business-database transaction; the model is called
between them, outside any.
"""

import random
import sqlite3
from dataclasses import dataclass

from loguru import logger

from weclone.harness import characters, context, frequency, prompt, reply, style
from weclone.harness.db import dumps, new_id
from weclone.harness.runtime import Harness
from weclone.harness.tools import Tools
from weclone.prompts.harness import PROMPT_VERSION
from weclone.server.errors import ApiError


def insert_message(
    db: sqlite3.Connection,
    *,
    user_id: str,
    character_id: str,
    author: str,
    content: str,
    status: str,
    now: str,
    run_id: str | None = None,
    sent_at: str | None = None,
    model_name: str | None = None,
    channel_id: str | None = None,
    kind: str = "text",
    platform_message_id: str | None = None,
    reply_address: str | None = None,
    due_at: str | None = None,
    metadata: dict | None = None,
) -> dict:
    sequence = db.execute(
        "SELECT COALESCE(MAX(sequence_no), 0) + 1 FROM messages WHERE user_id=? AND character_id=?",
        (user_id, character_id),
    ).fetchone()[0]
    message_id = new_id()
    db.execute(
        "INSERT INTO messages (id, user_id, character_id, sequence_no, content, channel_id, author, kind, "
        "platform_message_id, reply_address, run_id, due_at, sent_at, status, model_name, metadata, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            message_id,
            user_id,
            character_id,
            sequence,
            content,
            channel_id,
            author,
            kind,
            platform_message_id,
            reply_address,
            run_id,
            due_at,
            sent_at,
            status,
            model_name,
            dumps(metadata or {}),
            now,
        ),
    )
    db.execute(
        "UPDATE user_character_states SET message_count=message_count+1, "
        "inbound_version=inbound_version+?, updated_at=? WHERE user_id=? AND character_id=?",
        (int(author == "contact"), now, user_id, character_id),
    )
    return dict(db.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone())


def pair(db: sqlite3.Connection, character_id: str, user_id: str) -> tuple[dict, dict]:
    character = characters.get_character(db, character_id)
    if character is None:
        raise ApiError(404, "character_not_found", "分身不存在")
    user = characters.get_user(db, user_id)
    if user is None:
        raise ApiError(404, "user_not_found", "用户不存在")
    return character, user


def failure(result: reply.Reply) -> str:
    if result.unavailable:
        return result.unavailable
    return "generation_failed" if result.error else "empty_reply"


@dataclass
class Made:
    """A reply as the model made it, before it is stored: what went into it and what came out."""

    built: prompt.Prompt
    drawn: dict | None
    group: str | None
    result: reply.Reply  # the last generation
    lines: list[str]
    calls: list[dict]
    returned: list[list[tuple[str, str]]]  # what each call returned, as (key, text) items
    usage: dict  # of every generation
    regenerations: int
    # A reply that read out the rules twice: the owner sees it before it goes.
    leaked: bool
    started: str
    pending: list[str]  # ids of the contact's messages it answers
    inbound_version: int
    snapshot_id: str | None
    plugins: dict[str, str]  # the plugins on, with their versions

    @property
    def decision(self) -> str | None:
        if self.result.handoff is not None:
            return "hand_to_owner"
        return "reply" if self.lines else None

    @property
    def status(self) -> str:
        """pending_approval for a reply handed to the owner or reading out the rules, done for one to send, failed
        when nothing came out."""
        if self.decision is None:
            return "failed"
        return "pending_approval" if self.decision == "hand_to_owner" or self.leaked else "done"

    @property
    def review(self) -> str | None:
        """Why the owner sees the reply before it goes, if they must whatever the pair's reply mode."""
        if self.decision == "hand_to_owner":
            return "handoff"
        return "leak" if self.leaked else None

    @property
    def error_code(self) -> str | None:
        return failure(self.result) if self.decision is None else None

    @property
    def shape(self) -> dict | None:
        if not self.lines:
            return None
        return {**({"group": self.group} if self.group else {}), **frequency.measure(self.lines)}

    def columns(self, finished: str) -> dict:
        """The run's columns for this generation."""
        return {
            "input_message_ids": dumps(self.pending),
            "inbound_version": self.inbound_version,
            "decision": self.decision,
            "review_reason": self.review,
            "handoff_reason": self.result.handoff,
            "raw_output": self.result.text,
            "generation_started_at": self.started,
            "generation_finished_at": finished,
            "error_code": self.error_code,
            "prompt_version": PROMPT_VERSION,
            "snapshot_id": self.snapshot_id,
            "block_chars": dumps(self.built.blocks),
            "tool_calls": dumps(self.calls),
            "shape_drawn": dumps(self.drawn) if self.drawn else None,
            "shape_actual": dumps(self.shape) if self.shape else None,
            "usage": dumps({**self.usage, "model": self.result.model}),
            "plugins": dumps(self.plugins),
        }


@dataclass
class Outcome:
    """A reply as made and stored: its run and the messages it sent; the rest is the Made's."""

    run_id: str
    made: Made
    sent: list[dict]

    def __getattr__(self, name):
        if name == "made":
            raise AttributeError(name)
        return getattr(self.made, name)


class ChatService:
    def __init__(self, harness: Harness):
        self.harness = harness

    def conversation(self, character_id: str, user_id: str, *, message: str | None = None):
        """Operation 1: the conversation, after storing the contact's message when there is one."""
        harness = self.harness
        with harness.store.connect() as db:
            # Taken once the write lock is held, so that times follow the order of writes and a tidy-up sees every
            # message said before its own time.
            now = harness.now_iso()
            character, user = pair(db, character_id, user_id)
            characters.state(db, user_id, character_id, now)
            if message is not None:
                insert_message(
                    db,
                    user_id=user_id,
                    character_id=character_id,
                    author="contact",
                    content=message,
                    status="received",
                    now=now,
                )
            return self.load(db, character, user, now)

    def load(self, db: sqlite3.Connection, character: dict, user: dict, now: str):
        harness = self.harness
        return context.load(db, harness.libraries, character, user, now, harness.zone, harness.args.prompt)

    def tools(self, conversation, built: prompt.Prompt) -> Tools:
        args = self.harness.args
        return Tools(
            conversation,
            args.tools,
            built.shown,
            args.prompt.total_chars - built.chars,
            self.harness.plugins.tools,
        )

    def compose(
        self, conversation, rng: random.Random | None = None, *, platform: str | None = None
    ) -> tuple[prompt.Prompt, dict | None, str | None]:
        """The prompt, with the owner's way of writing and, under frequency control, this reply's drawn shape, drawn
        with `rng` or the harness's; and the shape table's group the reply counts in, when there are tables."""
        args = self.harness.args.prompt
        drawn, lines = None, []
        table = style.stored(conversation.library, "shapes")
        group = frequency.group_of(table, conversation.contact_key) if table else None
        if args.frequency_control and table:
            taken = [bucket for counted, bucket in conversation.taken if counted == group]
            drawn = {
                "group": group,
                **frequency.draw(
                    table[group], frequency.left(table[group], taken), rng or self.harness.random
                ),
            }
            found = frequency.line(drawn)
            lines = [found] if found else []
        plugins = self.harness.plugins
        built = prompt.build(
            conversation,
            args,
            platform=platform,
            style=style.block(conversation.library, args),
            rules=plugins.rules,
            turn_lines=plugins.lines(conversation, prompt.local(conversation.now, conversation.zone)) + lines,
        )
        return built, drawn, group

    def generate(
        self, conversation, built: prompt.Prompt, cancelled=None
    ) -> tuple[reply.Reply, list[str], Tools]:
        """One reply from the backend of the settings: the model's result, its lines tidied as the owner ends them,
        and its tools with the calls it made."""
        tools = self.tools(conversation, built)
        args = self.harness.args
        if args.backend == "codex":
            result = self.harness.codex().generate(
                (conversation.user["id"], conversation.character["id"]),
                built,
                tools,
                max_rounds=args.tools.max_rounds,
                cancelled=cancelled,
            )
        else:
            try:
                client = self.harness.client("reply")
            except Exception as exc:
                logger.warning(f"回复模型不可用：{type(exc).__name__}: {exc}")
                return (
                    reply.Reply(error=f"{type(exc).__name__}: {exc}", unavailable="model_unavailable"),
                    [],
                    tools,
                )
            result = reply.generate(
                client,
                built.messages,
                tools,
                max_rounds=args.tools.max_rounds,
                model_config=conversation.character["model_config"],
                cancelled=cancelled,
            )
        if result.unavailable:
            logger.warning(f"回复模型不可用：{result.error}")
        marks = style.line_ends(conversation.library, self.harness.args.prompt)
        lines = [style.tidy(line, marks) for line in reply.split(result.text or "")]
        return result, [line for line in lines if line], tools

    def make(
        self, conversation, rng: random.Random | None = None, *, platform: str | None = None, cancelled=None
    ) -> Made:
        """The reply to the conversation's pending messages. A reply that reads out the rules is made once more;
        when that one does too, it is marked leaked. `cancelled` says when the reply is not wanted any more."""
        built, drawn, group = self.compose(conversation, rng, platform=platform)
        started = self.harness.now_iso()
        result, lines, tools = self.generate(conversation, built, cancelled)
        calls, returned = list(tools.calls), list(tools.returned)
        usage, regenerations, leaked = result.usage, 0, False
        if lines and result.handoff is None and reply.leaks(lines, built.guarded):
            regenerations = 1
            result, lines, tools = self.generate(conversation, built, cancelled)
            calls += tools.calls
            returned += tools.returned
            usage = {key: usage[key] + result.usage[key] for key in usage}
            leaked = bool(lines) and result.handoff is None and reply.leaks(lines, built.guarded)
        return Made(
            built=built,
            drawn=drawn,
            group=group,
            result=result,
            lines=lines,
            calls=calls,
            returned=returned,
            usage=usage,
            regenerations=regenerations,
            leaked=leaked,
            started=started,
            pending=[m["id"] for m in conversation.pending()],
            inbound_version=conversation.state["inbound_version"],
            snapshot_id=conversation.library.snapshot_id if conversation.library else None,
            plugins=self.harness.plugins.versions,
        )

    def chat(self, user_id: str, character_id: str, message: str) -> dict:
        """The contact's message and the clone's reply to it. A message that comes while the pair's last one is
        still being answered waits for that reply, then gets its own."""
        with self.harness.pair_lock(user_id, character_id):
            return self.answer(user_id, character_id, message)

    def answer(self, user_id: str, character_id: str, message: str) -> dict:
        outcome = self.respond(self.conversation(character_id, user_id, message=message))
        unavailable = outcome.result.unavailable
        if outcome.status == "failed" and unavailable:
            detail = {
                "model_unavailable": "模型服务还没配置好，请先在设置里填写",
                "codex_unavailable": "Codex 用不了，请在运行 WeClone 的电脑上安装并登录 Codex",
            }[unavailable]
            raise ApiError(503, unavailable, detail, run_id=outcome.run_id)
        if outcome.status == "failed":
            raise ApiError(502, "reply_failed", "分身这次没有回出来，请稍后再试", run_id=outcome.run_id)
        return {
            "run_id": outcome.run_id,
            "status": outcome.status,
            "handoff_reason": outcome.result.handoff,
            "messages": [
                {"id": m["id"], "content": m["content"], "sent_at": m["sent_at"]}
                for m in outcome.sent
                if m["sent_at"]
            ],
        }

    def respond(self, conversation, rng: random.Random | None = None) -> Outcome:
        """The reply to the conversation's pending messages, made, then stored at once as a run with the messages it
        sends (operation 2), as /chat answers. The frequency control draws with `rng` or the harness's."""
        harness = self.harness
        user_id, character_id = conversation.user["id"], conversation.character["id"]
        made = self.make(conversation, rng)
        run_id = new_id()
        with harness.store.connect() as db:
            finished = harness.now_iso()
            columns = {
                "id": run_id,
                "user_id": user_id,
                "character_id": character_id,
                "trigger": "inbound",
                "status": made.status,
                "regenerations": made.regenerations,
                **made.columns(finished),
                "created_at": made.started,
                "updated_at": finished,
            }
            db.execute(
                f"INSERT INTO reply_runs ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
                tuple(columns.values()),
            )
            sent = []
            if made.decision == "reply":
                sent = [
                    insert_message(
                        db,
                        user_id=user_id,
                        character_id=character_id,
                        author="clone",
                        content=line,
                        status="pending_approval" if made.leaked else "sent",
                        now=finished,
                        run_id=run_id,
                        sent_at=None if made.leaked else finished,
                        model_name=made.result.model,
                    )
                    for line in made.lines
                ]
        return Outcome(run_id=run_id, made=made, sent=sent)
