"""The chat module: a message in, the clone's reply out, for /api/v1/chat.

    [operation 1] store the contact's message, read the conversation
    PromptBuilder: blocks 1-7
    reply model, with at most two rounds of tools
    [operation 2] store the run and the clone's messages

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
) -> dict:
    sequence = db.execute(
        "SELECT COALESCE(MAX(sequence_no), 0) + 1 FROM messages WHERE user_id=? AND character_id=?",
        (user_id, character_id),
    ).fetchone()[0]
    message_id = new_id()
    db.execute(
        "INSERT INTO messages (id, user_id, character_id, sequence_no, content, author, status, run_id, sent_at, "
        "model_name, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            message_id,
            user_id,
            character_id,
            sequence,
            content,
            author,
            status,
            run_id,
            sent_at,
            model_name,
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


@dataclass
class Outcome:
    """A reply as made and stored: its run, the messages it sent, and what went into it."""

    run_id: str
    status: str
    decision: str | None
    lines: list[str]
    sent: list[dict]
    built: prompt.Prompt
    result: reply.Reply  # the last generation
    calls: list[dict]
    returned: list[list[tuple[str, str]]]  # what each call returned, as (key, text) items
    usage: dict  # of every generation
    regenerations: int
    drawn: dict | None
    shape: dict | None
    error_code: str | None


def failure(result: reply.Reply) -> str:
    if result.unavailable:
        return "model_unavailable"
    return "generation_failed" if result.error else "empty_reply"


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
            return context.load(
                db, harness.libraries, character, user, now, harness.zone, harness.args.prompt
            )

    def tools(self, conversation, built: prompt.Prompt) -> Tools:
        args = self.harness.args
        return Tools(conversation, args.tools, built.shown, args.prompt.total_chars - built.chars)

    def compose(
        self, conversation, rng: random.Random | None = None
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
        built = prompt.build(
            conversation, args, style=style.block(conversation.library, args), turn_lines=lines
        )
        return built, drawn, group

    def generate(self, conversation, built: prompt.Prompt) -> tuple[reply.Reply, list[str], Tools]:
        """One reply: the model's result, its lines tidied as the owner ends them, and its tools with the calls it
        made."""
        tools = self.tools(conversation, built)
        try:
            client = self.harness.client("reply")
        except Exception as exc:
            logger.warning(f"回复模型不可用：{type(exc).__name__}: {exc}")
            return reply.Reply(error=f"{type(exc).__name__}: {exc}", unavailable=True), [], tools
        result = reply.generate(
            client,
            built.messages,
            tools,
            max_rounds=self.harness.args.tools.max_rounds,
            model_config=conversation.character["model_config"],
        )
        marks = style.line_ends(conversation.library, self.harness.args.prompt)
        lines = [style.tidy(line, marks) for line in reply.split(result.text or "")]
        return result, [line for line in lines if line], tools

    def chat(self, user_id: str, character_id: str, message: str) -> dict:
        """The contact's message and the clone's reply to it. A message that comes while the pair's last one is
        still being answered waits for that reply, then gets its own."""
        with self.harness.pair_lock(user_id, character_id):
            return self.answer(user_id, character_id, message)

    def answer(self, user_id: str, character_id: str, message: str) -> dict:
        outcome = self.respond(self.conversation(character_id, user_id, message=message))
        if outcome.status == "failed" and outcome.result.unavailable:
            raise ApiError(
                503, "model_unavailable", "模型服务还没配置好，请先在设置里填写", run_id=outcome.run_id
            )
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
        """The reply to the conversation's pending messages, made, then stored as a run with the messages it sends
        (operation 2). The frequency control draws with `rng` or the harness's."""
        harness = self.harness
        user_id, character_id = conversation.user["id"], conversation.character["id"]
        built, drawn, group = self.compose(conversation, rng)
        started = harness.now_iso()
        result, lines, tools = self.generate(conversation, built)
        calls, returned = list(tools.calls), list(tools.returned)
        usage, regenerations, leaked = result.usage, 0, False
        # A reply that reads out the rules is made once more; when that one does too, the owner sees it first.
        if lines and result.handoff is None and reply.leaks(lines, built.guarded):
            regenerations = 1
            result, lines, tools = self.generate(conversation, built)
            calls += tools.calls
            returned += tools.returned
            usage = {key: usage[key] + result.usage[key] for key in usage}
            leaked = bool(lines) and result.handoff is None and reply.leaks(lines, built.guarded)
        if result.handoff is not None:
            status, decision = "pending_approval", "hand_to_owner"
        elif lines:
            status, decision = ("pending_approval" if leaked else "done"), "reply"
        else:
            status, decision = "failed", None
        error_code = failure(result) if status == "failed" else None
        shape = {**({"group": group} if group else {}), **frequency.measure(lines)} if lines else None
        run_id = new_id()
        with harness.store.connect() as db:
            finished = harness.now_iso()
            db.execute(
                "INSERT INTO reply_runs (id, user_id, character_id, trigger, input_message_ids, inbound_version, "
                "status, decision, handoff_reason, raw_output, generation_started_at, generation_finished_at, "
                "regenerations, error_code, prompt_version, snapshot_id, block_chars, tool_calls, shape_drawn, "
                "shape_actual, usage, created_at, updated_at) "
                "VALUES (?, ?, ?, 'inbound', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    user_id,
                    character_id,
                    dumps([m["id"] for m in conversation.pending()]),
                    conversation.state["inbound_version"],
                    status,
                    decision,
                    result.handoff,
                    result.text,
                    started,
                    finished,
                    regenerations,
                    error_code,
                    PROMPT_VERSION,
                    conversation.library.snapshot_id if conversation.library else None,
                    dumps(built.blocks),
                    dumps(calls),
                    dumps(drawn) if drawn else None,
                    dumps(shape) if shape else None,
                    dumps({**usage, "model": result.model}),
                    started,
                    finished,
                ),
            )
            sent = []
            if decision == "reply":
                sent = [
                    insert_message(
                        db,
                        user_id=user_id,
                        character_id=character_id,
                        author="clone",
                        content=line,
                        status="pending_approval" if leaked else "sent",
                        now=finished,
                        run_id=run_id,
                        sent_at=None if leaked else finished,
                        model_name=result.model,
                    )
                    for line in lines
                ]
        return Outcome(
            run_id=run_id,
            status=status,
            decision=decision,
            lines=lines,
            sent=sent,
            built=built,
            result=result,
            calls=calls,
            returned=returned,
            usage=usage,
            regenerations=regenerations,
            drawn=drawn,
            shape=shape,
            error_code=error_code,
        )
