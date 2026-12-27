"""Runs: what a channel's contacts send, turned into the clone's replies at the owner's pace.

A run (reply_runs) answers everything the contact said that no reply has answered yet:

    waiting           the contact may still be typing; each new message redraws when the run starts and replies
    generating        the reply model is writing it
    pending_approval  for the owner: a draft of a pair in draft mode, a reply that repeats the rules, one handed to
                      the owner, which pauses the pair until handled, or one that could not be written or sent
    scheduled         its messages are planned, each with the time it is due
    sending           one of them is out and its ack awaited
    done, cancelled, failed

Under the `im` strategy a run starts once the contact has been quiet for the wait threshold and the first delay drawn
from the owner's rhythm, less the time a reply takes to write, has come. A message before anything of it went out
cancels it, and a new run is planned with everything said so far; after a few such regenerations the wait is the
contact's own longest pause between messages, nine times in ten. A message after some of it went out cancels the
rest. Under `immediate` (a channel that cannot push, or the owner's web user) a run starts at once, with no delay
between its messages, or after the pair's run still going, with everything that came during that one. A pair in
`draft` mode has no first delay either: the draft is for the owner, not yet a message.

A reply that could not be written is tried again a little later, then left to the owner. One written but not out when
its channel comes back much later is written again. What a contact said while the pair's replies were off is answered
once the owner turns them on, when it was said within the last day.

Gates no model is asked about: a pair in `off` mode is not answered, a pair with a reply handed to the owner waits for
the owner, and a pair that started as many runs within the last hour as the owner ever answered one contact in a
clock hour (times a margin) gets no more that hour. Messages a gate stops are stored all the same. The mode and the
pause are looked at when a message comes and again when its run starts, the mode once more as each message goes out,
since the owner may change it meanwhile. The owner's web user passes every gate.

A contact is told that they are talking to the clone (ai_notice.py): by a notice just before its first message to
them, or its first automatic one, and whenever they send the passphrase, which is answered at once, past every gate,
and starts no run.

Everything is in the business database and read again each time, so what is due is found by asking (`due`), a server
that stopped carries on when it starts, and the loop that drives it (loop.py) keeps nothing of its own. On a channel
that cannot push, a run more than EXPIRY_SECONDS late has nobody waiting for its answer and is dropped.
"""

import contextlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

from loguru import logger

from weclone.data.agent.chat_snapshot import SESSION_GAP_SECONDS
from weclone.harness import ai_notice, characters, history, reply
from weclone.harness.channels import registry
from weclone.harness.channels.hub import Hub
from weclone.harness.chat import ChatService, Made, insert_message, pair
from weclone.harness.clock import iso, parse
from weclone.harness.db import dumps, new_id, row_dict
from weclone.harness.interaction.timing import GENERATION_SECONDS, TIMED_RUNS, Rhythm
from weclone.server.errors import ApiError

# A message this late, after a restart or a channel's absence, does not go out as it was written: the most a first
# reply ever waits.
EXPIRY_SECONDS = SESSION_GAP_SECONDS
# A reply the model did not write is tried again a minute later, this many times in all: long enough for a short
# outage, which the model client's own retries, within seconds, do not outlast, and still the same talk.
ATTEMPTS = 3
ATTEMPT_GAP = timedelta(seconds=60)
HOUR = timedelta(hours=1)
OPEN = ("waiting", "generating", "scheduled", "sending")
BUSY = ("generating", "scheduled", "sending")
# A message of a run that went out, or may have.
OUT = ("sending", "sent", "unknown")
TEXT_CHARS = 4000
MAX_AGE_SECONDS = 365 * 24 * 3600


@dataclass
class Event:
    """A contact's message as an adapter sends it up."""

    user: str
    text: str
    kind: str = "text"
    message_id: str | None = None
    name: str | None = None
    reply_address: str | None = None
    quote: str | None = None
    # How long ago the contact sent it: long for one kept while WeClone was away. Told as an age, not a time, so that
    # the adapter's clock need not agree with WeClone's.
    seconds_ago: float = 0

    @classmethod
    def parse(cls, frame: dict) -> "Event":
        """ValueError when the frame is not a usable event."""

        def field(name: str, limit: int) -> str | None:
            value = frame.get(name)
            if value is None or value == "":
                return None
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError(f"{name} must be a string")
            value = str(value)
            if len(value) > limit:
                raise ValueError(f"{name} is too long")
            return value

        user = field("user_id", 200)
        if user is None:
            raise ValueError("user_id is required")
        kind = field("kind", 20) or "text"
        text = field("text", TEXT_CHARS) or ""
        if kind in ("text", "quote") and not text.strip():
            raise ValueError("A text message needs text")
        name = field("user_name", 200)
        ago = frame.get("seconds_ago") or 0
        if isinstance(ago, bool) or not isinstance(ago, (int, float)) or not 0 <= ago <= MAX_AGE_SECONDS:
            raise ValueError("seconds_ago must be a number of seconds")
        return cls(
            user=user,
            text=text,
            kind=kind,
            message_id=field("message_id", 200),
            name=name.strip()[:40] or None if name else None,
            reply_address=field("reply_address", 1000),
            quote=field("quote", TEXT_CHARS) if kind == "quote" else None,
            seconds_ago=ago,
        )


@dataclass
class Due:
    runs: list[str]
    messages: list[str]
    wake: datetime | None


class Interaction:
    def __init__(self, harness, service: ChatService | None = None, hub: Hub | None = None):
        self.harness = harness
        self.service = service or ChatService(harness)
        self.hub = hub or Hub()
        # Runs and messages the loop is working on, so that it takes each once.
        self._busy: set[str] = set()
        self._busy_lock = threading.Lock()
        self.waker = None

    def poke(self) -> None:
        """Wakes the loop to look again, from any thread."""
        if self.waker is not None:
            self.waker()

    def claim(self, item: str) -> bool:
        with self._busy_lock:
            if item in self._busy:
                return False
            self._busy.add(item)
            return True

    def release(self, item: str) -> None:
        with self._busy_lock:
            self._busy.discard(item)

    # What the owner's rhythm says.

    def rhythm(self, db: sqlite3.Connection, character_id: str) -> Rhythm:
        return Rhythm.of(self.harness.libraries.active(db, character_id))

    def generation_seconds(self, db: sqlite3.Connection, character_id: str) -> float:
        """How long a reply takes to write: the average of the clone's latest ones."""
        rows = db.execute(
            "SELECT generation_started_at, generation_finished_at FROM reply_runs WHERE character_id=? "
            "AND generation_finished_at IS NOT NULL AND error_code IS NULL "
            "ORDER BY generation_started_at DESC LIMIT ?",
            (character_id, TIMED_RUNS),
        ).fetchall()
        times = [(parse(r[1]) - parse(r[0])).total_seconds() for r in rows]
        return sum(times) / len(times) if times else GENERATION_SECONDS

    def strategy(self, db: sqlite3.Connection, channel_id: str | None) -> str:
        """The run's channel's strategy; the owner's web user is answered at once."""
        channel = registry.get(db, channel_id) if channel_id else None
        if channel is None:
            return "immediate"
        return registry.strategy(channel, self.harness.args.interaction.strategy)

    # Runs.

    @staticmethod
    def run(db: sqlite3.Connection, run_id: str) -> dict | None:
        return row_dict(db.execute("SELECT * FROM reply_runs WHERE id=?", (run_id,)).fetchone())

    @staticmethod
    def paused(db: sqlite3.Connection, user_id: str, character_id: str) -> bool:
        """Whether a reply the clone handed to the owner still waits for them."""
        return bool(
            db.execute(
                "SELECT 1 FROM reply_runs WHERE user_id=? AND character_id=? AND status='pending_approval' "
                "AND decision='hand_to_owner'",
                (user_id, character_id),
            ).fetchone()
        )

    @staticmethod
    def owner_spoke_at(db: sqlite3.Connection, user_id: str, character_id: str) -> str | None:
        """When the clone or the owner last said something to the contact."""
        return db.execute(
            "SELECT MAX(COALESCE(sent_at, created_at)) FROM messages WHERE user_id=? AND character_id=? "
            f"AND author!='contact' AND kind!='notice' AND status IN {history.SAID}",
            (user_id, character_id),
        ).fetchone()[0]

    @staticmethod
    def pending_ids(db: sqlite3.Connection, user_id: str, character_id: str) -> list[str]:
        """The contact's messages not answered yet."""
        rows = db.execute(
            "SELECT id, sent_at, created_at FROM messages WHERE user_id=? AND character_id=? AND author='contact' "
            "AND kind!='notice' AND status='received' AND sequence_no>? ORDER BY sequence_no",
            (user_id, character_id, history.answered_upto(db, user_id, character_id)),
        ).fetchall()
        return [row["id"] for row in history.unanswered(rows)]

    @staticmethod
    def heard_at(db: sqlite3.Connection, user_id: str, character_id: str) -> str | None:
        """When the contact's last message came."""
        return db.execute(
            "SELECT MAX(created_at) FROM messages WHERE user_id=? AND character_id=? AND author='contact' "
            "AND kind!='notice' AND status='received'",
            (user_id, character_id),
        ).fetchone()[0]

    def new_run(
        self,
        db: sqlite3.Connection,
        user_id: str,
        character_id: str,
        channel_id: str | None,
        now: str,
        *,
        regenerations: int,
    ) -> dict:
        run_id = new_id()
        state = characters.state(db, user_id, character_id, now)
        db.execute(
            "INSERT INTO reply_runs (id, user_id, character_id, channel_id, trigger, inbound_version, status, "
            "regenerations, created_at, updated_at) VALUES (?, ?, ?, ?, 'inbound', ?, 'waiting', ?, ?, ?)",
            (run_id, user_id, character_id, channel_id, state["inbound_version"], regenerations, now, now),
        )
        return self.run(db, run_id)

    def plan(
        self,
        db: sqlite3.Connection,
        run: dict,
        now: str,
        *,
        since: str | None = None,
        chatting: bool | None = None,
    ) -> None:
        """Sets when the run starts and when its first message is due, from `since`, the contact's last message or
        the owner's word to go again, `now` when not given: the first delay is drawn as while chatting when the clone
        or the owner spoke within an episode gap before, else as a cold start."""
        args = self.harness.args.interaction
        strategy = self.strategy(db, run["channel_id"])
        rhythm = self.rhythm(db, run["character_id"])
        at = parse(since or now)
        if strategy == "immediate" or args.latency == "fast" or self.mode(db, run, now) == "draft":
            delay = 0.0
        else:
            if chatting is None:
                spoke = self.owner_spoke_at(db, run["user_id"], run["character_id"])
                chatting = spoke is not None and (at - parse(spoke)).total_seconds() <= SESSION_GAP_SECONDS
            delay = rhythm.first_delay(chatting, self.harness.random)
        if strategy == "immediate":
            wait = 0.0
        elif run["regenerations"] < args.max_regenerations:
            wait = args.wait_seconds
        else:
            wait = rhythm.contact_gap_p90()
        heard = self.heard_at(db, run["user_id"], run["character_id"]) or now
        reply_at = at + timedelta(seconds=delay)
        start = max(
            parse(now),
            parse(heard) + timedelta(seconds=wait),
            reply_at - timedelta(seconds=self.generation_seconds(db, run["character_id"])),
        )
        state = characters.state(db, run["user_id"], run["character_id"], now)
        db.execute(
            "UPDATE reply_runs SET input_message_ids=?, inbound_version=?, delay_ms=?, reply_at=?, start_after=?, "
            "updated_at=? WHERE id=?",
            (
                dumps(self.pending_ids(db, run["user_id"], run["character_id"])),
                state["inbound_version"],
                round(delay * 1000),
                iso(reply_at),
                iso(start),
                now,
                run["id"],
            ),
        )

    def cancel(self, db: sqlite3.Connection, run: dict, reason: str, now: str) -> bool:
        """Drops what has not gone out of the run; whether some of it had. Said is said: that run is done, once the
        message still out is acked."""
        db.execute(
            "UPDATE messages SET status='cancelled' WHERE run_id=? AND status IN ('planned', 'pending_approval')",
            (run["id"],),
        )
        out = {
            row["status"]
            for row in db.execute(
                f"SELECT DISTINCT status FROM messages WHERE run_id=? AND status IN ({','.join('?' * len(OUT))})",
                (run["id"], *OUT),
            )
        }
        status = "sending" if "sending" in out else "done" if out else "cancelled"
        db.execute(
            "UPDATE reply_runs SET status=?, cancel_reason=?, updated_at=? WHERE id=?",
            (status, reason, now, run["id"]),
        )
        return bool(out)

    def settle(self, db: sqlite3.Connection, run_id: str, now: str) -> None:
        """A run whose messages are all through is done; left to the owner when none went out and one failed;
        cancelled when none went out at all."""
        run = self.run(db, run_id)
        if run is None or run["status"] not in ("scheduled", "sending"):
            return
        counts = dict(
            db.execute(
                "SELECT status, COUNT(*) FROM messages WHERE run_id=? GROUP BY status", (run_id,)
            ).fetchall()
        )
        if counts.get("planned") or counts.get("sending"):
            if run["status"] == "sending" and not counts.get("sending"):
                db.execute("UPDATE reply_runs SET status='scheduled', updated_at=? WHERE id=?", (now, run_id))
            return
        said = any(counts.get(s) for s in ("sent", "unknown"))
        if (
            counts.get("failed")
            and not said
            and run["cancel_reason"] is None
            and self.answers_later(db, run["channel_id"])
        ):
            db.execute(
                "UPDATE messages SET status='pending_approval', due_at=NULL WHERE run_id=? AND status='failed'",
                (run_id,),
            )
            self.leave(db, run, "send_failed", now)
            return
        status = "done" if said else "failed" if counts.get("failed") else "cancelled"
        db.execute(
            "UPDATE reply_runs SET status=?, error_code=CASE WHEN ?='failed' THEN 'send_failed' ELSE error_code END, "
            "updated_at=? WHERE id=?",
            (status, status, now, run_id),
        )

    @staticmethod
    def leave(db: sqlite3.Connection, run: dict, error: str, now: str) -> None:
        """Leaves a run that did not work out to the owner, as a draft with why."""
        db.execute(
            "UPDATE reply_runs SET status='pending_approval', review_reason=COALESCE(review_reason, 'draft'), "
            "error_code=?, updated_at=? WHERE id=?",
            (error, now, run["id"]),
        )

    def answers_later(self, db: sqlite3.Connection, channel_id: str | None) -> bool:
        """Whether a reply can still go out after the moment: not to the owner's web user, who has seen it fail, nor
        on a channel that cannot push."""
        channel = registry.get(db, channel_id) if channel_id else None
        return channel is not None and channel["can_push"]

    def failed(self, db: sqlite3.Connection, run: dict, error: str, now: str) -> None:
        """A run whose reply was not written: another one tries again, and the last one is left to the owner."""
        if not self.answers_later(db, run["channel_id"]):
            db.execute(
                "UPDATE reply_runs SET status='failed', error_code=?, updated_at=? WHERE id=?",
                (error, now, run["id"]),
            )
            return
        # The contact said nothing new between the attempts at one reply.
        tried = db.execute(
            "SELECT COUNT(*) FROM reply_runs WHERE user_id=? AND character_id=? AND inbound_version=? "
            "AND cancel_reason='retry'",
            (run["user_id"], run["character_id"], run["inbound_version"]),
        ).fetchone()[0]
        # Without a model service, or Codex, trying again is no use until the owner sets it up.
        if tried + 1 >= ATTEMPTS or error in ("model_unavailable", "codex_unavailable"):
            self.leave(db, run, error, now)
            return
        db.execute(
            "UPDATE reply_runs SET status='cancelled', cancel_reason='retry', error_code=?, updated_at=? WHERE id=?",
            (error, now, run["id"]),
        )
        new = self.new_run(
            db,
            run["user_id"],
            run["character_id"],
            run["channel_id"],
            now,
            regenerations=run["regenerations"],
        )
        start = iso(parse(now) + ATTEMPT_GAP)
        db.execute(
            "UPDATE reply_runs SET input_message_ids=?, delay_ms=?, reply_at=?, start_after=? WHERE id=?",
            (run["input_message_ids"], run["delay_ms"], run["reply_at"], start, new["id"]),
        )

    def outdate(self, db: sqlite3.Connection, user_id: str, character_id: str, now: str) -> int:
        """Drops the pair's drafts still waiting for the owner, as a newer run answers what they were to answer; how
        many regenerations that run starts with."""
        regenerations = 0
        for draft in db.execute(
            "SELECT * FROM reply_runs WHERE user_id=? AND character_id=? AND status='pending_approval'",
            (user_id, character_id),
        ).fetchall():
            if not self.cancel(db, dict(draft), "stale", now):
                regenerations = max(regenerations, draft["regenerations"] + 1)
        return regenerations

    def admit(
        self, db: sqlite3.Connection, channel: dict, user_id: str, character_id: str, now: str
    ) -> str | None:
        """The run that answers the message just stored, planned again or new; None when a gate stops it."""
        state = characters.state(db, user_id, character_id, now)
        if state["reply_mode"] == "off" or self.paused(db, user_id, character_id):
            return None
        strategy = registry.strategy(channel, self.harness.args.interaction.strategy)
        # A draft still waiting is out of date now: made again with this message.
        regenerations = self.outdate(db, user_id, character_id, now)
        active = row_dict(
            db.execute(
                f"SELECT * FROM reply_runs WHERE user_id=? AND character_id=? AND status IN "
                f"({','.join('?' * len(OPEN))}) ORDER BY created_at DESC LIMIT 1",
                (user_id, character_id, *OPEN),
            ).fetchone()
        )
        if active is not None and active["status"] == "waiting":
            self.plan(db, active, now)
            return active["id"]
        if active is not None and strategy == "im":
            if not self.cancel(db, active, "new_message", now):
                regenerations = max(regenerations, active["regenerations"] + 1)
        run = self.new_run(db, user_id, character_id, channel["id"], now, regenerations=regenerations)
        self.plan(db, run, now)
        return run["id"]

    @contextlib.contextmanager
    def turning_on(self, db: sqlite3.Connection, user_id: str, now: str):
        """Around a change of a user's settings: a pair whose replies it turns on is answered what it said lately."""
        off = "SELECT character_id FROM user_character_states WHERE user_id=? AND reply_mode='off'"
        before = {row["character_id"] for row in db.execute(off, (user_id,))}
        yield
        for character_id in before - {row["character_id"] for row in db.execute(off, (user_id,))}:
            self.catch_up(db, user_id, character_id, now)

    def catch_up(self, db: sqlite3.Connection, user_id: str, character_id: str, now: str) -> None:
        """Plans the answer to what the contact said while the pair's replies were off, as if they had been on when
        its last message came, unless that was so long ago that going through the contacts would fill the drafts with
        old chats. A run or a draft still there goes on by itself, and a channel that cannot push had to answer as the
        message came."""
        ids = self.pending_ids(db, user_id, character_id)
        unfinished = (*OPEN, "pending_approval")
        if (
            not ids
            or db.execute(
                "SELECT 1 FROM reply_runs WHERE user_id=? AND character_id=? AND status IN "
                f"({','.join('?' * len(unfinished))})",
                (user_id, character_id, *unfinished),
            ).fetchone()
        ):
            return
        last = db.execute("SELECT channel_id, created_at FROM messages WHERE id=?", (ids[-1],)).fetchone()
        if (
            not self.answers_later(db, last["channel_id"])
            or parse(last["created_at"]) < parse(now) - history.DEALT_WITH
        ):
            return
        run = self.new_run(db, user_id, character_id, last["channel_id"], now, regenerations=0)
        self.plan(db, run, now, since=last["created_at"])

    # A channel's messages coming in.

    def hello(self, channel_id: str, platform: str, can_push: bool) -> dict | None:
        with self.harness.store.connect() as db:
            return registry.update(
                db, channel_id, {"platform": platform, "can_push": int(can_push)}, self.harness.now_iso()
            )

    def disable(self, channel_id: str) -> None:
        """Stops a channel: its token no longer connects, and what has not gone out through it, drafts included, is
        dropped. Its chats stay."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            registry.disable(db, channel_id, now)
            unfinished = (*OPEN, "pending_approval")
            for run in db.execute(
                f"SELECT * FROM reply_runs WHERE channel_id=? AND status IN ({','.join('?' * len(unfinished))})",
                (channel_id, *unfinished),
            ).fetchall():
                self.cancel(db, dict(run), "channel_gone", now)
            db.execute(
                "UPDATE messages SET status='cancelled' WHERE channel_id=? AND kind='notice' AND status='planned'",
                (channel_id,),
            )
        self.hub.drop(channel_id)
        self.poke()

    def user_of(self, db: sqlite3.Connection, channel: dict, event: Event, now: str) -> dict:
        """The user the platform account is, made the first time it writes."""
        external = registry.external_id(channel["platform"], event.user)
        row = db.execute("SELECT * FROM users WHERE external_id=?", (external,)).fetchone()
        if row is None:
            return characters.create_user(db, now, nickname=event.name, external_id=external)
        if event.name and row["nickname"] != event.name:
            db.execute("UPDATE users SET nickname=?, updated_at=? WHERE id=?", (event.name, now, row["id"]))
        return dict(row)

    def receive(self, channel_id: str, event: Event) -> dict | None:
        """Stores a contact's message once, however often it is sent up, and plans the run that answers it, or the
        answer itself when it is the passphrase of someone the clone talks to. None when the channel is gone or has
        not said hello."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            channel = registry.get(db, channel_id)
            if channel is None or not channel["platform"]:
                return None
            if event.message_id is not None:
                found = db.execute(
                    "SELECT id FROM messages WHERE channel_id=? AND platform_message_id=?",
                    (channel_id, event.message_id),
                ).fetchone()
                if found is not None:
                    return {"message_id": found["id"], "duplicate": True, "run_id": None, "answering": False}
            user = self.user_of(db, channel, event, now)
            mode = characters.state(db, user["id"], channel["character_id"], now)["reply_mode"]
            last_said = ai_notice.last_said_at(db, user["id"], channel["character_id"])
            # Someone the clone never talked to is not told that the owner has one.
            identify = (
                event.kind == "text"
                and ai_notice.is_passphrase(event.text)
                and (
                    mode != "off"
                    or last_said is not None
                    or ai_notice.told(db, user["id"], channel["character_id"], channel_id, mode)
                )
            )
            message = insert_message(
                db,
                user_id=user["id"],
                character_id=channel["character_id"],
                author="contact",
                content=event.text,
                status="received",
                now=now,
                sent_at=iso(parse(now) - timedelta(seconds=event.seconds_ago)),
                channel_id=channel_id,
                kind=ai_notice.KIND if identify else event.kind,
                platform_message_id=event.message_id,
                reply_address=event.reply_address,
                metadata={"quote": event.quote} if event.quote else None,
            )
            run_id = None
            if identify:
                insert_message(
                    db,
                    user_id=user["id"],
                    character_id=channel["character_id"],
                    author="clone",
                    content=ai_notice.answer(
                        mode,
                        last_said,
                        parse(now),
                        self.harness.zone,
                        ai_notice.chat_language(db, user["id"], channel["character_id"]),
                    ),
                    status="planned",
                    now=now,
                    channel_id=channel_id,
                    kind=ai_notice.KIND,
                    due_at=now,
                    metadata={"reply_mode": mode, "in_reply_to": event.message_id},
                )
            else:
                run_id = self.admit(db, channel, user["id"], channel["character_id"], now)
        self.poke()
        return {
            "message_id": message["id"],
            "duplicate": False,
            "run_id": run_id,
            "answering": identify or run_id is not None,
        }

    # What the loop does.

    def due(self) -> Due:
        """The runs to start and the messages to send now, and when something is next due. A run waits for the
        pair's run still going; a message waits for the one before it in its run, for a notice to the contact that is
        out, and for its channel."""
        with self.harness.store.connect(write=False) as db:
            now = self.harness.now_iso()
            runs = [
                row["id"]
                for row in db.execute(
                    "SELECT r.id FROM reply_runs r WHERE r.status='waiting' AND r.start_after<=? AND NOT EXISTS "
                    "(SELECT 1 FROM reply_runs o WHERE o.user_id=r.user_id AND o.character_id=r.character_id "
                    f"AND o.status IN ({','.join('?' * len(BUSY))})) ORDER BY r.start_after",
                    (now, *BUSY),
                )
            ]
            messages = [
                row["id"]
                for row in db.execute(
                    "SELECT m.id, m.channel_id FROM messages m WHERE m.status='planned' AND m.due_at<=? "
                    "AND NOT EXISTS (SELECT 1 FROM messages o WHERE o.run_id=m.run_id AND (o.status='sending' "
                    "OR (o.status='planned' AND o.sequence_no<m.sequence_no))) "
                    "AND NOT EXISTS (SELECT 1 FROM messages n WHERE n.user_id=m.user_id "
                    "AND n.character_id=m.character_id AND n.kind='notice' AND n.status='sending') "
                    "ORDER BY m.due_at",
                    (now,),
                )
                if row["channel_id"] is None or self.hub.connected(row["channel_id"])
            ]
            later = db.execute(
                "SELECT MIN(t) FROM (SELECT MIN(start_after) AS t FROM reply_runs WHERE status='waiting' "
                "AND start_after>? UNION ALL SELECT MIN(due_at) FROM messages WHERE status='planned' AND due_at>?)",
                (now, now),
            ).fetchone()[0]
        return Due(runs, messages, parse(later) if later else None)

    def stopped(self, db: sqlite3.Connection, run: dict, now: str) -> str | None:
        """The gate that stops a run about to start, if one does."""
        user_id, character_id = run["user_id"], run["character_id"]
        if characters.state(db, user_id, character_id, now)["reply_mode"] == "off":
            return "reply_off"
        if self.paused(db, user_id, character_id):
            return "paused"
        cap = self.rhythm(db, character_id).hourly_cap(self.harness.args.interaction.hourly_runs_factor)
        # The attempts at one reply count once.
        started = db.execute(
            "SELECT COUNT(*) FROM reply_runs WHERE user_id=? AND character_id=? AND generation_started_at>=? "
            "AND cancel_reason IS NOT 'retry'",
            (user_id, character_id, iso(parse(now) - HOUR)),
        ).fetchone()[0]
        if started >= cap:
            logger.warning(f"一个联系人这一小时的回复已到上限 {cap} 次，先不回")
            return "hourly_cap"
        return None

    def start(self, run_id: str):
        """Operation 1 of a run: its gates, then the conversation it answers. None when it is not to go on."""
        harness = self.harness
        with harness.store.connect() as db:
            now = harness.now_iso()
            run = self.run(db, run_id)
            if run is None or run["status"] != "waiting":
                return None
            late = parse(run["start_after"]) < parse(now) - timedelta(seconds=EXPIRY_SECONDS)
            if late and run["channel_id"] is not None and not self.answers_later(db, run["channel_id"]):
                self.cancel(db, run, "expired", now)
                return None
            user_id, character_id = run["user_id"], run["character_id"]
            stopped = self.stopped(db, run, now) if run["channel_id"] is not None else None
            if stopped is not None:
                self.cancel(db, run, stopped, now)
                return None
            # The reply this run waited for may have become a draft meanwhile.
            self.outdate(db, user_id, character_id, now)
            db.execute(
                "UPDATE reply_runs SET status='generating', generation_started_at=?, updated_at=? WHERE id=?",
                (now, now, run_id),
            )
            character, user = pair(db, character_id, user_id)
            conversation = self.service.load(db, character, user, now)
            channel = registry.get(db, run["channel_id"]) if run["channel_id"] else None
        return conversation, (channel["platform"] if channel else None)

    def generate(self, run_id: str) -> None:
        """Makes a run's reply, one pair's runs one at a time, and stores it. A run that breaks down on the way counts
        as one whose reply was not written, so that the pair's next one does not wait for it."""
        harness = self.harness
        with harness.store.connect(write=False) as db:
            run = self.run(db, run_id)
        if run is None or run["status"] != "waiting":
            return
        with harness.pair_lock(run["user_id"], run["character_id"]):
            try:
                started = self.start(run_id)
                if started is None:
                    return
                conversation, platform = started
                if not conversation.pending():
                    with harness.store.connect() as db:
                        self.cancel(db, run, "nothing_to_answer", harness.now_iso())
                    return
                made = self.service.make(
                    conversation, platform=platform, cancelled=lambda: self.cancelled(run_id)
                )
                self.store(run_id, made)
            except Exception:
                with harness.store.connect() as db:
                    run = self.run(db, run_id)
                    if run["status"] in ("waiting", "generating"):
                        self.failed(db, run, "generation_failed", harness.now_iso())
                raise
        self.poke()

    @staticmethod
    def mode(db: sqlite3.Connection, run: dict, now: str) -> str:
        """The reply mode a run's messages go out under: the pair's, or auto for the owner's web user, who is the
        owner trying the clone."""
        if run["channel_id"] is None:
            return "auto"
        return characters.state(db, run["user_id"], run["character_id"], now)["reply_mode"]

    def cancelled(self, run_id: str) -> bool:
        """Whether the run stopped generating meanwhile, as when the contact wrote again."""
        with self.harness.store.connect(write=False) as db:
            run = self.run(db, run_id)
        return run is None or run["status"] != "generating"

    def times(self, db: sqlite3.Connection, run: dict, lines: list[str], first: datetime) -> list[str]:
        """Due times of a run's messages: the first at `first`, each next one a gap drawn by its length later,
        none for a run answered at once or under the fast latency."""
        fast = (
            self.strategy(db, run["channel_id"]) == "immediate"
            or self.harness.args.interaction.latency == "fast"
        )
        rhythm = self.rhythm(db, run["character_id"])
        found, at = [], first
        for index, line in enumerate(lines):
            if index and not fast:
                at += timedelta(seconds=rhythm.gap(line, self.harness.random))
            found.append(iso(at))
        return found

    def store(self, run_id: str, made: Made) -> None:
        """Operation 2: the run with what it made, and its messages, planned or waiting for the owner. A run
        cancelled while it was written keeps what it made, for the record, and sends nothing."""
        harness = self.harness
        with harness.store.connect() as db:
            now = harness.now_iso()
            run = self.run(db, run_id)
            columns = {**made.columns(now), "regenerations": run["regenerations"] + made.regenerations}
            if run["status"] == "generating":
                mode = self.mode(db, run, now)
                review, cancel = made.review, None
                if made.decision is None:
                    status = "generating"  # Until `failed` settles it, below.
                elif review is not None:
                    status = "pending_approval"
                elif mode == "draft":
                    status, review = "pending_approval", "draft"
                elif mode == "off":
                    status, cancel = "cancelled", "reply_off"
                else:
                    status = "scheduled"
                columns.update(status=status, review_reason=review, cancel_reason=cancel)
            assignments = ", ".join(f"{key}=?" for key in columns)
            db.execute(
                f"UPDATE reply_runs SET {assignments}, updated_at=? WHERE id=?",
                (*columns.values(), now, run_id),
            )
            if run["status"] == "generating" and made.decision is None:
                self.failed(db, self.run(db, run_id), made.error_code, now)
                return
            if run["status"] != "generating" or made.decision != "reply" or columns["status"] == "cancelled":
                return
            due = [None] * len(made.lines)
            if columns["status"] == "scheduled":
                due = self.times(db, run, made.lines, max(parse(run["reply_at"]), parse(now)))
            for line, at in zip(made.lines, due):
                insert_message(
                    db,
                    user_id=run["user_id"],
                    character_id=run["character_id"],
                    author="clone",
                    content=line,
                    status="planned" if at else "pending_approval",
                    now=now,
                    run_id=run_id,
                    channel_id=run["channel_id"],
                    due_at=at,
                    model_name=made.result.model,
                )

    def take(self, message_id: str) -> dict | None:
        """A due message, marked sending, as the send frame for its channel; None when it is not to go out now.
        A message of the owner's web user has nowhere to go: it is sent once due. One too late does not go out as it
        was written (`late`). When the owner has turned the pair's replies off since it was written, what is left of
        its run is dropped, and when they have switched to drafts, it becomes one; what the owner approved goes out
        all the same. The frame is of the notice first when the contact is still to be told that this is the clone,
        and the message itself stays due."""
        harness = self.harness
        with harness.store.connect() as db:
            now = harness.now_iso()
            message = db.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
            if message is None or message["status"] != "planned":
                return None
            if message["kind"] == ai_notice.KIND:
                return self.take_answer(db, message, now)
            run = self.run(db, message["run_id"])
            if message["channel_id"] is None:
                db.execute("UPDATE messages SET status='sent', sent_at=? WHERE id=?", (now, message_id))
                self.settle(db, run["id"], now)
                return None
            if parse(message["due_at"]) < parse(now) - timedelta(seconds=EXPIRY_SECONDS):
                self.late(db, run, now)
                return None
            mode = self.mode(db, run, now) if run["review_reason"] is None else "auto"
            if mode == "off":
                self.cancel(db, run, "reply_off", now)
                return None
            if mode == "draft":
                self.hold(db, run, now)
                return None
            channel = registry.get(db, message["channel_id"])
            if channel is None or not self.hub.connected(channel["id"]):
                return None
            ids = json.loads(run["input_message_ids"] or "[]")
            answered = db.execute(
                f"SELECT platform_message_id FROM messages WHERE id IN ({','.join('?' * len(ids))}) "
                "AND platform_message_id IS NOT NULL ORDER BY sequence_no DESC LIMIT 1",
                ids,
            ).fetchone()
            in_reply_to = answered[0] if answered else None
            user_id, character_id = message["user_id"], message["character_id"]
            mode = characters.state(db, user_id, character_id, now)["reply_mode"]
            if (
                message["author"] == "clone"
                and channel["ai_notice"]
                and not ai_notice.told(db, user_id, character_id, channel["id"], mode)
            ):
                notice = insert_message(
                    db,
                    user_id=user_id,
                    character_id=character_id,
                    author="clone",
                    content=ai_notice.notice(mode, ai_notice.chat_language(db, user_id, character_id)),
                    status="planned",
                    now=now,
                    channel_id=channel["id"],
                    kind=ai_notice.KIND,
                    metadata={"reply_mode": mode, "before_run": run["id"]},
                )
                return self.out(db, notice, channel, now, in_reply_to, more=True)
            more = db.execute(
                "SELECT 1 FROM messages WHERE run_id=? AND status='planned' AND id!=?",
                (run["id"], message_id),
            ).fetchone()
            db.execute(
                "UPDATE reply_runs SET status='sending', updated_at=? WHERE id=? AND status='scheduled'",
                (now, run["id"]),
            )
            return self.out(db, message, channel, now, in_reply_to, more=bool(more))

    def take_answer(self, db: sqlite3.Connection, message: sqlite3.Row, now: str) -> dict | None:
        """The answer to the passphrase, which no mode or pause holds back; dropped when it is much too late."""
        if parse(message["due_at"]) < parse(now) - timedelta(seconds=EXPIRY_SECONDS):
            db.execute("UPDATE messages SET status='cancelled' WHERE id=?", (message["id"],))
            return None
        channel = registry.get(db, message["channel_id"])
        if channel is None or not self.hub.connected(channel["id"]):
            return None
        return self.out(db, message, channel, now, json.loads(message["metadata"])["in_reply_to"], more=False)

    def out(self, db, message, channel: dict, now: str, in_reply_to: str | None, *, more: bool) -> dict:
        """Marks a message sending, to where the contact last wrote from; its send frame, which on an immediate
        channel names the message it answers and says whether more of the reply follows."""
        found = db.execute(
            "SELECT reply_address FROM messages WHERE user_id=? AND character_id=? AND channel_id=? "
            "AND author='contact' AND reply_address IS NOT NULL ORDER BY sequence_no DESC LIMIT 1",
            (message["user_id"], message["character_id"], channel["id"]),
        ).fetchone()
        address = found["reply_address"] if found else None
        db.execute(
            "UPDATE messages SET status='sending', reply_address=?, sent_at=? WHERE id=?",
            (address, now, message["id"]),
        )
        frame = {"type": "send", "id": message["id"], "reply_address": address, "text": message["content"]}
        if registry.strategy(channel, self.harness.args.interaction.strategy) == "immediate":
            frame.update(in_reply_to=in_reply_to, more=more)
        return {**frame, "channel_id": channel["id"]}

    def late(self, db: sqlite3.Connection, run: dict, now: str) -> None:
        """A run whose messages were still to go when its channel, or the server, went away for long: what the owner
        approved waits for their word again, the clone's own is written again as of now, and when part of it went
        out, the rest is dropped."""
        out = db.execute(
            f"SELECT 1 FROM messages WHERE run_id=? AND status IN ({','.join('?' * len(OUT))})",
            (run["id"], *OUT),
        ).fetchone()
        if run["review_reason"] is not None and not out:
            self.hold(db, run, now)
        elif not self.cancel(db, run, "expired", now) and self.answers_later(db, run["channel_id"]):
            new = self.new_run(
                db, run["user_id"], run["character_id"], run["channel_id"], now, regenerations=0
            )
            self.plan(db, new, now, chatting=False)

    @staticmethod
    def hold(db: sqlite3.Connection, run: dict, now: str) -> None:
        """Turns what has not gone out of the run into a draft."""
        db.execute(
            "UPDATE messages SET status='pending_approval', due_at=NULL WHERE run_id=? AND status='planned'",
            (run["id"],),
        )
        db.execute(
            "UPDATE reply_runs SET status='pending_approval', review_reason=COALESCE(review_reason, 'draft'), "
            "updated_at=? WHERE id=?",
            (now, run["id"]),
        )

    def delivered(self, message_id: str, ack: dict | None) -> None:
        """A sent message's ack: sent, failed, or unknown when none came. A notice that failed fails the run it went
        before, whose next message tries it again."""
        harness = self.harness
        with harness.store.connect() as db:
            now = harness.now_iso()
            message = db.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
            if message is None or message["status"] != "sending":
                return
            run_id = message["run_id"]
            if ack is None:
                db.execute("UPDATE messages SET status='unknown' WHERE id=?", (message_id,))
            elif ack.get("ok"):
                platform_id = ack.get("message_id")
                platform_id = (
                    str(platform_id) if isinstance(platform_id, (str, int)) and platform_id != "" else None
                )
                if (
                    platform_id is not None
                    and db.execute(
                        "SELECT 1 FROM messages WHERE channel_id=? AND platform_message_id=?",
                        (message["channel_id"], platform_id),
                    ).fetchone()
                ):
                    platform_id = None
                db.execute(
                    "UPDATE messages SET status='sent', sent_at=?, platform_message_id=? WHERE id=?",
                    (now, platform_id, message_id),
                )
            else:
                error = ack.get("error")
                metadata = {
                    **json.loads(message["metadata"] or "{}"),
                    "error": str(error)[:200] if error else None,
                }
                db.execute(
                    "UPDATE messages SET status='failed', metadata=? WHERE id=?",
                    (dumps(metadata), message_id),
                )
                run_id = run_id or metadata.get("before_run")
                if message["kind"] == ai_notice.KIND:
                    db.execute(
                        "UPDATE messages SET status='failed' WHERE run_id=? AND status='planned'", (run_id,)
                    )
                elif not self.answers_later(db, message["channel_id"]):
                    # The notice was in the one message that the whole reply goes out as.
                    db.execute(
                        "UPDATE messages SET status='failed' WHERE kind='notice' AND status='sent' "
                        "AND json_extract(metadata, '$.before_run')=?",
                        (run_id,),
                    )
            self.settle(db, run_id, now)
        self.poke()

    def recover(self) -> None:
        """Run as the server starts: a message that was out has an unknown fate and is not sent again, and a run
        that was being written is written again."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            db.execute("UPDATE messages SET status='unknown' WHERE status='sending'")
            db.execute(
                "UPDATE reply_runs SET status='waiting', updated_at=? WHERE status='generating'", (now,)
            )
            for row in db.execute("SELECT id FROM reply_runs WHERE status='sending'").fetchall():
                self.settle(db, row["id"], now)

    # The owner's drafts.

    def drafts(self, character_id: str) -> list[dict]:
        """The replies waiting for the owner, newest first, each with what it answers."""
        with self.harness.store.connect(write=False) as db:
            runs = db.execute(
                "SELECT r.*, u.nickname, u.contact_key FROM reply_runs r JOIN users u ON u.id = r.user_id "
                "WHERE r.character_id=? AND r.status='pending_approval' ORDER BY r.created_at DESC",
                (character_id,),
            ).fetchall()
            found = []
            for run in runs:
                ids = json.loads(run["input_message_ids"] or "[]")
                asked = db.execute(
                    f"SELECT * FROM messages WHERE id IN ({','.join('?' * len(ids))}) ORDER BY sequence_no",
                    ids,
                ).fetchall()
                lines = db.execute(
                    "SELECT content FROM messages WHERE run_id=? AND status='pending_approval' ORDER BY sequence_no",
                    (run["id"],),
                ).fetchall()
                found.append(
                    {
                        "run_id": run["id"],
                        "user_id": run["user_id"],
                        "nickname": run["nickname"],
                        "contact_key": run["contact_key"],
                        "channel_id": run["channel_id"],
                        "reason": run["review_reason"],
                        "handoff_reason": run["handoff_reason"],
                        "error_code": run["error_code"],
                        "created_at": run["created_at"],
                        "asked": [
                            {
                                "content": m["content"],
                                "kind": m["kind"],
                                "metadata": json.loads(m["metadata"] or "{}"),
                                "at": history.said_at(m),
                            }
                            for m in asked
                        ],
                        "lines": [line["content"] for line in lines],
                    }
                )
        return found

    def draft(self, db: sqlite3.Connection, run_id: str) -> dict:
        run = self.run(db, run_id)
        if run is None:
            raise ApiError(404, "draft_not_found", "这条草稿不存在")
        if run["status"] != "pending_approval":
            raise ApiError(409, "draft_handled", "这条草稿已经处理过了")
        return run

    def take_in(self, db: sqlite3.Connection, run: dict) -> None:
        """The contact may have gone on while a run handed to the owner waited: what the owner decides goes for all
        of it."""
        if run["decision"] == "hand_to_owner":
            db.execute(
                "UPDATE reply_runs SET input_message_ids=? WHERE id=?",
                (dumps(self.pending_ids(db, run["user_id"], run["character_id"])), run["id"]),
            )

    def approve(self, run_id: str, text: str | None) -> dict:
        """Sends a draft, as it is or as the owner rewrote it, or the owner's own reply when there is none.
        Only the gaps between messages are drawn: the contact has waited already."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            run = self.draft(db, run_id)
            lines = reply.split(text) if text is not None else None
            drafts = db.execute(
                "SELECT * FROM messages WHERE run_id=? AND status='pending_approval' ORDER BY sequence_no",
                (run_id,),
            ).fetchall()
            if lines == [] or (lines is None and not drafts):
                raise ApiError(422, "draft_text_required", "请写好要发的内容")
            if lines is None or lines == [m["content"] for m in drafts]:
                times = self.times(db, run, [m["content"] for m in drafts], parse(now))
                for message, at in zip(drafts, times):
                    db.execute(
                        "UPDATE messages SET status='planned', due_at=? WHERE id=?", (at, message["id"])
                    )
            else:
                db.execute(
                    "UPDATE messages SET status='cancelled' WHERE run_id=? AND status='pending_approval'",
                    (run_id,),
                )
                for line, at in zip(lines, self.times(db, run, lines, parse(now))):
                    insert_message(
                        db,
                        user_id=run["user_id"],
                        character_id=run["character_id"],
                        author="owner",
                        content=line,
                        status="planned",
                        now=now,
                        run_id=run_id,
                        channel_id=run["channel_id"],
                        due_at=at,
                    )
            self.take_in(db, run)
            db.execute(
                "UPDATE reply_runs SET status='scheduled', error_code=NULL, updated_at=? WHERE id=?",
                (now, run_id),
            )
            found = self.run(db, run_id)
        self.poke()
        return found

    def reject(self, run_id: str) -> dict:
        """Drops a draft: what it was to answer counts as dealt with, and is not answered later. A pair paused by a
        reply handed to the owner is answered again."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            run = self.draft(db, run_id)
            self.take_in(db, run)
            self.cancel(db, run, "rejected", now)
            return self.run(db, run_id)

    def regenerate(self, run_id: str) -> dict:
        """Gives a draft back to the clone to write again, as after a cold start; a pair paused by a reply handed to
        the owner is answered again."""
        with self.harness.store.connect() as db:
            now = self.harness.now_iso()
            run = self.draft(db, run_id)
            self.cancel(db, run, "regenerate", now)
            new = self.new_run(
                db, run["user_id"], run["character_id"], run["channel_id"], now, regenerations=0
            )
            self.plan(db, new, now, chatting=False)
            found = self.run(db, new["id"])
        self.poke()
        return found
