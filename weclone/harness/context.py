"""What one reply knows of its conversation: who is talking to which clone, what they may see, and what was said.

A conversation is read in one business-database operation and used outside it: the prompt and the tools read only
what it holds, plus the library, which does not change under them.
"""

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import tzinfo
from functools import cached_property

from weclone.data.agent import visibility
from weclone.harness import characters, frequency, history, knowledge
from weclone.harness.history import Episode
from weclone.utils.config_models import HarnessPromptArgs


@dataclass
class Conversation:
    character: dict
    user: dict
    state: dict
    now: str
    zone: tzinfo
    library: knowledge.Library | None
    facts: list[knowledge.Fact]
    messages: list[dict]  # what was said between them online, oldest first
    memory: list[dict]  # online facts about the contact that may be used now
    summaries: list[dict]  # online episodes summarized, that may be used now
    answered: int  # the sequence number up to which the contact's messages are answered
    # (shape table group, length bucket) of each reply the clone sent since the style was imported, for the shuffle
    # bag.
    taken: list = field(default_factory=list)

    @property
    def contact_key(self) -> str | None:
        return self.user["contact_key"]

    @property
    def cap(self) -> str:
        return visibility.TIER_CAPS[self.state["disclosure_tier"]]

    @property
    def recent_from(self) -> str:
        return self.state["state"]["recent_from"]

    def visible(self, fact: knowledge.Fact) -> bool:
        return fact.visible(self.cap, self.contact_key, self.now)

    def record_visible(self, row) -> bool:
        return visibility.visible(
            level=row["sensitivity"],
            cap=self.cap,
            first_seen=row["sample_at"],
            now=self.now,
            sources=(row["contact_key"],),
            mentions=json.loads(row["mentions"]),
            viewer=self.contact_key,
        )

    def pending(self) -> list[dict]:
        """The contact's messages not answered yet: what this reply answers."""
        return history.unanswered(
            [m for m in self.messages if m["author"] == "contact" and m["sequence_no"] > self.answered]
        )

    @cached_property
    def offline(self) -> list[Episode]:
        """The contact's episodes of the history, oldest first."""
        return history.offline(self.library, self.contact_key, self.now)

    def episodes(self) -> list[Episode]:
        """Every episode with the contact before now, oldest first: the history's, then those online."""
        return self.offline + history.online(self.messages)

    def recent(self, *, with_pending: bool = False) -> list[Episode]:
        """The recent raw chat, in episodes. Without `with_pending`, the messages this reply answers are left out."""
        pending = {m["id"] for m in self.pending()} if not with_pending else set()
        said = [m for m in self.messages if history.said_at(m) >= self.recent_from and m["id"] not in pending]
        return history.split(self.offline, self.recent_from)[1] + history.online(said)

    def older(self) -> list[Episode]:
        """The chat before the recent raw chat, which search_chat looks through: the part of an episode it starts
        within too."""
        said = [m for m in self.messages if history.said_at(m) < self.recent_from]
        return history.split(self.offline, self.recent_from)[0] + history.online(said)


def load(
    db: sqlite3.Connection,
    libraries: knowledge.Libraries,
    character: dict,
    user: dict,
    now: str,
    zone: tzinfo,
    args: HarnessPromptArgs,
) -> Conversation:
    """The conversation, inside a write operation: the pair's recent raw chat is set the first time and trimmed when
    it has run over its budget."""
    state = characters.state(db, user["id"], character["id"], now)
    messages = history.said_messages(db, user["id"], character["id"])
    conversation = Conversation(
        character,
        user,
        state,
        now,
        zone,
        libraries.active(db, character["id"]),
        facts=[],
        messages=messages,
        memory=[],
        summaries=[],
        answered=history.answered_upto(db, user["id"], character["id"]),
    )
    if "recent_from" not in state["state"]:
        start = history.recent_start(
            conversation.episodes(),
            state["last_dream_at"] or now,
            zone,
            args.history_before_min_chars,
            args.history_before_max_chars,
        )
        state = save_recent(db, state, start, now)
        conversation.state = state
    later = history.trimmed_start(conversation.recent(with_pending=True), args.history_chars)
    if later is not None:
        conversation.state = save_recent(db, state, later, now)
    # Online memory waits until the episode it came from has left the recent raw chat, so that it never repeats it.
    # It is dated when its message was said; one the owner added, when it was added.
    conversation.memory = [
        dict(row)
        for row in db.execute(
            "SELECT f.*, COALESCE(m.sent_at, m.created_at, e.start_at, f.created_at) AS at FROM memory_facts f "
            "LEFT JOIN chat_episodes e ON e.id = f.source_episode_id "
            "LEFT JOIN messages m ON m.id = f.source_message_id "
            "WHERE f.user_id=? AND f.character_id=? AND f.status='active' AND f.deleted_at IS NULL "
            "AND (e.end_at IS NULL OR e.end_at < ?) ORDER BY at",
            (user["id"], character["id"], conversation.recent_from),
        )
    ]
    conversation.summaries = [
        dict(row)
        for row in db.execute(
            "SELECT * FROM chat_episodes WHERE user_id=? AND character_id=? AND summary_status='ready' "
            "AND deleted_at IS NULL AND end_at < ? ORDER BY start_at",
            (user["id"], character["id"], conversation.recent_from),
        )
    ]
    conversation.facts = knowledge.facts(conversation.library, owner_conclusions=libraries.owner_conclusions)
    if conversation.library is not None:
        conversation.taken = frequency.taken(db, character["id"], conversation.library.imported_at)
    return conversation


def save_recent(db: sqlite3.Connection, state: dict, start: str, now: str) -> dict:
    return characters.update_state(
        db, state["user_id"], state["character_id"], {"state": {**state["state"], "recent_from": start}}, now
    )
