"""Chats as episodes, and the recent raw chat (近期原话) the prompt's sixth block shows.

An episode is a stretch of one contact's chat cut where it went quiet: those of the history come from the library,
those since the clone went online are cut from the messages with the function build-profile cuts with.

The recent raw chat is everything said from a start time on, kept per pair (`recent_from` in the pair's state). The
nightly tidy-up sets it: whole chat days back from the newest, at least one, more while under the minimum, trimmed
from the old end by whole episodes over the maximum. During the day the chat only grows after it, so the prompt's
prefix holds all day; when it grows past the block's budget, the older half goes at once, by whole episodes, or by
lines when one episode alone is over. What goes is left to search_chat.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo

from weclone.data.agent.chat_snapshot import session_starts
from weclone.harness.clock import parse
from weclone.harness.knowledge import Library
from weclone.prompts import harness as text

# What a contact said longer ago than this, the owner has most likely dealt with elsewhere.
DEALT_WITH = timedelta(days=1)
# The statuses of a message that was said, as SQL. One handed to its channel but never acked, unknown, most likely
# arrived: it counts as said, so that it is not said again.
SAID = "('received', 'sent', 'unknown')"


@dataclass
class Line:
    side: str  # contact or owner
    text: str
    at: str


@dataclass
class Episode:
    key: str
    start_at: str
    end_at: str
    lines: list[Line]
    online: bool

    @property
    def chars(self) -> int:
        return sum(len(line.text) for line in self.lines)

    @property
    def shown_chars(self) -> int:
        """Its size in block 6: the text and the line with its start time, as long in any time zone."""
        return self.chars + len(stamp(self.start_at, timezone.utc)) + 1

    def owner_spoke(self) -> bool:
        return any(line.side == "owner" for line in self.lines)


def stamp(moment: str, zone: tzinfo) -> str:
    """The line an episode opens with in the prompt: when it started."""
    return text.EPISODE_TIME.format(
        time=datetime.fromisoformat(moment).astimezone(zone).strftime("%Y-%m-%d %H:%M")
    )


def said_at(row) -> str:
    """When a message was said: a contact's when it came, or was sent if it came late, the clone's or the owner's
    when it went out."""
    return row["sent_at"] or row["created_at"]


def tidied_at(row) -> str:
    """The time a tidy-up goes by: when a message was said, but for a contact's when it came, so that one said
    before the last tidy-up and come after it is not passed over."""
    return row["created_at"] if row["author"] == "contact" else said_at(row)


# The same for a row of messages m, in SQL.
TIDIED_AT = "CASE WHEN m.author='contact' THEN m.created_at ELSE COALESCE(m.sent_at, m.created_at) END"


def shown(message: dict) -> str:
    """A message as the clone reads it: its text, a mark for what is not text, such as [图片], and a quote with what
    it quotes."""
    if message["kind"] == "text":
        return message["content"]
    if message["kind"] == "quote":
        quoted = json.loads(message["metadata"] or "{}").get("quote") or ""
        if len(quoted) > text.QUOTE_CHARS:
            quoted = quoted[: text.QUOTE_CHARS] + text.ELIDED
        return text.QUOTED.format(quote=quoted, text=message["content"]) if quoted else message["content"]
    return text.MESSAGE_KINDS.get(message["kind"], text.OTHER_KIND)


def said_messages(db: sqlite3.Connection, user_id: str, character_id: str) -> list[dict]:
    """The pair's messages that were said, in the order said, their content as the clone reads it. Notices are not
    among them."""
    messages = [
        {**dict(row), "content": shown(row)}
        for row in db.execute(
            f"SELECT * FROM messages WHERE user_id=? AND character_id=? AND kind!='notice' AND status IN {SAID}",
            (user_id, character_id),
        )
    ]
    messages.sort(key=lambda m: (said_at(m), m["sequence_no"]))
    return messages


def answered_upto(db: sqlite3.Connection, user_id: str, character_id: str) -> int:
    """The sequence number up to which the contact's messages are dealt with: that of the last one the latest reply
    was written to, which may be earlier than others that came before it went out, or of the last one the owner chose
    not to answer. A message with no run behind it, as in a replay, answers everything before it."""
    dropped = db.execute(
        "SELECT MAX(m.sequence_no) FROM reply_runs r JOIN json_each(r.input_message_ids) i "
        "JOIN messages m ON m.id=i.value WHERE r.user_id=? AND r.character_id=? AND r.cancel_reason='rejected'",
        (user_id, character_id),
    ).fetchone()[0]
    last = db.execute(
        "SELECT m.sequence_no, r.input_message_ids FROM messages m LEFT JOIN reply_runs r ON r.id=m.run_id "
        f"WHERE m.user_id=? AND m.character_id=? AND m.author!='contact' AND m.kind!='notice' "
        f"AND m.status IN {SAID} ORDER BY m.sequence_no DESC LIMIT 1",
        (user_id, character_id),
    ).fetchone()
    if last is None:
        return dropped or 0
    answered = last["sequence_no"]
    ids = json.loads(last["input_message_ids"] or "[]")
    if ids:
        answered = db.execute(
            f"SELECT MAX(sequence_no) FROM messages WHERE id IN ({','.join('?' * len(ids))})", ids
        ).fetchone()[0]
    return max(answered, dropped or 0)


def unanswered(rows: list) -> list:
    """Of the contact's messages since the last reply, those the next one answers: not the ones left for so long before
    the newest, as while the pair's replies were off, that they are no more than what was said before."""
    if not rows:
        return []
    start = max(parse(said_at(row)) for row in rows) - DEALT_WITH
    return [row for row in rows if parse(said_at(row)) >= start]


def offline(library: Library | None, contact_key: str | None, before: str) -> list[Episode]:
    """The contact's episodes of the history that ended before `before`, oldest first."""
    if library is None or contact_key is None:
        return []
    rows = library.query(
        "SELECT * FROM episodes WHERE contact_key=? AND end_at<? ORDER BY start_at", (contact_key, before)
    )
    return [
        Episode(
            row["episode_key"],
            row["start_at"],
            row["end_at"],
            [
                Line("owner" if m["role"] == "assistant" else "contact", m["content"], m["time"])
                for m in json.loads(row["messages"])
            ],
            online=False,
        )
        for row in rows
    ]


def online(messages: list) -> list[Episode]:
    """Messages said, in time order, cut into episodes; each is named by its first message."""
    episodes: list[Episode] = []
    times = [datetime.fromisoformat(said_at(m)) for m in messages]
    for message, start in zip(messages, session_starts(times)):
        line = Line(
            "contact" if message["author"] == "contact" else "owner", message["content"], said_at(message)
        )
        if start:
            episodes.append(Episode(message["id"], line.at, line.at, [], online=True))
        episodes[-1].lines.append(line)
        episodes[-1].end_at = line.at
    return episodes


def recent_start(episodes: list[Episode], boundary: str, zone: tzinfo, min_chars: int, max_chars: int) -> str:
    """Where the recent raw chat starts, set at `boundary` (the tidy-up's time): whole chat days of the episodes
    before it, from the newest back while under `min_chars`, then whole episodes off the old end while over
    `max_chars`. With nothing before, the boundary itself."""
    before = sorted((e for e in episodes if e.end_at < boundary), key=lambda e: e.start_at)
    days: dict = {}
    for episode in before:
        days.setdefault(datetime.fromisoformat(episode.start_at).astimezone(zone).date(), []).append(episode)
    kept: list[Episode] = []
    for day in sorted(days, reverse=True):
        kept = days[day] + kept
        if sum(e.chars for e in kept) >= min_chars:
            break
    while len(kept) > 1 and sum(e.chars for e in kept) > max_chars:
        kept.pop(0)
    return kept[0].start_at if kept else boundary


def trimmed_start(episodes: list[Episode], budget: int) -> str | None:
    """A later start for the recent raw chat when its episodes run over `budget`: the older half goes, by whole
    episodes, again while it still runs over. When the newest episode alone runs over, its own older lines go too,
    until it takes half the budget. None when it fits."""
    if sum(e.shown_chars for e in episodes) <= budget:
        return None
    kept = list(episodes)
    while len(kept) > 1 and sum(e.shown_chars for e in kept) > budget:
        total, dropped = sum(e.shown_chars for e in kept), 0
        while len(kept) > 1 and dropped < total / 2:
            dropped += kept.pop(0).shown_chars
    if sum(e.shown_chars for e in kept) <= budget:
        return kept[0].start_at
    (last,) = kept
    left = last.shown_chars
    for line, following in zip(last.lines, last.lines[1:]):
        left -= len(line.text)
        if left <= budget / 2:
            return following.at
    return last.lines[-1].at


def split(episodes: list[Episode], moment: str) -> tuple[list[Episode], list[Episode]]:
    """The episodes' lines said before `moment`, and from it on, each part an episode; one that spans the moment is
    cut in two."""
    before, after = [], []
    for episode in episodes:
        head = [line for line in episode.lines if line.at < moment]
        tail = [line for line in episode.lines if line.at >= moment]
        for part, lines in ((before, head), (after, tail)):
            if len(lines) == len(episode.lines):
                part.append(episode)
            elif lines:
                part.append(Episode(episode.key, lines[0].at, lines[-1].at, lines, episode.online))
    return before, after
