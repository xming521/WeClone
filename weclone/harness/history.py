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
from datetime import datetime, timezone, tzinfo

from weclone.data.agent.chat_snapshot import session_starts
from weclone.harness.knowledge import Library
from weclone.prompts import harness as text

SAID = ("received", "sent")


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
    """When a message was said: a contact's when it came, the clone's or the owner's when it went out."""
    return row["sent_at"] or row["created_at"]


def said_messages(db: sqlite3.Connection, user_id: str, character_id: str) -> list[dict]:
    """The pair's messages that were said, in the order said."""
    messages = [
        dict(row)
        for row in db.execute(
            "SELECT * FROM messages WHERE user_id=? AND character_id=? AND status IN (?, ?)",
            (user_id, character_id, *SAID),
        )
    ]
    messages.sort(key=lambda m: (said_at(m), m["sequence_no"]))
    return messages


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
