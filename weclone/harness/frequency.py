"""Frequency control: how many messages and how long, drawn by code for each reply and written as one line of block 7.

Models do not follow a rate they read, but they follow a cap given for this reply. The shape table, read at import
from the style extraction, says for the owner overall and for each contact with a style group of their own how many
turns fell in each length bucket (1-2 ... 33+ nonspace characters) and how many of those were sent as 1, 2, 3 or 4+
messages, counted the way the style extraction counts.

The bucket is drawn from a shuffle bag: a deck of DECK cards in the bucket shares of the contact's group. Each reply
looks at a random card left in the deck for its caps, and once sent removes a card of the bucket the reply actually
came out in, so what is left is always what the owner's lengths still owe and a too-short reply widens later caps.
The deck is not stored: it is worked out again from the messages the clone has sent since the style was imported.
"""

import random
import sqlite3
from collections import Counter
from pathlib import Path

from weclone.data.agent.distill_style.interactional_style import BUBBLE_LABELS
from weclone.data.agent.distill_style.stats import (
    LENGTH_BUCKETS,
    LENGTH_EDGES,
    length_bucket,
    nonspace_length,
)
from weclone.harness import history
from weclone.prompts import harness as text
from weclone.utils import secure_storage

DECK = 100
BUCKETS = LENGTH_BUCKETS[1:]
# The top of each bucket is the reply's cap; the last bucket and 4+ messages have none.
CHAR_CAPS = dict(zip(BUCKETS, (*LENGTH_EDGES, None)))
COUNT_CAPS = dict(zip(BUBBLE_LABELS, (1, 2, 3, None)))
OWNER = "owner"


def shapes(style: Path, groups: dict[str, list[str]]) -> dict:
    """The shape table: {OWNER or a contact key: {bucket: {count label: turns}}}. Empty for an extraction made before
    it counted messages per length."""

    def table(path: Path):
        if not secure_storage.file_exists(path):
            return None
        metrics = secure_storage.read_json(path)
        surface = metrics.get("burst_pattern", {}).get("measurements", {}).get("surface", {})
        found = surface.get("bubbles_by_length")
        return found if found and sum(sum(row.values()) for row in found.values()) else None

    owner = table(style / "person" / "metrics.json")
    if owner is None:
        return {}
    result = {OWNER: owner}
    for name, keys in sorted(groups.items()):
        found = table(style / name / "metrics.json")
        for key in keys if found else ():
            result[key] = found
    return result


def group_of(table: dict, contact_key: str | None) -> str:
    return contact_key if contact_key in table else OWNER


def deck(shape: dict) -> Counter:
    """DECK cards in the bucket shares, rounded by largest remainder."""
    turns = {b: sum(shape.get(b, {}).values()) for b in BUCKETS}
    total = sum(turns.values())
    exact = {b: DECK * n / total for b, n in turns.items()}
    cards = Counter({b: int(v) for b, v in exact.items()})
    for b in sorted(BUCKETS, key=lambda b: exact[b] - cards[b], reverse=True)[: DECK - sum(cards.values())]:
        cards[b] += 1
    return +cards


def left(shape: dict, taken: list[str]) -> Counter:
    """The cards left after the replies so far, given the bucket each came out in. A bucket with no card left takes
    nothing; an empty deck starts over."""
    cards = deck(shape)
    for bucket in taken:
        if cards[bucket] > 0:
            cards[bucket] -= 1
        if not +cards:
            cards = deck(shape)
    return +cards


def draw(shape: dict, cards: Counter, rng: random.Random) -> dict:
    """A card for this reply's length, then a message count from that bucket's counts."""
    bucket = rng.choices(list(cards), weights=list(cards.values()))[0]
    counts = shape[bucket]
    labels = [label for label in BUBBLE_LABELS if counts.get(label)]
    count = rng.choices(labels, weights=[counts[label] for label in labels])[0]
    return {"bucket": bucket, "count": count}


def line(drawn: dict) -> str | None:
    """The "这次" line: caps only, so a reply that needs less is never padded."""
    chars, count = CHAR_CAPS[drawn["bucket"]], COUNT_CAPS[drawn["count"]]
    if chars is not None and count is not None:
        return text.THIS_TIME.format(count=count, chars=chars)
    if chars is not None:
        return text.THIS_TIME_CHARS.format(chars=chars)
    if count is not None:
        return text.THIS_TIME_COUNT.format(count=count)
    return None


def measure(lines: list[str]) -> dict:
    """The shape a reply came out in: its bucket by all its nonspace characters, and its number of messages."""
    return {"bucket": length_bucket(sum(nonspace_length(line) for line in lines)), "count": len(lines)}


def taken(db: sqlite3.Connection, character_id: str, since: str) -> list[tuple[str, str]]:
    """(group, bucket) of each reply the clone said since `since`, oldest first: the group the reply was made in,
    whoever its user is bound to now, and the bucket of what was sent of it."""
    rows = db.execute(
        "SELECT m.run_id, json_extract(r.shape_actual, '$.group') AS grp, m.content FROM messages m "
        "JOIN reply_runs r ON r.id = m.run_id WHERE m.character_id=? AND m.author='clone' "
        f"AND m.status IN {history.SAID} "
        "AND r.created_at>=? AND json_extract(r.shape_actual, '$.group') IS NOT NULL "
        "ORDER BY r.created_at, m.sequence_no",
        (character_id, since),
    ).fetchall()
    runs: dict[str, tuple[str, list[str]]] = {}
    for row in rows:
        runs.setdefault(row["run_id"], (row["grp"], []))[1].append(row["content"])
    return [(group, measure(contents)["bucket"]) for group, contents in runs.values()]
