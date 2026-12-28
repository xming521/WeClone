"""Interaction rhythm: when and how the owner replies, read from the timestamps of the raw chats.

The harness draws its reply timing from these: how long the owner takes to answer, how far apart the messages of one
reply are, how long the other side keeps typing, which hours the owner is quiet in. They are computed at the first
step of build-profile, since only the raw chats keep every message with its time: the chat snapshot keeps text alone
and merges bursts, and the raw chats of a web build are deleted after it.

Units, as the harness spec defines them: an utterance (发言) is one side's messages in a row, each within
SESSION_GAP_SECONDS of the one before, the gap that also cuts snapshot sessions and tells "still chatting". A reply is the owner's utterance right after the other side's. Every message
type counts, system notices aside.

Each item falls back to a built-in default when the chats give too little to go on: fewer than MIN_SAMPLES samples,
or, for the items whose typical value is a minute or less, no chat with timestamps to the second. A chat counts as
minute-precise when MINUTE_PRECISION_SHARE of its timestamps fall on second 0; real timestamps do so about 1 time in
60. The defaults are the same statistics of the sample data (one person's 21 private chats), the only data there is
so far.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from weclone.data.agent.chat_snapshot import SESSION_GAP_SECONDS
from weclone.data.agent.distill_style.stats import LENGTH_BUCKETS, length_bucket, nonspace_length

FORMAT = 1
# Late replies the harness may draw later on: from SESSION_GAP_SECONDS up to this.
LATE_REPLY_MAX_SECONDS = 6 * 3600
# A silence this long makes the next utterance an opening, whose sender started the chat again.
OPENING_SILENCE_SECONDS = 6 * 3600
# An item drawn at its 90th percentile needs at least 5 samples above it.
MIN_SAMPLES = 50
MINUTE_PRECISION_SHARE = 0.99
# Contacts with at least this many text messages from the owner get their own items, as style groups do.
CONTACT_MIN_MESSAGES = 300
# Quantiles kept for drawing by inverse transform: p0, p5, ..., p100.
QUANTILE_POINTS = tuple(i / 20 for i in range(21))
SYSTEM_TYPES = frozenset({"系统通知", "system"})
TEXT_TYPES = frozenset({"文本", "text"})
# Message lengths are bucketed as in style extraction, without its bucket "0" for blank messages.
GAP_BUCKETS = LENGTH_BUCKETS[1:]

# The sample data's statistics, computed by `compute` over its raw chats (2026-12-19).
# fmt: off
DEFAULTS: dict = {"first_delay": {"chatting": [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 17.0,
                              21.0, 28.0, 40.0, 62.0, 120.0, 600.0],
                 "cold": [0.0, 3.0, 5.0, 7.0, 9.0, 10.0, 12.0, 14.0, 16.0, 19.0, 22.0, 27.0, 33.0, 42.0, 56.0,
                          75.0, 104.0, 142.0, 211.0, 330.5, 599.0]},
 "message_gap": {"1-2": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0,
                         7.0, 9.0, 20.0, 596.0],
                 "3-4": [0.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 5.0, 5.0, 6.0, 7.0,
                         8.0, 11.0, 18.0, 597.0],
                 "5-8": [0.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 7.0, 8.0, 8.0, 9.0, 10.0,
                         12.0, 15.0, 24.0, 599.0],
                 "9-16": [0.0, 5.0, 5.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0, 10.0, 11.0, 11.0, 12.0, 13.0,
                          15.0, 17.0, 19.0, 25.0, 41.5, 600.0],
                 "17-32": [0.0, 5.0, 6.0, 7.0, 8.0, 8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 15.0, 17.0, 18.0, 20.0,
                           22.0, 25.2, 29.4, 42.6, 93.6, 577.0],
                 "33+": [0.0, 2.0, 3.2, 5.0, 8.0, 10.0, 11.0, 12.0, 13.0, 15.0, 20.0, 23.0, 25.4, 31.0, 42.4,
                         63.0, 75.6, 99.6, 218.0, 342.4, 591.0]},
 "contact_gap": [0.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 17.0,
                 23.0, 39.0, 600.0],
 "late_delay": [601.0, 660.5, 744.0, 836.4, 956.8, 1072.2, 1247.8, 1408.2, 1623.6, 1959.1, 2332.0, 2797.8,
                3325.0, 4134.9, 4743.6, 5756.8, 7418.8, 9191.1, 11453.1, 15540.4, 21537.0],
 "hour_shares": [0.0248, 0.0003, 0.0001, 0.0003, 0.0007, 0.0008, 0.0003, 0.0018, 0.0178, 0.0509, 0.0649,
                 0.0593, 0.0578, 0.0528, 0.0551, 0.0657, 0.0596, 0.0609, 0.0643, 0.0602, 0.063, 0.0632,
                 0.0754, 0.1],
 "hourly_replies_max": 73,
 "opening_rate": 0.6141,
 "no_reply_rate": 0.0333}
# fmt: on


@dataclass
class Message:
    owner: bool
    time: pd.Timestamp
    kind: str
    text: str


def chat_messages(rows: pd.DataFrame) -> list[Message]:
    """One contact's messages of every type but system notices, in time order."""
    rows = rows[~rows["type_name"].astype(str).str.lower().isin(SYSTEM_TYPES)]
    rows = rows.assign(CreateTime=pd.to_datetime(rows["CreateTime"])).sort_values("CreateTime", kind="stable")
    return [
        Message(
            owner=int(row.is_sender) == 1,
            time=row.CreateTime,
            kind=str(row.type_name).lower(),
            text=str(row.msg) if isinstance(row.msg, str) else "",
        )
        for row in rows.itertuples(index=False)
    ]


def utterances(messages: list[Message]) -> list[list[Message]]:
    result: list[list[Message]] = []
    for message in messages:
        if (
            result
            and result[-1][-1].owner == message.owner
            and (message.time - result[-1][-1].time).total_seconds() <= SESSION_GAP_SECONDS
        ):
            result[-1].append(message)
        else:
            result.append([message])
    return result


def to_seconds(messages: list[Message]) -> bool:
    """Whether the chat's timestamps carry seconds."""
    if not messages:
        return False
    zero = sum(message.time.second == 0 for message in messages)
    return zero / len(messages) < MINUTE_PRECISION_SHARE


def quantiles(values: list[float]) -> list[float]:
    ordered = sorted(values)

    def at(p: float) -> float:
        position = p * (len(ordered) - 1)
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 3)

    return [at(p) for p in QUANTILE_POINTS]


def distribution(values: list[float], default: list[float]) -> dict:
    """An item drawn from: its quantiles, own or the default's, with the samples it had."""
    if len(values) >= MIN_SAMPLES:
        return {"quantiles": quantiles(values), "n": len(values), "source": "own"}
    return {"quantiles": list(default), "n": len(values), "source": "default"}


def rate(hits: int, total: int, default: float) -> dict:
    if total >= MIN_SAMPLES:
        return {"value": round(hits / total, 4), "n": total, "source": "own"}
    return {"value": default, "n": total, "source": "default"}


class Samples:
    """What one or more chats give for each item."""

    def __init__(self):
        self.first_delay = {"chatting": [], "cold": []}
        self.late_delay: list[float] = []
        self.message_gap: dict[str, list[float]] = {bucket: [] for bucket in GAP_BUCKETS}
        self.contact_gap: list[float] = []
        self.hours: Counter = Counter()
        self.replies_by_hour: Counter = Counter()
        self.replied = self.unanswered = self.answered_late = 0
        self.openings = self.owner_openings = 0
        self.owner_texts = 0

    def add(self, key: str, messages: list[Message]) -> None:
        precise = to_seconds(messages)
        self.owner_texts += sum(m.owner and m.kind in TEXT_TYPES for m in messages)
        self.hours.update(m.time.hour for m in messages if m.owner)
        turns = utterances(messages)
        last_owner: pd.Timestamp | None = None
        for index, turn in enumerate(turns):
            if index and (turn[0].time - turns[index - 1][-1].time).total_seconds() > OPENING_SILENCE_SECONDS:
                self.openings += 1
                self.owner_openings += turn[0].owner
            if turn[0].owner:
                if precise:
                    for before, after in zip(turn, turn[1:]):
                        if after.kind in TEXT_TYPES and nonspace_length(after.text):
                            bucket = length_bucket(nonspace_length(after.text))
                            self.message_gap[bucket].append((after.time - before.time).total_seconds())
                last_owner = turn[-1].time
                continue
            if precise:
                self.contact_gap += [(b.time - a.time).total_seconds() for a, b in zip(turn, turn[1:])]
            if index + 1 == len(turns):
                continue
            reply = turns[index + 1]
            if not reply[0].owner:
                self.unanswered += 1
                continue
            delay = (reply[0].time - turn[-1].time).total_seconds()
            self.replies_by_hour[(key, reply[0].time.floor("h"))] += 1
            if delay <= SESSION_GAP_SECONDS:
                self.replied += 1
                if precise:
                    chatting = (
                        last_owner is not None
                        and (turn[-1].time - last_owner).total_seconds() <= SESSION_GAP_SECONDS
                    )
                    self.first_delay["chatting" if chatting else "cold"].append(delay)
            else:
                self.answered_late += 1
                if delay <= LATE_REPLY_MAX_SECONDS:
                    self.late_delay.append(delay)

    def person(self) -> dict:
        total = sum(self.hours.values())
        replies = sum(self.replies_by_hour.values())
        return {
            "first_delay": {
                state: distribution(values, DEFAULTS["first_delay"][state])
                for state, values in self.first_delay.items()
            },
            "message_gap": {
                bucket: distribution(values, DEFAULTS["message_gap"][bucket])
                for bucket, values in self.message_gap.items()
            },
            "contact_gap": distribution(self.contact_gap, DEFAULTS["contact_gap"]),
            "late_delay": distribution(self.late_delay, DEFAULTS["late_delay"]),
            "hour_shares": (
                {"values": [round(self.hours[h] / total, 4) for h in range(24)], "n": total, "source": "own"}
                if total >= MIN_SAMPLES
                else {"values": list(DEFAULTS["hour_shares"]), "n": total, "source": "default"}
            ),
            "hourly_replies_max": (
                {"value": max(self.replies_by_hour.values()), "n": replies, "source": "own"}
                if replies >= MIN_SAMPLES
                else {"value": DEFAULTS["hourly_replies_max"], "n": replies, "source": "default"}
            ),
            "opening_rate": rate(self.owner_openings, self.openings, DEFAULTS["opening_rate"]),
            "no_reply_rate": rate(
                self.unanswered,
                self.replied + self.answered_late + self.unanswered,
                DEFAULTS["no_reply_rate"],
            ),
        }

    def contact(self, person: dict) -> dict:
        """A contact's own items, each falling back to the person's."""
        return {
            "owner_text_messages": self.owner_texts,
            "first_delay": {
                state: distribution(values, person["first_delay"][state]["quantiles"])
                for state, values in self.first_delay.items()
            },
            "opening_rate": rate(self.owner_openings, self.openings, person["opening_rate"]["value"]),
            "no_reply_rate": rate(
                self.unanswered,
                self.replied + self.answered_late + self.unanswered,
                person["no_reply_rate"]["value"],
            ),
        }


def compute(chats: dict[str, list[Message]]) -> dict:
    """The rhythm of the owner across these chats, by contact key, and of each contact with enough messages."""
    person, own = Samples(), {}
    for key, messages in chats.items():
        person.add(key, messages)
        own[key] = Samples()
        own[key].add(key, messages)
    overall = person.person()
    return {
        "format": FORMAT,
        "session_gap_seconds": SESSION_GAP_SECONDS,
        "quantile_points": list(QUANTILE_POINTS),
        "person": overall,
        "contacts": {
            key: samples.contact(overall)
            for key, samples in sorted(own.items())
            if samples.owner_texts >= CONTACT_MIN_MESSAGES
        },
    }


def draw(quantile_values: list[float], u: float) -> float:
    """The value at cumulative share u (0 to 1) of a distribution given by its quantiles at QUANTILE_POINTS."""
    position = min(max(u, 0.0), 1.0) * (len(quantile_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(quantile_values) - 1)
    return quantile_values[low] + (quantile_values[high] - quantile_values[low]) * (position - low)
