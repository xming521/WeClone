"""How much a clone's build reads, which its owner picks: each level adds to the one before.

- quick: the chats as they are and the owner's typing habits, counted from their text. No model is asked.
- standard: a profile and events from selected chats, and speaking style from a separate sample.
- full: a profile, events and speaking style from all eligible chats.

A build for personal assistants is always full, without the speaking style."""

import math
from typing import Literal

Level = Literal["quick", "standard", "full"]
LEVELS: tuple[Level, ...] = ("quick", "standard", "full")
# Profile and events share one selection. Speaking style samples up to the same number independently.
STANDARD_SESSIONS = 200
# A contact's sessions are picked among the latest ones, this many times as many as it gives: the longest of all
# time would tell more, but of a life that may be years old.
RECENT_TIMES = 4


def extracts_style(purpose: str, level: Level) -> bool:
    return purpose == "clone" and level in ("standard", "full")


def shares(counts: list[int], total: int) -> list[int]:
    """How many sessions each contact gives, of the number it has: by the square root of that number, so that the
    contacts talked to most give more without leaving the others out (highest averages, Sainte-Laguë)."""
    given = [0] * len(counts)
    for _ in range(min(total, sum(counts))):
        open_ = (i for i, count in enumerate(counts) if given[i] < count)
        given[max(open_, key=lambda i: math.sqrt(counts[i]) / (2 * given[i] + 1))] += 1
    return given


def owner_chars(session: dict) -> int:
    return sum(len(m["content"]) for m in session["messages"] if m["role"] == "assistant")


def standard_sessions(chats: list[list[dict]]) -> set[str]:
    """The ids of the sessions the standard level reads, of each contact's in time order: among the contact's latest
    ones, those where the owner wrote the most, as facts about the owner come from what the owner says."""
    given = shares([len(sessions) for sessions in chats], STANDARD_SESSIONS)
    return {
        session["id"]
        for sessions, count in zip(chats, given)
        if count
        for session in sorted(sessions[-count * RECENT_TIMES :], key=owner_chars, reverse=True)[:count]
    }
