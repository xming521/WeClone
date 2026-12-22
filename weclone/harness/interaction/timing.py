"""When the clone answers, drawn from the owner's interaction rhythm (互动节奏) as the active library holds it, or the
built-in defaults without one: how long before the first message, how far apart the next ones are, how long the
other side keeps typing, and how many replies an hour the owner ever gave one contact.
"""

import json
import math
import random

from weclone.data.agent.chat_snapshot import SESSION_GAP_SECONDS
from weclone.data.agent.distill_style.stats import length_bucket, nonspace_length
from weclone.data.agent.interaction_rhythm import DEFAULTS, GAP_BUCKETS, QUANTILE_POINTS, draw
from weclone.harness.knowledge import Library

# The first message waits at most this long, the gap that also tells "still chatting"; longer silences are left to
# availability, later.
FIRST_DELAY_MAX = SESSION_GAP_SECONDS
# How long a reply is expected to take before any run has been timed: the middle of the 3-6 s the wait threshold was
# simulated with.
GENERATION_SECONDS = 4.5
# The runs the expected generation time is the average of.
TIMED_RUNS = 10
P90 = round(0.9 * (len(QUANTILE_POINTS) - 1))


class Rhythm:
    """The owner's rhythm overall (the library's `person` item)."""

    def __init__(self, person: dict | None):
        self.person = person or {}

    @classmethod
    def of(cls, library: Library | None) -> "Rhythm":
        rows = library.query("SELECT value FROM interaction_traits WHERE key='person'") if library else []
        return cls(json.loads(rows[0]["value"]) if rows else None)

    def quantiles(self, *path: str) -> list[float]:
        found = self.person
        for part in path:
            found = found.get(part) if isinstance(found, dict) else None
        if isinstance(found, dict) and found.get("quantiles"):
            return found["quantiles"]
        default = DEFAULTS
        for part in path:
            default = default[part]
        return default

    def first_delay(self, chatting: bool, rng: random.Random) -> float:
        """Seconds from the other side's last message to the first one of the reply."""
        found = draw(self.quantiles("first_delay", "chatting" if chatting else "cold"), rng.random())
        return min(found, FIRST_DELAY_MAX)

    def gap(self, text: str, rng: random.Random) -> float:
        """Seconds before a message of the reply after the first, by its length."""
        bucket = length_bucket(nonspace_length(text))
        return draw(
            self.quantiles("message_gap", bucket if bucket in GAP_BUCKETS else GAP_BUCKETS[0]), rng.random()
        )

    def contact_gap_p90(self) -> float:
        """How long the other side goes quiet between two of its messages at most, nine times in ten."""
        return self.quantiles("contact_gap")[P90]

    def hourly_cap(self, factor: float) -> int:
        """Runs a contact may start in an hour: the most replies the owner gave one contact in a clock hour, times
        `factor`."""
        found = self.person.get("hourly_replies_max")
        most = found["value"] if isinstance(found, dict) else DEFAULTS["hourly_replies_max"]
        return max(1, math.ceil(most * factor))
