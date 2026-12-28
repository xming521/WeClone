"""Who may see a fact or a memory: one rule for the clone's runtime, the assistants' export and the review preview.

Every fact, memory and online memory carries a privacy level. Whoever it is shown to has a cap, the highest level they
may see: an assistant's by its level, a contact's by the tier the owner set for them. Two exceptions, by contact key:
the contact a fact came from, when it came from no one else, sees it whatever its level, since it was told to them (a
fact merged from several chats may hold what only another contact was told, so there the tier holds); a contact the
fact mentions without being its only source sees it at most at normal, so that what was said behind their back is not
said to their face. A fact the owner
rejected is seen by no one, and one first seen after `now` does not exist yet (a replay at a past time).
"""

from collections.abc import Iterable

LEVELS = ("public", "normal", "private", "sensitive")
# The cap of each disclosure tier the owner gives a contact. Tiers only change by the owner's hand, so chatting
# more never unlocks a private fact.
TIER_CAPS = {"stranger": "public", "acquaintance": "normal", "close": "private", "self": "sensitive"}
MENTIONED_CAP = "normal"


def levels_up_to(cap: str) -> tuple[str, ...]:
    return LEVELS[: LEVELS.index(cap) + 1]


def allowed(level: str | None, cap: str) -> bool:
    """Whether a level is within the cap. A fact without a level, such as one the owner added by hand, counts as
    sensitive until the owner gives it one."""
    return LEVELS.index(level if level in LEVELS else "sensitive") <= LEVELS.index(cap)


def visible(
    *,
    level: str | None,
    cap: str,
    status: str = "approved",
    first_seen: str | None = None,
    now: str | None = None,
    sources: Iterable[str] = (),
    mentions: Iterable[str] = (),
    viewer: str | None = None,
) -> bool:
    """Whether an item is shown to a viewer of this cap. `viewer` is the contact key of the one being talked to, if
    any; `sources` and `mentions` the contact keys the item came from and names. Times are ISO strings of one form."""
    if status == "rejected":
        return False
    if now is not None and first_seen is not None and first_seen >= now:
        return False
    if viewer is not None and set(sources) == {viewer}:
        return True
    if viewer is not None and viewer in set(mentions) and LEVELS.index(cap) > LEVELS.index(MENTIONED_CAP):
        cap = MENTIONED_CAP
    return allowed(level, cap)
