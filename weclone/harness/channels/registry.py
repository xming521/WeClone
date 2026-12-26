"""The channels table: each channel's name, platform, whether it can push, its interaction strategy and its token,
stored only as a hash and shown once, when it is made.

A channel learns its platform and whether it can push from the adapter's hello: only the adapter knows what its
platform allows. One that cannot push answers each event at once (immediate), since its messages can only go out as
the answer to one.
"""

import hashlib
import hmac
import secrets
import sqlite3

from weclone.data import sources
from weclone.data.agent.contacts import contact_key
from weclone.harness.db import new_id

TOKEN_PREFIX = "wcch_"
STRATEGIES = ("immediate", "im")
FIELDS = "id, character_id, name, platform, can_push, strategy, ai_notice, created_at, updated_at"


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def shown(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    found = dict(row)
    for key in ("can_push", "ai_notice"):
        found[key] = bool(found[key])
    return found


def get(db: sqlite3.Connection, channel_id: str) -> dict | None:
    return shown(
        db.execute(
            f"SELECT {FIELDS} FROM channels WHERE id=? AND deleted_at IS NULL", (channel_id,)
        ).fetchone()
    )


def list_channels(db: sqlite3.Connection, character_id: str) -> list[dict]:
    rows = db.execute(
        f"SELECT {FIELDS} FROM channels WHERE character_id=? AND deleted_at IS NULL ORDER BY created_at",
        (character_id,),
    ).fetchall()
    return [shown(row) for row in rows]


def create(db: sqlite3.Connection, character_id: str, name: str, now: str) -> tuple[dict, str]:
    """A new channel and its token, which is not kept."""
    channel_id, token = new_id(), new_token()
    db.execute(
        "INSERT INTO channels (id, character_id, name, token_sha256, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (channel_id, character_id, name, digest(token), now, now),
    )
    return get(db, channel_id), token


def update(db: sqlite3.Connection, channel_id: str, changes: dict, now: str) -> dict | None:
    if changes:
        assignments = ", ".join(f"{key}=?" for key in changes)
        db.execute(
            f"UPDATE channels SET {assignments}, updated_at=? WHERE id=? AND deleted_at IS NULL",
            (*changes.values(), now, channel_id),
        )
    return get(db, channel_id)


def regenerate(db: sqlite3.Connection, channel_id: str, now: str) -> str:
    token = new_token()
    db.execute(
        "UPDATE channels SET token_sha256=?, updated_at=? WHERE id=? AND deleted_at IS NULL",
        (digest(token), now, channel_id),
    )
    return token


def disable(db: sqlite3.Connection, channel_id: str, now: str) -> None:
    """The channel stops: its token no longer connects. Its chats stay."""
    db.execute(
        "UPDATE channels SET token_sha256=NULL, deleted_at=?, updated_at=? WHERE id=?", (now, now, channel_id)
    )


def match(db: sqlite3.Connection, channel_id: str, token: str) -> dict | None:
    """The channel the token connects to."""
    row = db.execute(
        "SELECT token_sha256 FROM channels WHERE id=? AND deleted_at IS NULL", (channel_id,)
    ).fetchone()
    if row is None or not token or not row["token_sha256"]:
        return None
    return get(db, channel_id) if hmac.compare_digest(row["token_sha256"], digest(token)) else None


def strategy(channel: dict, default: str) -> str:
    """How the channel answers: at once when it cannot push, else as it chose or the default."""
    if not channel["can_push"]:
        return "immediate"
    return channel["strategy"] or default


def external_id(platform: str, platform_user: str) -> str:
    return f"{platform}:{platform_user}"


def suggested_keys(user_external_id: str | None) -> list[str]:
    """Contact keys a platform account would have in a chat export of each kind of source: one that the library
    holds is likely the same person, for the owner to confirm."""
    if not user_external_id or ":" not in user_external_id:
        return []
    talker = user_external_id.split(":", 1)[1]
    return [contact_key(kind, talker) for kind in sources.LABELS] if talker else []
