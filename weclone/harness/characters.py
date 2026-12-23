"""Clones, the people they chat with, and each pair's settings.

A character is the owner as a clone; a user is someone the clone chats with. The owner binds a user to a contact of
the chat history (users.contact_key), and sets each pair's disclosure tier and reply mode; nothing a user sends can
change them.
"""

import json
import sqlite3

from weclone.harness.db import dumps, new_id, row_dict

TIERS = ("stranger", "acquaintance", "close", "self")
REPLY_MODES = ("auto", "draft", "off")


def list_characters(db: sqlite3.Connection) -> list[dict]:
    rows = db.execute("SELECT * FROM characters WHERE deleted_at IS NULL ORDER BY created_at").fetchall()
    return [row_dict(row, "model_config") for row in rows]


def get_character(db: sqlite3.Connection, character_id: str) -> dict | None:
    row = db.execute("SELECT * FROM characters WHERE id=? AND deleted_at IS NULL", (character_id,)).fetchone()
    return row_dict(row, "model_config")


def create_character(db: sqlite3.Connection, name: str, now: str, character_id: str | None = None) -> dict:
    character_id = character_id or new_id()
    db.execute(
        "INSERT INTO characters (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (character_id, name, now, now),
    )
    return get_character(db, character_id)


def update_character(db: sqlite3.Connection, character_id: str, changes: dict, now: str) -> dict | None:
    fields = {key: dumps(value) if key == "model_config" else value for key, value in changes.items()}
    if fields:
        assignments = ", ".join(f"{key}=?" for key in fields)
        db.execute(
            f"UPDATE characters SET {assignments}, updated_at=? WHERE id=? AND deleted_at IS NULL",
            (*fields.values(), now, character_id),
        )
    return get_character(db, character_id)


def get_user(db: sqlite3.Connection, user_id: str) -> dict | None:
    return row_dict(
        db.execute("SELECT * FROM users WHERE id=? AND deleted_at IS NULL", (user_id,)).fetchone()
    )


def create_user(
    db: sqlite3.Connection,
    now: str,
    *,
    nickname: str | None = None,
    external_id: str | None = None,
    contact_key: str | None = None,
) -> dict:
    user_id = new_id()
    db.execute(
        "INSERT INTO users (id, external_id, nickname, contact_key, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, external_id, nickname, contact_key, now, now),
    )
    return get_user(db, user_id)


def bind_contact(db: sqlite3.Connection, user_id: str, contact_key: str | None, now: str) -> None:
    """Binds the user to a contact of the history, or unbinds. A tier or mode still at the default of the old binding
    moves to that of the new one, each on its own; one the owner set stays."""
    user = get_user(db, user_id)
    old = default_state(user["contact_key"] is not None)
    new = default_state(contact_key is not None)
    db.execute("UPDATE users SET contact_key=?, updated_at=? WHERE id=?", (contact_key, now, user_id))
    # The recent raw chat is set again from the new contact's history at the next reply.
    db.execute(
        "UPDATE user_character_states SET state=json_remove(state, '$.recent_from'), updated_at=? WHERE user_id=?",
        (now, user_id),
    )
    for field in ("disclosure_tier", "reply_mode"):
        db.execute(
            f"UPDATE user_character_states SET {field}=?, updated_at=? WHERE user_id=? AND {field}=?",
            (new[field], now, user_id, old[field]),
        )


def default_state(bound: bool) -> dict:
    """A bound contact is an acquaintance whose replies wait for the owner; anyone else a stranger left unanswered.
    The owner turns on replies one by one."""
    if bound:
        return {"disclosure_tier": "acquaintance", "reply_mode": "draft"}
    return {"disclosure_tier": "stranger", "reply_mode": "off"}


def state(db: sqlite3.Connection, user_id: str, character_id: str, now: str) -> dict:
    """The pair's state, created with the defaults the first time it is needed."""
    row = db.execute(
        "SELECT * FROM user_character_states WHERE user_id=? AND character_id=?", (user_id, character_id)
    ).fetchone()
    if row is None:
        user = get_user(db, user_id)
        defaults = default_state(user["contact_key"] is not None)
        db.execute(
            "INSERT INTO user_character_states "
            "(id, user_id, character_id, disclosure_tier, reply_mode, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (new_id(), user_id, character_id, defaults["disclosure_tier"], defaults["reply_mode"], now, now),
        )
        row = db.execute(
            "SELECT * FROM user_character_states WHERE user_id=? AND character_id=?", (user_id, character_id)
        ).fetchone()
    return row_dict(row, "state")


def update_state(db: sqlite3.Connection, user_id: str, character_id: str, changes: dict, now: str) -> dict:
    found = state(db, user_id, character_id, now)
    if not changes:
        return found
    fields = {key: dumps(value) if key == "state" else value for key, value in changes.items()}
    assignments = ", ".join(f"{key}=?" for key in fields)
    db.execute(
        f"UPDATE user_character_states SET {assignments}, updated_at=? WHERE user_id=? AND character_id=?",
        (*fields.values(), now, user_id, character_id),
    )
    return state(db, user_id, character_id, now)


def pairs(db: sqlite3.Connection, character_id: str) -> list[dict]:
    """Every user the character has a state with, with that state."""
    rows = db.execute(
        "SELECT s.*, u.contact_key, u.nickname FROM user_character_states s JOIN users u ON u.id = s.user_id "
        "WHERE s.character_id=? AND u.deleted_at IS NULL ORDER BY s.created_at",
        (character_id,),
    ).fetchall()
    return [{**dict(row), "state": json.loads(row["state"])} for row in rows]
