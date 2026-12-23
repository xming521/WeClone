"""The owner's conclusions about the profile, kept apart from any build so they hold across rebuilds.

One database in the state directory, beside the web settings. A review names a fact by its fact key, which a build
carries over from the previous version by evidence (organize_memories), and records the machine version and evidence
the owner last acted on, so a later build tells whether the fact has changed since. Facts the owner added by hand,
and the domain summaries, live here too. Run files are only read.
"""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from weclone.utils import secure_storage

FILE_NAME = "conclusions.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_reviews (
    fact_key TEXT PRIMARY KEY, dim INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
    attr TEXT, value TEXT, location TEXT,
    machine_attr TEXT NOT NULL, machine_value TEXT NOT NULL,
    memory_keys TEXT NOT NULL, session_keys TEXT NOT NULL,
    version INTEGER NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fact_review_history (
    seq INTEGER PRIMARY KEY, fact_key TEXT NOT NULL, at TEXT NOT NULL, action TEXT NOT NULL,
    before_json TEXT, after_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS manual_facts (
    fact_key TEXT PRIMARY KEY, dim INTEGER NOT NULL, location TEXT NOT NULL, attr TEXT NOT NULL,
    value TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
    version INTEGER NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS domain_summaries (
    level TEXT NOT NULL CHECK(level IN ('full','normal','public')), domain TEXT NOT NULL,
    title TEXT NOT NULL, summary TEXT NOT NULL, input_sha256 TEXT NOT NULL, fact_ids TEXT NOT NULL,
    origin TEXT NOT NULL CHECK(origin IN ('generated','edited')),
    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
    suggested_title TEXT, suggested_summary TEXT,
    version INTEGER NOT NULL, at TEXT NOT NULL, PRIMARY KEY (level, domain)
);
"""


def default_path() -> Path:
    return secure_storage.configure()["state_dir"] / FILE_NAME


@contextmanager
def connect(path: Path | None = None):
    with secure_storage.encrypted_sqlite(path or default_path()) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        yield db


def review_candidates(path: Path | None = None) -> list[dict]:
    """Every reviewed fact as a candidate for fact keys: its key, dimension, the machine version the owner last acted
    on, and the memory and session keys that were its evidence then."""
    path = path or default_path()
    if not secure_storage.file_exists(path):
        return []
    with connect(path) as db:
        rows = db.execute(
            "SELECT fact_key, dim, machine_attr, machine_value, memory_keys, session_keys FROM fact_reviews"
        ).fetchall()
    return [
        {
            "key": row["fact_key"],
            "dim": row["dim"],
            "attr": row["machine_attr"],
            "value": row["machine_value"],
            "memory_keys": json.loads(row["memory_keys"]),
            "session_keys": json.loads(row["session_keys"]),
        }
        for row in rows
    ]


def shown_state(fact: dict, row: dict | None, memories: list[str]) -> dict:
    """What a run's fact shows with its review (a fact_reviews row), as the review page, the assistant export and
    the harness all read it: content, status, whether the owner has to look again, and the new machine version
    beside content the owner wrote."""
    machine = (fact["attr"], fact["value"])
    edited = (row["attr"], row["value"]) if row is not None and row["attr"] is not None else None
    shown = {"content": edited or machine, "status": "pending", "outdated": False, "suggestion": None}
    if row is None or (row["status"] == "pending" and edited is None):
        return shown
    if row["status"] == "rejected":
        if set(memories) <= set(json.loads(row["memory_keys"])):
            shown["status"] = "rejected"
            return shown
    elif (row["machine_attr"], row["machine_value"]) == machine:
        shown["status"] = row["status"]
        return shown
    shown["outdated"] = True
    if edited is not None and edited != machine:
        shown["suggestion"] = {"attr": machine[0], "value": machine[1]}
    return shown
