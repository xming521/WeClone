"""The business database: one SQLite file opened per operation.

In encrypted mode each operation reads the file into memory and writes it back whole when it changed, as the review
database does (secure_storage.encrypted_sqlite), holding the file's lock while it runs. A chat turn is two short
operations around the model call, so no lock is held while the model writes. In plaintext mode the file is used in
place, in WAL mode, and a write operation starts with BEGIN IMMEDIATE so that writers queue rather than interleave.
"""

import json
import random
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import resources
from pathlib import Path
from typing import Any

from filelock import FileLock

from weclone.utils import secure_storage

FILE_NAME = "harness.sqlite3"
SNAPSHOTS_DIR = "snapshots"


def migrations() -> list[tuple[int, str]]:
    """The schema's migrations as (version, script), in order: migrations/NNN_name.sql."""
    found = []
    for item in resources.files(__package__).joinpath("migrations").iterdir():
        if item.name.endswith(".sql"):
            found.append((int(item.name.split("_", 1)[0]), item.read_text(encoding="utf-8")))
    found.sort()
    if [version for version, _ in found] != list(range(1, len(found) + 1)):
        raise RuntimeError("Harness migrations must be numbered 001, 002, ... without gaps")
    return found


def migrate(db: sqlite3.Connection, lock: Path) -> None:
    """Brings the schema up to date. The version is read again under `lock`, so that two processes opening a new
    file migrate it once."""
    steps = migrations()
    if db.execute("PRAGMA user_version").fetchone()[0] == len(steps):
        return
    with FileLock(str(lock)):
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version > len(steps):
            raise RuntimeError("The harness database is newer than this WeClone; update WeClone")
        for number, script in steps[version:]:
            db.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")


class HarnessStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / FILE_NAME

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / SNAPSHOTS_DIR

    def exists(self) -> bool:
        return secure_storage.file_exists(self.path)

    @contextmanager
    def connect(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        """One operation. A write operation commits when the block ends without an error."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # After a password reset the clones start over.
        secure_storage.set_aside_other_generation(self.path)
        with secure_storage.encrypted_sqlite(self.path) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA busy_timeout = 10000")
            if not secure_storage.is_encrypted_mode():
                db.execute("PRAGMA journal_mode = WAL")
            migrate(db, self.path.with_name(self.path.name + ".migrate.lock"))
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db


# Where ids come from when not at random: a replay seeds it, so that a rerun makes the same ids.
_seeded_ids: ContextVar[random.Random | None] = ContextVar("seeded_ids", default=None)


def new_id() -> str:
    seeded = _seeded_ids.get()
    if seeded is None:
        return str(uuid.uuid4())
    return str(uuid.UUID(int=seeded.getrandbits(128), version=4))


@contextmanager
def seeded_ids(seed: str) -> Iterator[None]:
    """Ids made in this block, and in the work it hands to other threads with its context, follow from `seed`."""
    token = _seeded_ids.set(random.Random(seed))
    try:
        yield
    finally:
        _seeded_ids.reset(token)


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def row_dict(row: sqlite3.Row | None, *json_fields: str) -> dict | None:
    if row is None:
        return None
    found = dict(row)
    for name in json_fields:
        if found.get(name) is not None:
            found[name] = json.loads(found[name])
    return found
