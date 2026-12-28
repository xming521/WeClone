"""The business database of a replay: one SQLite database in memory, dropped when the run ends.

It stands in for HarnessStore. Every operation is a savepoint released at its end, so an operation that fails leaves
nothing behind, as a transaction would; `undone` wraps the answer at a point, and everything it wrote goes once the
answer is recorded.
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from weclone.harness.db import migrations


class MemoryStore:
    snapshots_dir = None

    def __init__(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        for number, script in migrations():
            self.db.executescript(script)
            self.db.execute(f"PRAGMA user_version = {number}")
        # Taken by one operation at a time, and by an answer at a point for as long as it runs.
        self._lock = threading.RLock()
        self._depth = 0

    @contextmanager
    def _savepoint(self, *, keep: bool) -> Iterator[sqlite3.Connection]:
        with self._lock:
            name = f"s{self._depth}"
            self._depth += 1
            self.db.execute(f"SAVEPOINT {name}")
            try:
                yield self.db
            except BaseException:
                self.db.execute(f"ROLLBACK TO {name}")
                raise
            else:
                if not keep:
                    self.db.execute(f"ROLLBACK TO {name}")
            finally:
                self.db.execute(f"RELEASE {name}")
                self._depth -= 1

    def connect(self, *, write: bool = True):
        """One operation, as HarnessStore.connect."""
        return self._savepoint(keep=True)

    def undone(self):
        """A block whose writes are all undone at its end."""
        return self._savepoint(keep=False)
