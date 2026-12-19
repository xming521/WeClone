"""The harness of one server: settings, databases, clock and model clients, built once and shared by its routes and
its background loop."""

import random
import threading
from datetime import datetime
from pathlib import Path

from weclone.harness import config
from weclone.harness.clock import Clock, SystemClock, iso, owner_zone
from weclone.harness.db import HarnessStore
from weclone.harness.knowledge import Libraries
from weclone.utils.config_models import HarnessArgs

# Replies come one per contact at a time; a few contacts may be answered at once.
REPLY_WORKERS = 4
# The background loop's own client, so that a night's extraction never holds up a reply.
DREAM_WORKERS = 4


class Harness:
    def __init__(
        self,
        args: HarnessArgs | None = None,
        *,
        config_path: Path | None = None,
        clock: Clock | None = None,
        reply_client=None,
        dream_client=None,
        store=None,
    ):
        """`reply_client` and `dream_client` replace the model clients built from the settings, and `store` the
        business database, as a replay does."""
        self.config_path = Path(config_path or config.settings_path())
        self.args = args or config.load(self.config_path)
        self.store = store or HarnessStore(config.data_dir(self.args))
        self.libraries = Libraries(self.store)
        self.clock = clock or SystemClock()
        self.zone = owner_zone(self.args.timezone)
        self._clients = {"reply": reply_client, "dream": dream_client}
        self._clients_lock = threading.Lock()
        self._pair_locks: dict[tuple[str, str], threading.Lock] = {}
        # Draws of the frequency control; a replay seeds it.
        self.random = random.Random()

    def now(self) -> datetime:
        return self.clock.now()

    def now_iso(self) -> str:
        return iso(self.clock.now())

    def client(self, purpose: str):
        """The model client for replies ("reply") or for the background loop ("dream"), built on first use from the
        API model service of the settings."""
        with self._clients_lock:
            if self._clients[purpose] is None:
                from weclone.core.inference.llm_client import build_llm_client

                self._clients[purpose] = build_llm_client(
                    "api",
                    config_path=self.config_path,
                    max_workers=REPLY_WORKERS if purpose == "reply" else DREAM_WORKERS,
                )
            return self._clients[purpose]

    def pair_lock(self, user_id: str, character_id: str) -> threading.Lock:
        """Held by a reply from storing the message it answers to storing itself, so that one pair's replies go one
        at a time, in order; other pairs' go on meanwhile."""
        with self._clients_lock:
            return self._pair_locks.setdefault((user_id, character_id), threading.Lock())

    def close(self) -> None:
        for client in self._clients.values():
            if client is not None and hasattr(client, "close"):
                client.close(wait=False, cancel_futures=True)
