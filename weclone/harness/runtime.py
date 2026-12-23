"""The harness of one server: settings, databases, clock and model clients, built once and shared by its routes and
its background loop."""

import random
import threading
from datetime import datetime
from pathlib import Path

from loguru import logger

from weclone.harness import characters, config
from weclone.harness.clock import Clock, SystemClock, iso, owner_zone
from weclone.harness.db import HarnessStore
from weclone.harness.knowledge import Libraries
from weclone.harness.plugins import Plugins
from weclone.utils import secure_storage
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
        codex=None,
        replay: bool = False,
    ):
        """`reply_client` and `dream_client` replace the model clients built from the settings, `codex` the codex
        backend and `store` the business database, as a replay does; a replay leaves out the plugins it cannot
        use."""
        self.config_path = Path(config_path or config.settings_path())
        self.args = args or config.load(self.config_path)
        self.store = store or HarnessStore(config.data_dir(self.args))
        self.libraries = Libraries(self.store)
        self.clock = clock or SystemClock()
        self.zone = owner_zone(self.args.timezone)
        self.plugins = Plugins.load(self.args.plugins, replay=replay)
        self._clients = {"reply": reply_client, "dream": dream_client}
        # The model service each client built here talks to.
        self._services: dict[str, dict] = {}
        self._codex = codex
        self._clients_lock = threading.Lock()
        self._pair_locks: dict[tuple[str, str], threading.Lock] = {}
        # Draws of the frequency control; a replay seeds it.
        self.random = random.Random()
        # Whether this server is the one running the clones' background work (background.run).
        self.serving = False

    def now(self) -> datetime:
        return self.clock.now()

    def now_iso(self) -> str:
        return iso(self.clock.now())

    def keep_key(self) -> None:
        """In encrypted mode, once there is a clone: keeps the data key of the current context on this machine, since
        the clone works between the owner's visits and after a restart. Called where a clone is made and at each
        sign-in, which brings back a key that is gone."""
        if not secure_storage.is_encrypted_mode() or not self.store.exists():
            return
        try:
            with self.store.connect(write=False) as db:
                if not characters.list_characters(db):
                    return
            secure_storage.keep_key()
        except (secure_storage.SecurityError, OSError) as exc:
            logger.warning(f"没能在本机记住数据密钥，服务重启后要登录一次网页，AI 分身才会工作：{exc}")

    def client(self, purpose: str):
        """The model client for replies ("reply") or for the background loop ("dream"), built on first use from the
        API model service of the settings, and again once the owner has changed it there. The one before is let go,
        not closed: a reply may still be under way with it."""
        with self._clients_lock:
            if self._clients[purpose] is None or purpose in self._services:
                from weclone.core.inference.llm_client import build_llm_client, load_api_config

                service = load_api_config(self.config_path)
                if self._clients[purpose] is None or service != self._services[purpose]:
                    self._clients[purpose] = build_llm_client(
                        "api", **service, max_workers=REPLY_WORKERS if purpose == "reply" else DREAM_WORKERS
                    )
                    self._services[purpose] = service
            return self._clients[purpose]

    def codex(self):
        """The codex backend, for `backend: codex`; its app-server starts with the first reply."""
        with self._clients_lock:
            if self._codex is None:
                from weclone.harness.codex import CodexReplier

                self._codex = CodexReplier(config.codex_command(self.config_path), self.args.codex)
            return self._codex

    def pair_lock(self, user_id: str, character_id: str) -> threading.Lock:
        """Held by a reply from storing the message it answers to storing itself, so that one pair's replies go one
        at a time, in order; other pairs' go on meanwhile."""
        with self._clients_lock:
            return self._pair_locks.setdefault((user_id, character_id), threading.Lock())

    def close(self) -> None:
        for client in self._clients.values():
            if client is not None and hasattr(client, "close"):
                client.close(wait=False, cancel_futures=True)
        if self._codex is not None:
            self._codex.close()
