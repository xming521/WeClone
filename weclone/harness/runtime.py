"""The harness of one server: settings, databases, clock and model clients, built once and shared by its routes and
its background loop."""

import random
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from loguru import logger

from weclone.harness import characters, config
from weclone.harness.clock import Clock, SystemClock, iso, owner_zone
from weclone.harness.db import HarnessStore
from weclone.harness.knowledge import Libraries
from weclone.harness.plugins import Plugins
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs

if TYPE_CHECKING:
    from weclone.harness.codex import CodexReplier

# Requests out at once, at most: the settings' concurrency can lower it.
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
        """`reply_client` and `dream_client` replace the model clients built from the settings, `codex` makes replies
        come from this codex backend, and `store` replaces the business database, as a replay does; a replay leaves
        out the plugins it cannot use."""
        self.config_path = Path(config_path or config.settings_path())
        self.args = args or config.load(self.config_path)
        self.store = store or HarnessStore(config.data_dir(self.args))
        self.libraries = Libraries(self.store)
        self.clock = clock or SystemClock()
        self.zone = owner_zone(self.args.timezone)
        self.plugins = Plugins.load(self.args.plugins, replay=replay)
        self._given = {"reply": reply_client, "dream": dream_client, "codex": codex}
        # The model clients built from the settings, each with the model service it was built for.
        self._clients: dict[str, tuple[SimpleNamespace, Any]] = {}
        self._codex: CodexReplier | None = None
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

    def reply_backend(self) -> tuple[str, Any]:
        """What the next reply comes from: ("codex", the codex backend) or ("api", a model client), by the model
        service of the settings as it is now, so a change there takes effect from the next reply. A reply under way
        goes on with what it has. Raises when no model service is set up."""
        with self._clients_lock:
            for kind, given in (("codex", self._given["codex"]), ("api", self._given["reply"])):
                if given is not None:
                    return kind, given
            service = config.model_service(self.config_path)
            if service.llm_provider != "codex_exec":
                return "api", self._client("reply", service)
            if self._codex is None:
                from weclone.harness.codex import CodexReplier

                self._codex = CodexReplier(service)
            self._codex.service = service
            return "codex", self._codex

    def dream_client(self):
        """The model client of the background loop, on the same model service."""
        with self._clients_lock:
            return self._given["dream"] or self._client("dream", config.model_service(self.config_path))

    def _client(self, purpose: str, service: SimpleNamespace):
        """The client kept for `purpose`, built again once the service changed or the client stopped, as it does for
        good at the account's usage limit. The one before is let go, not closed: it may still be in use."""
        from weclone.data.agent.distill_profile import build_client

        kept = self._clients.get(purpose)
        if kept is None or kept[0] != service or kept[1].stopped is not None:
            workers = REPLY_WORKERS if purpose == "reply" else DREAM_WORKERS
            client = build_client(service, max_workers=min(workers, service.batch_size))
            kept = self._clients[purpose] = (service, client)
        return kept[1]

    def pair_lock(self, user_id: str, character_id: str) -> threading.Lock:
        """Held by a reply from storing the message it answers to storing itself, so that one pair's replies go one
        at a time, in order; other pairs' go on meanwhile."""
        with self._clients_lock:
            return self._pair_locks.setdefault((user_id, character_id), threading.Lock())

    def close(self) -> None:
        for _, client in self._clients.values():
            client.close(wait=False, cancel_futures=True)
        if self._codex is not None:
            self._codex.close()
