"""A replay run: the clone answers each chosen point of a replay set, with the deployed code.

What differs from a deployment:

- the clock is simulated: it jumps to the next message or the next thing the body clock has due, whichever comes
  first, so the nightly tidy-ups between messages happen in order, as they would have;
- the business database is in memory and dropped at the end; the real one is never opened for writing;
- the messages come from the replay set, the contact's and the owner's real ones alike;
- the library is the cutoff run's, built in memory, and no conclusion of the owner's is laid over it;
- every contact is bound to their contact of the history, at the tier a bound contact starts at, and answered at
  once; online memory extraction is off unless asked for.

At a point the clone answers what the contact said since the owner last spoke, and the answer is recorded and undone:
the owner's real reply goes into the history instead, so what comes after answers what the owner said. The frequency
control counts only the clone's answers of this run, which are in the run's records, not in the database.

The model's answers are kept by request (CachedClient), or with the codex backend by reply (CachedCodex), so a rerun
whose prompts did not change asks nothing again and records the same bytes. A run writes its directory: manifest.json and points.json, through secure_storage.
"""

import random
import sqlite3
import subprocess
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

from loguru import logger

from weclone.core.inference.llm_client import INCOMPLETE, LLMResponse
from weclone.data.agent.contacts import DEFAULT_REGISTRY_PATH
from weclone.data.agent.distill_profile import build_client
from weclone.data.agent.llm_cache import LLMCache, cache_key
from weclone.harness import characters, config, knowledge, tasks
from weclone.harness.chat import ChatService, insert_message
from weclone.harness.clock import SimulatedClock, owner_zone, parse
from weclone.harness.codex import CodexReplier
from weclone.harness.db import HarnessStore, dumps, seeded_ids
from weclone.harness.replay import sets
from weclone.harness.replay.store import MemoryStore
from weclone.harness.reply import Reply
from weclone.harness.runtime import DREAM_WORKERS, REPLY_WORKERS, Harness
from weclone.harness.tools import Tools
from weclone.prompts import harness as text
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs

FORMAT = 1
CHARACTER_ID = "replay"
# Points between two writes of the records, so a long run that stops keeps most of what it did.
CHECKPOINT = 20
MANIFEST = "manifest.json"
POINTS = "points.json"


class ReplayError(ValueError):
    pass


class CachedClient:
    """A model client whose answers are kept by request: what was asked, the tools offered, the service and its
    settings."""

    def __init__(self, client, cache: LLMCache, task: str):
        self.client = client
        self.cache = cache
        self.task = task
        self.max_workers = getattr(client, "max_workers", 1)
        self.hits = self.misses = 0
        self._lock = threading.Lock()
        # How often each request was sent since `begin`: a request sent again, as a regeneration is, is the next
        # answer of the model, kept apart from the first.
        self._sent: Counter = Counter()

    def begin(self) -> None:
        """Starts the requests of one point."""
        with self._lock:
            self._sent.clear()

    @property
    def stopped(self):
        return getattr(self.client, "stopped", None)

    def key(self, request) -> str:
        base = cache_key(
            self.task,
            *(
                getattr(self.client, name, None)
                for name in ("base_url", "model", "effort", "reasoning_effort", "extra_body")
            ),
            request.model,
            request.messages,
            request.tools,
            request.tool_choice,
            request.temperature,
            request.max_tokens,
            request.json_mode,
        )
        with self._lock:
            self._sent[base] += 1
            return cache_key(base, self._sent[base])

    def generate(self, request) -> LLMResponse:
        key = self.key(request)
        found = self.cache.get_many([key]).get(key)
        if found is not None:
            with self._lock:
                self.hits += 1
            return LLMResponse(ok=True, **found)
        response = self.client.generate(request)
        with self._lock:
            self.misses += 1
        if response.ok and response.finish_reason not in INCOMPLETE:
            answer = {
                "text": response.text,
                "parsed_json": response.parsed_json,
                "model": response.model,
                "finish_reason": response.finish_reason,
                "tool_calls": response.tool_calls,
                "message": response.message,
                "metadata": {"usage": response.metadata.get("usage")},
            }
            self.cache.put_many([(key, self.task, answer, response.model)])
        return response


class CachedCodex:
    """The codex backend with its replies kept whole, since Codex makes the requests of a reply itself: by what the
    reply was built from, blocks 1-7, and the tools and settings. The tool calls of a kept reply are run again in
    order; when one returns other than it did, as when the night's tidy-up changed what it reads, the reply is asked
    again."""

    def __init__(self, replier, cache: LLMCache):
        self.replier = replier
        self.cache = cache
        self.hits = self.misses = 0
        self._lock = threading.Lock()
        self._sent: Counter = Counter()

    def begin(self) -> None:
        """Starts the replies of one point."""
        with self._lock:
            self._sent.clear()

    def generate(self, key, built, tools: Tools, *, max_rounds: int, cancelled=None) -> Reply:
        base = cache_key(
            "harness_reply_codex",
            self.replier.service.model,
            self.replier.service.effort,
            built.system,
            built.history,
            built.turn,
            tools.specs,
            max_rounds,
        )
        with self._lock:
            self._sent[base] += 1
            entry = cache_key(base, self._sent[base])
        found = self.cache.get_many([entry]).get(entry)
        if found is not None and self.holds(found["rounds"], tools):
            with self._lock:
                self.hits += 1
            return Reply(**found)
        reply = self.replier.generate(key, built, tools, max_rounds=max_rounds, cancelled=cancelled)
        with self._lock:
            self.misses += 1
        if reply.error is None:
            kept = {
                "text": reply.text,
                "handoff": reply.handoff,
                "model": reply.model,
                "rounds": reply.rounds,
                "usage": reply.usage,
            }
            self.cache.put_many([(entry, "harness_reply_codex", kept, reply.model or "")])
        return reply

    @staticmethod
    def holds(rounds: list[dict], tools: Tools) -> bool:
        """Whether the kept calls return now what they did; if so `tools` has run them."""
        probe = Tools(tools.conversation, tools.args, set(tools.shown), tools.budget, tools.plugins)
        for asked, answered in zip(rounds[::2], rounds[1::2]):
            # A call past the limit was not run.
            if answered["content"] == text.NO_MORE_TOOLS:
                continue
            call = asked["tool_calls"][0]["function"]
            if probe.run(call["name"], call["arguments"]) != answered["content"]:
                return False
        vars(tools).update(vars(probe))
        return True

    def close(self) -> None:
        self.replier.close()


def code_version() -> dict:
    """The WeClone version and, in a checkout, its commit and whether it had changes."""
    found: dict = {}
    try:
        found["weclone"] = metadata.version("WeClone")
    except metadata.PackageNotFoundError:
        pass
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
        changes = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "weclone"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if commit.returncode == 0:
            found.update(commit=commit.stdout.strip(), changed=bool(changes.stdout.strip()))
    except (OSError, subprocess.SubprocessError):
        pass
    return found


def default_dir(args: HarnessArgs) -> Path:
    return config.data_dir(args) / "replay"


def model_service(config_path: Path | None):
    try:
        return config.model_service(config_path)
    except (OSError, ValueError) as exc:
        raise ReplayError(f"模型服务没有配置好：{exc}") from None


class Replay:
    def __init__(
        self,
        set_path: Path,
        *,
        points: str = "comparison",
        seed: int = 0,
        character: dict,
        args: HarnessArgs | None = None,
        config_path: Path | None = None,
        output: Path | None = None,
        online_memory: bool = False,
        limit: int | None = None,
        reply_client=None,
        dream_client=None,
        codex=None,
        cache_path: Path | None = None,
        registry_path: Path = DEFAULT_REGISTRY_PATH,
    ):
        """`character` is the clone's name, owner_rules and model_config. `reply_client` and `dream_client` replace
        the clients of the settings' model service, `codex` the codex backend."""
        self.set_path = Path(set_path)
        self.replay_set = sets.load(self.set_path)
        self.args = (args or config.load(config_path)).model_copy(deep=True)
        self.args.memory.online_extraction = online_memory
        self.zone = owner_zone(self.args.timezone)
        if str(self.zone) != self.replay_set["zone"]:
            raise ReplayError(
                f"时区和建回放集时不同（{self.replay_set['zone']}），请在 harness_args.timezone 里设成它"
            )
        self.points_name = points
        ids = sets.chosen(self.replay_set, points)
        self.ids = ids[:limit] if limit else ids
        self.seed = seed
        self.character = character
        self.online_memory = online_memory
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.output = Path(output or default_dir(self.args) / "runs" / f"{stamp}-{points}")
        root = default_dir(self.args)
        cache = LLMCache(cache_path or root / "llm_cache.sqlite")
        self._own_clients = []
        self.reply_client = self.codex = None
        if reply_client is None and codex is None:
            service = model_service(config_path)
            if service.llm_provider == "codex_exec":
                codex = CodexReplier(service)
            else:
                reply_client = build_client(service, max_workers=min(REPLY_WORKERS, service.batch_size))
            self._own_clients.append(codex or reply_client)
        if codex is not None:
            self.codex = CachedCodex(codex, cache)
            self.reply_model = {
                "backend": "codex",
                "model": codex.service.model,
                "effort": codex.service.effort,
            }
        else:
            self.reply_client = CachedClient(reply_client, cache, "harness_reply")
            self.reply_model = {
                "backend": "api",
                "model": getattr(reply_client, "model", None),
                "effort": getattr(reply_client, "reasoning_effort", None),
            }
        self.replies = self.codex or self.reply_client
        self.dream_client = None
        if online_memory:
            if dream_client is None:
                service = model_service(config_path)
                dream_client = build_client(service, max_workers=min(DREAM_WORKERS, service.batch_size))
                self._own_clients.append(dream_client)
            self.dream_client = CachedClient(dream_client, cache, "harness_online_memory")

        snapshot_id, data, report = knowledge.build_library(
            Path(self.replay_set["run"]), CHARACTER_ID, self.zone, registry_path
        )
        self.library = knowledge.Library(snapshot_id, deserialize(data))
        meta = {row["key"]: row["value"] for row in self.library.query("SELECT * FROM snapshot_meta")}
        if meta["cutoff"] != dumps(self.replay_set["cutoff"]):
            raise ReplayError("回放集和画像库的截止日不一致")
        self.library_report = report

        self.store = MemoryStore()
        self.clock = SimulatedClock(parse(self.replay_set["cutoff_at"]))
        self.harness = Harness(
            self.args,
            config_path=config_path,
            clock=self.clock,
            reply_client=self.reply_client,
            dream_client=self.dream_client,
            codex=self.codex,
            store=self.store,
            replay=True,
        )
        self.harness.libraries.owner_conclusions = False
        self.harness.libraries.put(CHARACTER_ID, self.library)
        self.service = ChatService(self.harness)
        self.tier = characters.default_state(True)["disclosure_tier"]
        self.users: dict[str, str] = {}
        # (shape table group, bucket) of each answer of this run that was sent, for the frequency control.
        self.taken: list[tuple[str, str]] = []
        self.records: list[dict] = []

    def setup(self) -> None:
        """The clone, its library and a user for each contact of the set, at the cutoff."""
        with self.store.connect() as db:
            now = self.harness.now_iso()
            characters.create_character(db, self.character["name"], now, CHARACTER_ID)
            characters.update_character(
                db,
                CHARACTER_ID,
                {
                    "owner_rules": self.character.get("owner_rules") or "",
                    "model_config": self.character.get("model_config") or {},
                },
                now,
            )
            db.execute(
                "INSERT INTO knowledge_snapshots (id, character_id, file, sha256, status, report, created_at, "
                "updated_at) VALUES (?, ?, '', '', 'active', ?, ?, ?)",
                (self.library.snapshot_id, CHARACTER_ID, dumps(self.library_report), now, now),
            )
            for key in sorted({m["contact"] for m in self.replay_set["messages"]}):
                user = characters.create_user(db, now, contact_key=key)
                characters.state(db, user["id"], CHARACTER_ID, now)
                characters.update_state(
                    db, user["id"], CHARACTER_ID, {"disclosure_tier": self.tier, "reply_mode": "auto"}, now
                )
                self.users[key] = user["id"]

    def write(self, message: dict) -> None:
        with self.store.connect() as db:
            now = self.harness.now_iso()
            owner = message["side"] == "owner"
            insert_message(
                db,
                user_id=self.users[message["contact"]],
                character_id=CHARACTER_ID,
                author="owner" if owner else "contact",
                content=message["text"],
                status="sent" if owner else "received",
                now=now,
                sent_at=now if owner else None,
            )

    def answer(self, point: dict) -> dict:
        """The clone's answer at a point, recorded, then undone."""
        conversation = self.service.conversation(CHARACTER_ID, self.users[point["contact"]])
        conversation.taken = list(self.taken)
        with self.store.undone():
            outcome = self.service.respond(conversation, random.Random(f"{self.seed}:{point['id']}"))
        if outcome.status == "done" and outcome.shape and "group" in outcome.shape:
            self.taken.append((outcome.shape["group"], outcome.shape["bucket"]))
        return {
            "point": point["id"],
            "contact": point["contact"],
            "at": point["at"],
            "status": outcome.status,
            "decision": outcome.decision,
            "handoff_reason": outcome.result.handoff,
            "messages": outcome.lines,
            "raw_output": outcome.result.text,
            "regenerations": outcome.regenerations,
            "error": outcome.error_code,
            "prompt": outcome.built.messages,
            "rounds": outcome.result.rounds,
            "blocks": outcome.built.blocks,
            # Without the time each took, so that a rerun records the same.
            "tools": [
                {
                    "name": call["name"],
                    "arguments": call["arguments"],
                    "items": [{"key": key, "text": item} for key, item in items],
                    **({"error": call["error"]} if "error" in call else {}),
                }
                for call, items in zip(outcome.calls, outcome.returned)
            ],
            "shape_drawn": outcome.drawn,
            "shape_actual": outcome.shape,
            "usage": {**outcome.usage, "model": outcome.result.model},
        }

    def manifest(self, started: str, finished: str | None) -> dict:
        return {
            "format": FORMAT,
            "set": {
                "path": str(self.set_path.resolve()),
                "sha256": sets.file_digest(self.set_path),
                "cutoff": self.replay_set["cutoff"],
                "points": self.points_name,
                "count": len(self.ids),
            },
            "library": {"run": self.replay_set["run"], "snapshot_id": self.library.snapshot_id},
            "harness_args": self.args.model_dump(mode="json"),
            "reply_model": self.reply_model,
            "prompt_version": text.PROMPT_VERSION,
            "extraction_version": text.EXTRACTION_VERSION if self.online_memory else None,
            "plugins": self.harness.plugins.versions,
            "code": code_version(),
            "seed": self.seed,
            "disclosure_tier": self.tier,
            "online_memory": self.online_memory,
            "character": {
                "name": self.character["name"],
                "owner_rules": self.character.get("owner_rules") or "",
                "model_config": self.character.get("model_config") or {},
            },
            "started_at": started,
            "finished_at": finished,
            "points_done": len(self.records),
            "cache": {"hits": self.replies.hits, "misses": self.replies.misses},
        }

    def save(self, started: str, finished: str | None = None) -> None:
        secure_storage.write_json(self.output / POINTS, self.records)
        secure_storage.write_json(self.output / MANIFEST, self.manifest(started, finished))

    def run(self) -> Path:
        started = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            raise ReplayError(f"运行目录不是空的：{self.output}")
        chosen = set(self.ids)
        by_last = {p["ask"][-1]: p for p in self.replay_set["points"] if p["id"] in chosen}
        messages = self.replay_set["messages"]
        end = max(by_last, default=-1)
        try:
            # Ids follow from the seed too, so that what the clone is shown, its tools' items included, is the same
            # in a rerun.
            with seeded_ids(f"{self.seed}"):
                self.setup()
                body = tasks.BodyClock(self.harness, CHARACTER_ID)
                wake = self.tick(body)
                for index, message in enumerate(messages[: end + 1]):
                    at = parse(message["at"])
                    while wake <= at:
                        self.clock.set(wake)
                        wake = self.tick(body)
                    self.clock.set(at)
                    self.write(message)
                    point = by_last.get(index)
                    if point is None:
                        continue
                    self.replies.begin()
                    self.records.append(self.answer(point))
                    logger.info(f"回放：{len(self.records)}/{len(by_last)} 个点")
                    if len(self.records) % CHECKPOINT == 0:
                        self.save(started)
            self.save(started, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        except BaseException:
            self.save(started)
            raise
        finally:
            for client in self._own_clients:
                if isinstance(client, CodexReplier):
                    client.close()
                else:
                    client.close(wait=False, cancel_futures=True)
        return self.output

    def tick(self, body: tasks.BodyClock) -> datetime:
        """What the body clock has due now; when it is next due, always later than now."""
        now = self.clock.now()
        return max(body.tick(), now + timedelta(seconds=1))


def deserialize(data: bytes) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.deserialize(data)
    db.row_factory = sqlite3.Row
    return db


def deployed_characters(args: HarnessArgs) -> list[dict]:
    """Id, name, owner rules and model settings of each clone of the business database, read without writing it."""
    path = HarnessStore(config.data_dir(args)).path
    if not secure_storage.file_exists(path):
        return []
    # Read as it is, without the upgrade an operation of the store would make first.
    with secure_storage.encrypted_sqlite(path) as db:
        db.row_factory = sqlite3.Row
        found = characters.list_characters(db)
    return [{key: c[key] for key in ("id", "name", "owner_rules", "model_config")} for c in found]
