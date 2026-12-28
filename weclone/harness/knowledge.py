"""The profile library: a build-profile run gathered into one read-only SQLite file, and its use at run time.

An import reads a run (its chat snapshot, memories, facts, topics, style and interaction rhythm) with the contact
registry outside it, checks it, and writes snapshots/<snapshot_id>.sqlite3, which becomes the character's active
library. It calls no model: the same inputs give the same library, whose id is the digest of those inputs, so
importing an old run again brings its library back. Any failed check leaves no file and the active library as it
was.

Items are named by stable keys: contacts by contact key, episodes by session key, records by memory key, facts by fact
key. P ids are aliases that a password reset renumbers, so the library turns every P id, and the mark a record uses
for its chat's contact, into a placeholder holding the contact key; the prompt renders it as "对方" or "某人", and the
owner's mark as "你".

The owner's conclusions are not in the library. They live in the conclusions database and are laid over it whenever
it is read, so an edit on the review page reaches the next reply.
"""

import hashlib
import json
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import Path

from weclone.data.agent import conclusions, visibility
from weclone.data.agent.chat_snapshot import MANIFEST_NAME
from weclone.data.agent.contacts import DEFAULT_REGISTRY_PATH
from weclone.data.agent.profile_pipeline import (
    PROFILE_FILE,
    PROFILE_FORMAT,
    RHYTHM_FILE,
    STYLE_DIR,
    level_of,
    read_status,
)
from weclone.harness.clock import iso, parse
from weclone.harness.db import HarnessStore, dumps
from weclone.prompts.memory_organization import SENSITIVITY_LEVELS
from weclone.prompts.people import CONTACT, OWNER
from weclone.utils import secure_storage

FORMAT = 2
PROFILE_DIMS = (1, 2, 3, 4, 5, 8)
ORGANIZED_FILE = "memory_organization/organized_memories.json"
RECORDS_FILE = "memory_organization/records.json"
CLASSIFICATIONS_FILE = "memory_organization/classifications.json"
# A P id in a fact, with the remark in brackets the model may have copied after it: the owner's own notes often sit
# there, so they go with the id.
P_MENTION = re.compile(r"(?<![A-Za-z0-9_])(P[1-9]\d*)(?!\d)(?:\s*[（(][^（）()]{0,30}[）)])?")
PLACEHOLDER = re.compile(r"\{\{c:([0-9a-f]{16})\}\}")
SOMEONE = "某人"

SCHEMA = """
CREATE TABLE snapshot_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE contacts (
    contact_key TEXT PRIMARY KEY, contact_id TEXT NOT NULL, chat_with TEXT NOT NULL, relation_label TEXT NOT NULL,
    relation TEXT NOT NULL, first_at TEXT, last_at TEXT
);
CREATE TABLE episodes (
    episode_key TEXT PRIMARY KEY, contact_key TEXT NOT NULL REFERENCES contacts (contact_key),
    start_at TEXT NOT NULL, end_at TEXT NOT NULL, messages TEXT NOT NULL, chars INTEGER NOT NULL,
    extracted INTEGER NOT NULL
);
CREATE INDEX episodes_contact_idx ON episodes (contact_key, start_at);
CREATE TABLE records (
    record_key TEXT PRIMARY KEY, episode_key TEXT NOT NULL REFERENCES episodes (episode_key),
    contact_key TEXT NOT NULL, kind TEXT NOT NULL, type TEXT NOT NULL, content TEXT NOT NULL, sample_at TEXT NOT NULL,
    importance INTEGER, confidence INTEGER, tags TEXT NOT NULL, people TEXT NOT NULL, mentions TEXT NOT NULL,
    locations TEXT NOT NULL, sensitivity TEXT NOT NULL
);
CREATE TABLE facts (
    fact_key TEXT PRIMARY KEY, dim INTEGER NOT NULL, domain TEXT, topic TEXT, attr TEXT NOT NULL,
    value TEXT NOT NULL, value_template TEXT NOT NULL, routable INTEGER NOT NULL, first_at TEXT, last_at TEXT,
    sources TEXT NOT NULL, mentions TEXT NOT NULL, source_types TEXT NOT NULL, support INTEGER NOT NULL,
    change TEXT, sensitivity TEXT NOT NULL, time_scope TEXT, peer TEXT
);
CREATE TABLE fact_sources (
    fact_key TEXT NOT NULL REFERENCES facts (fact_key), record_key TEXT NOT NULL REFERENCES records (record_key),
    PRIMARY KEY (fact_key, record_key)
);
CREATE TABLE domains (name TEXT PRIMARY KEY, description TEXT NOT NULL, position INTEGER NOT NULL);
CREATE TABLE topics (
    domain TEXT NOT NULL, name TEXT NOT NULL, position INTEGER NOT NULL, PRIMARY KEY (domain, name)
);
CREATE TABLE style_traits (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE style_runs (path TEXT NOT NULL, manifest TEXT NOT NULL, groups TEXT NOT NULL);
CREATE TABLE interaction_traits (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class LibraryError(ValueError):
    """A check the run failed; nothing was written."""


def placeholder(contact_key: str) -> str:
    return f"{{{{c:{contact_key}}}}}"


def templated(value: str, keys_by_id: dict[str, str]) -> tuple[str, set[str], int]:
    """A fact's text as a template: each P id written in it, with the owner's note after it, becomes its contact's
    placeholder, so that neither the id nor the note reaches a prompt. An id no contact has becomes 某人. Returns the
    template, the contacts named and how many ids were unknown."""
    named: set[str] = set()
    unknown = 0

    def replace(match) -> str:
        nonlocal unknown
        key = keys_by_id.get(match.group(1))
        if key is None:
            unknown += 1
            return SOMEONE
        named.add(key)
        return placeholder(key)

    return P_MENTION.sub(replace, value), named, unknown


def render(text: str, current: str | None) -> str:
    """A template written for the prompt: the owner as 你, the contact being talked to as 对方, any other as 某人."""
    return PLACEHOLDER.sub(lambda m: "对方" if m.group(1) == current else SOMEONE, text).replace(OWNER, "你")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(run: Path, name: str | Path, inputs: dict) -> object | None:
    path = run / name
    if not secure_storage.file_exists(path):
        return None
    data = secure_storage.read_bytes(path)
    inputs[str(name)] = _digest(data)
    return json.loads(data)


def _time(text: str | None, zone: tzinfo, where: str) -> str | None:
    if not text:
        return None
    try:
        return iso(parse(str(text), zone))
    except ValueError as exc:
        raise LibraryError(f"时间无法解析：{where}") from exc


def _level(value, where: str) -> str:
    if value not in SENSITIVITY_LEVELS:
        raise LibraryError(f"隐私等级不合法：{where}")
    return value


def _registry(path: Path) -> dict[str, str]:
    """P id to contact key."""
    if not secure_storage.file_exists(path):
        raise LibraryError("找不到联系人登记表")
    registry = secure_storage.read_json(path)
    return {cid: key for key, cid in registry.items()}


def build_library(run: Path, character_id: str, zone: tzinfo, registry_path: Path = DEFAULT_REGISTRY_PATH):
    """The library of a run as (snapshot_id, database bytes, report). Raises LibraryError on any failed check."""
    run = Path(run)
    inputs: dict[str, str] = {}
    manifest = _read(run, f"people/{MANIFEST_NAME}", inputs)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("contacts"), list):
        raise LibraryError("这个 run 没有聊天快照（people/manifest.json）")
    keys_by_id = _registry(Path(registry_path))
    organized = _read(run, ORGANIZED_FILE, inputs)
    hierarchy = _read(run, PROFILE_FILE, inputs)
    if organized is not None and organized.get("format") != PROFILE_FORMAT:
        raise LibraryError("这个画像不是这个版本的 WeClone 构建的，请重新构建")
    records_in = _read(run, RECORDS_FILE, inputs)
    classifications = _read(run, CLASSIFICATIONS_FILE, inputs)
    rhythm = _read(run, RHYTHM_FILE, inputs)
    # A run built up to a cutoff holds nothing said from it on, in every part.
    cutoff = _time(manifest.get("cutoff"), zone, "截止日")
    if rhythm is not None and rhythm.get("cutoff") != manifest.get("cutoff"):
        raise LibraryError("互动节奏和聊天快照的截止日不一致，请重新构建画像")

    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)

    # Contacts and their episodes.
    contacts: dict[str, dict] = {}
    for item in manifest["contacts"]:
        cid = item.get("chat_with_id")
        if cid not in keys_by_id:
            raise LibraryError("聊天快照里有联系人不在登记表里")
        contacts[keys_by_id[cid]] = {
            "contact_id": cid,
            "chat_with": item.get("chat_with") or "",
            "relation_label": item.get("relation") or "",
        }
    # Which contact each P id of this run is: the part of the registry the library depends on.
    inputs["contacts"] = _digest(dumps(sorted((c["contact_id"], k) for k, c in contacts.items())).encode())
    episodes: dict[str, dict] = {}
    for key, contact in contacts.items():
        path = run / "people" / f"{contact['contact_id']}.json"
        if not secure_storage.file_exists(path):
            raise LibraryError("聊天快照缺少联系人的片段文件")
        data = secure_storage.read_bytes(path)
        inputs[f"people/{contact['contact_id']}.json"] = _digest(data)
        for session in json.loads(data):
            ekey = session["id"]
            if ekey in episodes or session.get("chat_with_id") != contact["contact_id"]:
                raise LibraryError("片段和联系人对不上")
            messages = [
                {"role": m["role"], "content": m["content"], "time": _time(m["time"], zone, "片段消息")}
                for m in session["messages"]
            ]
            if not messages:
                raise LibraryError("聊天快照里有空片段")
            if cutoff is not None and messages[-1]["time"] >= cutoff:
                raise LibraryError("聊天快照里有截止日之后的聊天")
            episodes[ekey] = {
                "contact_key": key,
                "start_at": messages[0]["time"],
                "end_at": messages[-1]["time"],
                "messages": messages,
                "chars": sum(len(m["content"]) for m in messages),
            }

    # Records: the memories of the run, with their privacy levels and the contacts they name.
    records: dict[str, dict] = {}
    if records_in is not None:
        labels = {item["id"]: item for item in classifications or []}
        for row in records_in:
            rid = row["id"]
            if rid not in labels:
                raise LibraryError("分类结果没有覆盖全部记录，请重新构建画像")
            label = labels[rid]
            if "mentions" not in label:
                raise LibraryError("分类结果没有提到的联系人（mentions），请用新版重新构建画像")
            episode = episodes.get(row["sample"])
            if episode is None:
                raise LibraryError("有记录找不到它的片段")
            if row.get("peer") is not None and keys_by_id.get(row["peer"]) != episode["contact_key"]:
                raise LibraryError("有记录的聊天对象和它的片段对不上")
            mentions = []
            for cid in label["mentions"]:
                if cid not in keys_by_id:
                    raise LibraryError("记录提到的联系人不在登记表里")
                if keys_by_id[cid] != episode["contact_key"]:
                    mentions.append(keys_by_id[cid])
            contact = placeholder(episode["contact_key"])
            records[rid] = {
                "episode_key": row["sample"],
                "contact_key": episode["contact_key"],
                "kind": row["kind"],
                "type": row.get("type", row["kind"]),
                "content": row["content"].replace(CONTACT, contact),
                "sample_at": _time(row["sample_time"], zone, "记录") or episode["end_at"],
                "importance": row.get("importance"),
                "confidence": row.get("confidence"),
                "tags": row.get("tags", []),
                # The two sides themselves are no names to search by.
                "people": [
                    name.replace(CONTACT, contact)
                    for name in row.get("people", [])
                    if name not in (OWNER, CONTACT)
                ],
                "mentions": sorted(set(mentions)),
                "locations": row.get("locations", []),
                "sensitivity": _level(label["sensitivity"], "记录"),
            }
        if len(labels) != len(records):
            raise LibraryError("分类结果里有不属于这次构建的记录")

    # Facts of all eight dimensions, each with its topic in the profile tree.
    facts: list[dict] = []
    unresolved = 0
    if organized is not None:
        if hierarchy is not None and hierarchy.get("input_sha256") != inputs[ORGANIZED_FILE]:
            raise LibraryError("画像树和整理结果不是同一次构建的")
        topics = {fact["key"]: fact.get("topic") for fact in (hierarchy or {}).get("facts", [])}
        for fact in organized["facts"]:
            source_ids = fact["source_ids"]
            if any(sid not in records for sid in source_ids):
                raise LibraryError("有事实的来源记录找不到")
            sources = sorted({records[sid]["contact_key"] for sid in source_ids})
            mentioned = {key for sid in source_ids for key in records[sid]["mentions"]}
            template, named, unknown = templated(fact["value"], keys_by_id)
            # The attribute is templated when read (see facts), as the owner may rename it.
            _, named_by_attr, unknown_in_attr = templated(fact["attr"], keys_by_id)
            mentioned |= named | named_by_attr
            unresolved += unknown + unknown_in_attr
            if fact.get("peer") is not None and fact["peer"] not in keys_by_id:
                raise LibraryError("事实的聊天对象不在登记表里")
            times = sorted(records[sid]["sample_at"] for sid in source_ids)
            facts.append(
                {
                    "fact_key": fact["key"],
                    "dim": fact["dim"],
                    "domain": fact.get("domain"),
                    "topic": topics.get(fact["key"]),
                    "attr": fact["attr"],
                    "value": fact["value"],
                    "value_template": template,
                    "routable": int(fact["dim"] in PROFILE_DIMS),
                    "first_at": times[0] if times else None,
                    "last_at": times[-1] if times else None,
                    "sources": sources,
                    # Sources too: one that is not the only source is capped when named (see visibility.visible).
                    "mentions": sorted(mentioned),
                    "source_types": dict(Counter(records[sid]["type"] for sid in source_ids)),
                    "support": fact.get("support_count", len(source_ids)),
                    "change": fact.get("change"),
                    "sensitivity": _level(fact.get("sensitivity"), "事实"),
                    "time_scope": fact.get("time_scope"),
                    # The contact whose chats a fact of dimension 6 was gathered from, not always whom it is about.
                    "peer": keys_by_id.get(fact.get("peer")),
                    "source_ids": source_ids,
                }
            )
        if len({fact["fact_key"] for fact in facts}) != len(facts):
            raise LibraryError("事实键重复")

    for key, contact in contacts.items():
        times = [e["start_at"] for e in episodes.values() if e["contact_key"] == key]
        ends = [e["end_at"] for e in episodes.values() if e["contact_key"] == key]
        relation = ((organized or {}).get("peers", {}).get(contact["contact_id"]) or {}).get("relation") or ""
        db.execute(
            "INSERT INTO contacts VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                contact["contact_id"],
                contact["chat_with"],
                contact["relation_label"],
                relation,
                min(times, default=None),
                max(ends, default=None),
            ),
        )
    extracted = {record["episode_key"] for record in records.values()}
    db.executemany(
        "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                k,
                e["contact_key"],
                e["start_at"],
                e["end_at"],
                dumps(e["messages"]),
                e["chars"],
                int(k in extracted),
            )
            for k, e in sorted(episodes.items())
        ],
    )
    db.executemany(
        "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                k,
                r["episode_key"],
                r["contact_key"],
                r["kind"],
                r["type"],
                r["content"],
                r["sample_at"],
                r["importance"],
                r["confidence"],
                dumps(r["tags"]),
                dumps(r["people"]),
                dumps(r["mentions"]),
                dumps(r["locations"]),
                r["sensitivity"],
            )
            for k, r in sorted(records.items())
        ],
    )
    for fact in facts:
        db.execute(
            "INSERT INTO facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                fact["fact_key"],
                fact["dim"],
                fact["domain"],
                fact["topic"],
                fact["attr"],
                fact["value"],
                fact["value_template"],
                fact["routable"],
                fact["first_at"],
                fact["last_at"],
                dumps(fact["sources"]),
                dumps(fact["mentions"]),
                dumps(fact["source_types"]),
                fact["support"],
                fact["change"],
                fact["sensitivity"],
                fact["time_scope"],
                fact["peer"],
            ),
        )
        db.executemany(
            "INSERT INTO fact_sources VALUES (?, ?)", [(fact["fact_key"], sid) for sid in fact["source_ids"]]
        )
    for position, domain in enumerate((hierarchy or organized or {}).get("domains", []), 1):
        db.execute(
            "INSERT INTO domains VALUES (?, ?, ?)", (domain["name"], domain.get("description", ""), position)
        )
        for index, topic in enumerate(domain.get("topics", []), 1):
            db.execute("INSERT INTO topics VALUES (?, ?, ?)", (domain["name"], topic["name"], index))
    if rhythm is not None:
        db.executemany(
            "INSERT INTO interaction_traits VALUES (?, ?)", [(k, dumps(v)) for k, v in sorted(rhythm.items())]
        )
    from weclone.harness import style

    style.import_style(db, run, inputs, keys_by_id)

    # Times of the history are read in the zone, so another zone makes another library.
    snapshot_id = _digest(
        dumps({"format": FORMAT, "character": character_id, "zone": str(zone), "inputs": inputs}).encode()
    )[:16]
    times = sorted(t for e in episodes.values() for t in (e["start_at"], e["end_at"]))
    report = {
        "contacts": len(contacts),
        "episodes": len(episodes),
        "records": len(records),
        "facts": len(facts),
        "facts_by_change": dict(Counter(fact["change"] or "new" for fact in facts)),
        "facts_by_level": dict(Counter(fact["sensitivity"] for fact in facts)),
        "records_by_level": dict(Counter(r["sensitivity"] for r in records.values())),
        "unresolved_contact_ids": unresolved,
        "orphan_conclusions": len(
            {row["key"] for row in conclusions.review_candidates()} - {fact["fact_key"] for fact in facts}
        ),
        "style": bool(db.execute("SELECT COUNT(*) FROM style_runs WHERE path=?", (STYLE_DIR,)).fetchone()[0]),
        "interaction": rhythm is not None,
    }
    meta = {
        "snapshot_id": snapshot_id,
        "character_id": character_id,
        "format": FORMAT,
        "data_start": times[0] if times else None,
        "data_end": times[-1] if times else None,
        "cutoff": manifest.get("cutoff"),
        "inputs": inputs,
        "run": str(run),
        "counts": {k: report[k] for k in ("contacts", "episodes", "records", "facts")},
    }
    db.executemany(
        "INSERT INTO snapshot_meta VALUES (?, ?)", [(k, dumps(v)) for k, v in sorted(meta.items())]
    )
    db.commit()
    data = db.serialize()
    db.close()
    return snapshot_id, data, report


def import_run(
    store: HarnessStore,
    run: Path,
    character_id: str,
    zone: tzinfo,
    now: str,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    *,
    new_name: str | None = None,
) -> dict:
    """Imports a run as the character's active library and returns the report: counts only, no text. With
    `new_name` the character is created under that name once the library is written."""
    snapshot_id, data, report = build_library(run, character_id, zone, registry_path)
    path = store.snapshots_dir / f"{snapshot_id}.sqlite3"
    secure_storage.write_bytes(path, data)
    report = {
        **report,
        "snapshot_id": snapshot_id,
        "run": run.name,
        "level": level_of(read_status(run)),
        "imported_at": now,
    }
    with store.connect() as db:
        if new_name is not None:
            from weclone.harness.characters import create_character

            create_character(db, new_name, now, character_id)
        db.execute(
            "UPDATE knowledge_snapshots SET status='retired', updated_at=? WHERE character_id=? AND status='active'",
            (now, character_id),
        )
        db.execute(
            "INSERT INTO knowledge_snapshots (id, character_id, file, sha256, status, report, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'active', ?, ?, ?) ON CONFLICT (id) DO UPDATE SET status='active', "
            "report=excluded.report, updated_at=excluded.updated_at",
            (snapshot_id, character_id, path.name, _digest(data), dumps(report), now, now),
        )
    return report


@dataclass
class Library:
    """An active library read into memory, shared by the requests of a server. Reads are serialized on its lock."""

    snapshot_id: str
    db: sqlite3.Connection
    lock: threading.Lock = field(default_factory=threading.Lock)
    # When it was last imported, the start of what the clone has done with this style.
    imported_at: str = ""

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, params).fetchall()


class Libraries:
    """The active library of each character, loaded once and again only when another one becomes active."""

    def __init__(self, store: HarnessStore):
        self.store = store
        self._loaded: dict[str, Library] = {}
        self._lock = threading.Lock()
        # Whether the owner's conclusions are laid over the facts. A replay leaves them out: the owner drew them
        # looking at every chat, those it is tested on too.
        self.owner_conclusions = True

    def put(self, character_id: str, library: Library) -> None:
        """Holds a library already in memory as the character's, for a replay: it is the active one while the
        business database names its snapshot id."""
        with self._lock:
            self._loaded[character_id] = library

    def active(self, db: sqlite3.Connection, character_id: str) -> Library | None:
        """The character's active library, given a connection to the business database."""
        row = db.execute(
            "SELECT id, file, updated_at FROM knowledge_snapshots WHERE character_id=? AND status='active'",
            (character_id,),
        ).fetchone()
        if row is None:
            return None
        with self._lock:
            found = self._loaded.get(character_id)
            if found is None or found.snapshot_id != row["id"]:
                memory = sqlite3.connect(":memory:", check_same_thread=False)
                memory.deserialize(secure_storage.read_bytes(self.store.snapshots_dir / row["file"]))
                memory.row_factory = sqlite3.Row
                found = self._loaded[character_id] = Library(row["id"], memory)
            found.imported_at = row["updated_at"]
            return found


@dataclass
class Fact:
    """A fact of the library or one the owner added, as shown now: the owner's edits laid over it."""

    key: str
    dim: int
    attr: str  # a template, as the value
    value: str  # a template: contacts as placeholders
    level: str | None
    status: str
    origin: str  # extracted or manual
    support: int = 0
    time_scope: str | None = None
    first_at: str | None = None
    last_at: str | None = None
    sources: tuple[str, ...] = ()
    mentions: tuple[str, ...] = ()
    source_types: dict = field(default_factory=dict)
    record_keys: tuple[str, ...] = ()
    topic: str | None = None
    rewritten: bool = False  # whether the owner wrote another value over the extracted one

    def about(self, contact_key: str | None) -> bool:
        """Whether the fact is about this contact: whether it names them. Being gathered from their chats is not
        enough, since the owner tells them of family and colleagues too."""
        return contact_key is not None and placeholder(contact_key) in self.attr + self.value

    def visible(self, cap: str, viewer: str | None, now: str) -> bool:
        return visibility.visible(
            level=self.level,
            cap=cap,
            status=self.status,
            first_seen=self.first_at,
            now=now,
            sources=self.sources,
            mentions=self.mentions,
            viewer=viewer,
        )


def facts(library: Library | None, *, owner_conclusions: bool = True) -> list[Fact]:
    """Every fact as shown now: those of the library with the owner's reviews over them, then those the owner added
    by hand. A review that rewrote a fact's value replaces its text, templated like the library's, and adds the
    contacts it names; a review that only renamed its attribute keeps the library's text. Attributes and facts added
    by hand are templated the same way. Without `owner_conclusions`, the library's facts as they are."""
    reviews, manual = {}, []
    path = conclusions.default_path()
    if owner_conclusions and secure_storage.file_exists(path):
        with conclusions.connect(path) as db:
            reviews = {row["fact_key"]: dict(row) for row in db.execute("SELECT * FROM fact_reviews")}
            manual = [
                dict(row) for row in db.execute("SELECT * FROM manual_facts WHERE status != 'rejected'")
            ]
    found = []
    keys_by_id = {key: cid for cid, key in contact_ids(library).items()}
    if library is not None:
        sources: dict[str, list[str]] = {}
        for row in library.query("SELECT fact_key, record_key FROM fact_sources ORDER BY record_key"):
            sources.setdefault(row["fact_key"], []).append(row["record_key"])
        for row in library.query("SELECT * FROM facts"):
            records = sources.get(row["fact_key"], [])
            shown = conclusions.shown_state(
                {"attr": row["attr"], "value": row["value"]}, reviews.get(row["fact_key"]), records
            )
            value, mentions = row["value_template"], set(json.loads(row["mentions"]))
            rewritten = shown["content"][1] != row["value"]
            if rewritten:
                value, named, _ = templated(shown["content"][1], keys_by_id)
                mentions |= named
            attr, named, _ = templated(shown["content"][0], keys_by_id)
            mentions |= named
            found.append(
                Fact(
                    key=row["fact_key"],
                    dim=row["dim"],
                    attr=attr,
                    value=value,
                    level=row["sensitivity"],
                    status=shown["status"],
                    origin="extracted",
                    support=row["support"],
                    time_scope=row["time_scope"],
                    first_at=row["first_at"],
                    last_at=row["last_at"],
                    sources=tuple(json.loads(row["sources"])),
                    mentions=tuple(sorted(mentions)),
                    source_types=json.loads(row["source_types"]),
                    record_keys=tuple(records),
                    topic=row["topic"],
                    rewritten=rewritten,
                )
            )
    for row in manual:
        location = json.loads(row["location"])
        value, named, _ = templated(row["value"], keys_by_id)
        attr, named_by_attr, _ = templated(row["attr"], keys_by_id)
        found.append(
            Fact(
                key=row["fact_key"],
                dim=location[0],
                attr=attr,
                value=value,
                level=None,
                status=row["status"],
                origin="manual",
                mentions=tuple(sorted(named | named_by_attr)),
                topic=location[-1] if len(location) > 2 else None,
            )
        )
    return found


def contact_ids(library: Library | None) -> dict[str, str]:
    """P id of each contact key, for the owner's pages."""
    if library is None:
        return {}
    return {row["contact_key"]: row["contact_id"] for row in library.query("SELECT * FROM contacts")}
