"""Local profile review API: a run's profile read with the owner's conclusions laid over it.

The run's profile file is only read. Reviews, edits and facts added by hand go to the conclusions database in the
state directory, keyed by fact key, so they hold for every run that carries the same facts.
"""

import hashlib
import json
import shutil
import threading
import tomllib
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, FastAPI
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from weclone.data.agent import conclusions
from weclone.data.agent import profile_pipeline as pipeline
from weclone.prompts.memory_organization import dimension_name
from weclone.prompts.people import as_first_person, from_first_person
from weclone.server import style_view
from weclone.server.assistant import install_assistant
from weclone.server.auth import AuthStore, install_auth
from weclone.server.bots import install_bots
from weclone.server.chat_upload import install_upload
from weclone.server.errors import ApiError, error_response, install_errors, security_response
from weclone.server.model_settings import install_model_settings
from weclone.server.profile_build import install_build, same
from weclone.server.profile_intro import profile_intro
from weclone.server.profile_summary import (
    GENERATING,
    Level,
    SummaryEdit,
    SummaryGenerate,
    SummaryReview,
    SummaryStore,
)
from weclone.server.source_chat import source_chat
from weclone.utils import secure_storage as secure

Status = Literal["pending", "approved", "rejected"]
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"
AUTH_FILE = "web.sqlite3"
# Attributes placed straight on a dimension are shown as one group of it, named by the page.
DIRECT = ":direct"


def weclone_version():
    # A checkout is installed editable, whose package metadata keeps the version of the first install.
    try:
        return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    try:
        return metadata.version("WeClone")
    except metadata.PackageNotFoundError:
        return None


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def node_id(path: tuple, attr: str | None = None) -> str:
    """A tree node's id, the same in every run: a dimension is `dimension:<dim>`, any other node hashes the names
    from its dimension down."""
    if attr is None and len(path) == 1:
        return f"dimension:{path[0]}"
    return hashlib.sha256(encode([list(path), attr]).encode()).hexdigest()[:16]


class FactWrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str
    attr: str
    group_id: str

    @field_validator("value", "attr")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("内容和属性名称不能为空")
        return value.strip()


class FactEdit(FactWrite):
    # 0 until the owner first acts on the fact.
    version: int = Field(ge=0)


def stored(typed: str, known: list[str]) -> str:
    """The text of a fact as the owner sent it, the way it is stored: one of the `known` texts when it reads the same,
    so that saving a text as it stands is no edit."""
    shown = as_first_person(typed)
    return next((text for text in known if as_first_person(text) == shown), from_first_person(typed))


class ReviewItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: int = Field(ge=0)


class ReviewBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[ReviewItem] = Field(min_length=1)
    status: Status


class Tree:
    """Dimension, domain and topic groups by the path of their names, each holding child groups and attributes in
    the order they first appear. A path a conclusion names and the run lacks is made by name."""

    def __init__(self):
        self.groups: dict[tuple, dict] = {}
        self.ids: dict[str, tuple] = {}

    def group(self, path: tuple, name: str | None = None) -> dict:
        if path in self.groups:
            return self.groups[path]
        parent = self.group(path[:-1]) if len(path) > 1 else None
        group = {
            "id": node_id(path),
            "parent_id": parent["id"] if parent else None,
            "kind": "dimension" if len(path) == 1 else "topic",
            "name": name or (dimension_name(path[0]) if len(path) == 1 else path[-1]),
            "dim": path[0],
            "children": [],
            "attrs": {},
        }
        if parent is not None:
            parent["children"].append(("group", path))
        self.groups[path] = group
        self.ids[group["id"]] = path
        return group

    def place(self, path: tuple, attr: str, index: int):
        group = self.group(path)
        if attr not in group["attrs"]:
            group["attrs"][attr] = []
            group["children"].append(("attr", attr))
        group["attrs"][attr].append(index)

    def roots(self) -> list[dict]:
        return [group for path, group in self.groups.items() if len(path) == 1]


def run_placement(data: dict, tree: Tree) -> dict[int, tuple[tuple, str]]:
    """Where the run puts each fact: its group's path and its attribute. Registers the run's groups in its order."""
    placed: dict[int, tuple[tuple, str]] = {}

    def visit(items, path):
        for item in items:
            if "attr" in item:
                for index in item["fact_indices"]:
                    if index in placed:
                        raise ValueError("Duplicate fact reference in input hierarchy")
                    placed[index] = (path, item["attr"])
            else:
                child = (*path, item["name"])
                tree.group(child, item["name"])
                visit(item["items"], child)

    for dimension in data["dimensions"]:
        root = (dimension["dim"],)
        tree.group(root, dimension["name"])
        visit(dimension["groups"], root)
    if set(placed) != set(range(len(data["facts"]))):
        raise ValueError("Input hierarchy must reference every fact exactly once")
    return placed


def evidence(fact: dict, sources: dict) -> tuple[list[str], list[str]]:
    """A fact's memory keys and the session keys they come from."""
    memories = sorted(set(fact.get("source_ids", [])))
    sessions = sorted({sources[sid]["sample"] for sid in memories if sources.get(sid, {}).get("sample")})
    return memories, sessions


class View:
    """A run's profile with the conclusions laid over it: the tree, and every fact as the page shows it."""

    def __init__(self, data: dict, reviews: dict[str, dict], manual: list[dict]):
        self.data = data
        self.tree = Tree()
        self.facts: list[dict] = []
        # The run's own fact, its group path and attribute, by fact id, for writes.
        self.machine: dict[str, tuple[dict, tuple, str]] = {}
        sources = data.get("sources", {})
        placed = run_placement(data, self.tree)
        for index, fact in enumerate(data["facts"]):
            key = fact.get("key")
            if not isinstance(key, str) or not key or key in self.machine:
                raise ValueError("Every fact needs its own fact key")
            path, attr = placed[index]
            self.machine[key] = (fact, path, attr)
            row = reviews.get(key)
            memories, _ = evidence(fact, sources)
            state = conclusions.shown_state(fact, row, memories)
            location = tuple(json.loads(row["location"])) if row is not None and row["location"] else path
            shown = {
                **fact,
                "id": key,
                "attr": state["content"][0],
                "value": state["content"][1],
                "dim": location[0],
                "origin": "extracted",
                "status": state["status"],
                "version": row["version"] if row is not None else 0,
                "original": fact,
                "source_ids": fact.get("source_ids", []),
            }
            if state["outdated"]:
                shown["outdated"] = True
            if state["suggestion"] is not None:
                shown["suggestion"] = state["suggestion"]
            self.add(shown, location)
        for row in manual:
            location = tuple(json.loads(row["location"]))
            self.add(
                {
                    "id": row["fact_key"],
                    "attr": row["attr"],
                    "value": row["value"],
                    "dim": location[0],
                    "origin": "manual",
                    "status": row["status"],
                    "version": row["version"],
                    "original": {"value": row["value"], "attr": row["attr"], "source_ids": []},
                    "source_ids": [],
                },
                location,
            )
        self.by_id = {fact["id"]: fact for fact in self.facts}

    def add(self, fact: dict, location: tuple):
        fact["group_id"] = self.tree.group(location)["id"]
        fact["node_id"] = node_id(location, fact["attr"])
        self.tree.place(location, fact["attr"], len(self.facts))
        self.facts.append(fact)

    def fact(self, fact_id: str) -> dict:
        if fact_id not in self.by_id:
            raise ApiError(404, "fact_not_found", "画像记录不存在")
        return self.by_id[fact_id]

    def location(self, group_id: str) -> tuple:
        if group_id not in self.tree.ids:
            raise ApiError(422, "location_invalid", "请选择已有维度或主题")
        return self.tree.ids[group_id]


class ReviewStore:
    """The profile of one run and the conclusions database. `conclusions_path` defaults to the one in the state
    directory."""

    def __init__(self, run: Path, conclusions_path: Path | None = None):
        self.run = run
        self.source = run / pipeline.PROFILE_FILE
        self.conclusions_path = conclusions_path

    def read(self) -> tuple[dict, bytes]:
        raw = secure.read_bytes(self.source)
        return json.loads(raw), raw

    def connect(self):
        return conclusions.connect(self.conclusions_path)

    @staticmethod
    def rows(db) -> tuple[dict[str, dict], list[dict]]:
        reviews = {row["fact_key"]: dict(row) for row in db.execute("SELECT * FROM fact_reviews")}
        manual = [dict(row) for row in db.execute("SELECT * FROM manual_facts ORDER BY rowid")]
        return reviews, manual

    def view(self, db, data: dict) -> View:
        return View(data, *self.rows(db))

    def path(self) -> Path:
        return self.conclusions_path or conclusions.default_path()

    def shown(self, data: dict) -> View:
        """The view for reading, which leaves the conclusions database uncreated until the owner first acts."""
        if not secure.file_exists(self.path()):
            return View(data, {}, [])
        with self.connect() as db:
            return self.view(db, data)

    def record(self, db, fact_id: str, action: str, before: dict | None, after: dict):
        db.execute(
            "INSERT INTO fact_review_history(fact_key,at,action,before_json,after_json) VALUES (?,?,?,?,?)",
            (fact_id, now(), action, encode(before) if before else None, encode(after)),
        )

    def conclude(self, db, view: View, fact_id: str, status: str, content=None, location=None, *, keep=True):
        """Writes the owner's conclusion on a run's fact, with its machine version and evidence as they are now, so
        it shows as decided until either changes. `keep` carries over the owner's content and place from before;
        content equal to the machine version is no edit, and a place equal to the run's is no move."""
        fact, path, _ = view.machine[fact_id]
        row = db.execute("SELECT * FROM fact_reviews WHERE fact_key=?", (fact_id,)).fetchone()
        if keep and row is not None:
            content = (row["attr"], row["value"]) if row["attr"] is not None else None
            location = tuple(json.loads(row["location"])) if row["location"] else None
        if content == (fact["attr"], fact["value"]):
            content = None
        if location == path:
            location = None
        memories, sessions = evidence(fact, view.data.get("sources", {}))
        values = (
            fact["dim"],
            status,
            *(content or (None, None)),
            encode(list(location)) if location else None,
            fact["attr"],
            fact["value"],
            encode(memories),
            encode(sessions),
            (row["version"] if row is not None else 0) + 1,
            now(),
        )
        db.execute(
            "INSERT OR REPLACE INTO fact_reviews(fact_key,dim,status,attr,value,location,machine_attr,"
            "machine_value,memory_keys,session_keys,version,at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (fact_id, *values),
        )

    def create(self, request: FactWrite):
        data, _ = self.read()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            location = self.view(db, data).location(request.group_id)
            fact_id = str(uuid4())
            db.execute(
                "INSERT INTO manual_facts(fact_key,dim,location,attr,value,status,version,at) "
                "VALUES (?,?,?,?,?,'approved',1,?)",
                (
                    fact_id,
                    location[0],
                    encode(list(location)),
                    request.attr,
                    from_first_person(request.value),
                    now(),
                ),
            )
            after = self.view(db, data).fact(fact_id)
            self.record(db, fact_id, "create", None, after)
            return after

    def edit(self, fact_id: str, request: FactEdit):
        data, _ = self.read()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            view = self.view(db, data)
            before = view.fact(fact_id)
            if before["version"] != request.version:
                raise ApiError(409, "fact_changed", "记录已被修改，请刷新数据后核对并重试")
            known = [before, before["original"], before.get("suggestion")]
            value = stored(request.value, [version["value"] for version in known if version])
            request = request.model_copy(update={"value": value})
            # Saving a fact marked as changed as it stands keeps it, against the new machine version.
            unchanged = all(before[key] == getattr(request, key) for key in ("value", "attr", "group_id"))
            if unchanged and not before.get("outdated"):
                return before
            location = view.location(request.group_id)
            # What the owner writes is checked by the owner, so saving a change adopts the fact.
            if before["origin"] == "manual":
                db.execute(
                    "UPDATE manual_facts SET dim=?,location=?,attr=?,value=?,status='approved',"
                    "version=version+1,at=? WHERE fact_key=?",
                    (location[0], encode(list(location)), request.attr, request.value, now(), fact_id),
                )
            else:
                self.conclude(
                    db, view, fact_id, "approved", (request.attr, request.value), location, keep=False
                )
            after = self.view(db, data).fact(fact_id)
            self.record(db, fact_id, "edit", before, after)
            return after

    def review(self, request: ReviewBatch):
        if len({item.id for item in request.items}) != len(request.items):
            raise ApiError(422, "duplicate_facts", "批量操作不能包含重复记录")
        data, _ = self.read()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            view = self.view(db, data)
            before = [view.fact(item.id) for item in request.items]
            if any(fact["version"] != item.version for fact, item in zip(before, request.items)):
                raise ApiError(409, "batch_changed", "记录已被修改，整批操作未保存，请刷新后重试")
            # A fact marked as changed is decided again even when its status stays.
            changed = [fact for fact in before if fact["status"] != request.status or fact.get("outdated")]
            for fact in changed:
                if fact["origin"] == "manual":
                    db.execute(
                        "UPDATE manual_facts SET status=?,version=version+1,at=? WHERE fact_key=?",
                        (request.status, now(), fact["id"]),
                    )
                else:
                    self.conclude(db, view, fact["id"], request.status)
            if changed:
                after = self.view(db, data)
                for fact in changed:
                    self.record(db, fact["id"], "review", fact, after.fact(fact["id"]))
            return {"updated": len(before)}

    def history(self, fact_id: str):
        data, _ = self.read()
        self.shown(data).fact(fact_id)
        if not secure.file_exists(self.path()):
            return []
        with self.connect() as db:
            return [
                {
                    "at": row["at"],
                    "action": row["action"],
                    "before": json.loads(row["before_json"]) if row["before_json"] else None,
                    "after": json.loads(row["after_json"]),
                }
                for row in db.execute(
                    "SELECT * FROM fact_review_history WHERE fact_key=? ORDER BY seq DESC", (fact_id,)
                )
            ]

    def chat(self, source_id: str):
        data, _ = self.read()
        source = data.get("sources", {}).get(source_id)
        if not isinstance(source, dict):
            raise ApiError(404, "source_not_found", "来源记录不存在")
        return source_chat(source_id, source)

    def reviewed_at(self) -> str | None:
        """When the owner last changed a conclusion, on any run."""
        if not secure.file_exists(self.path()):
            return None
        with self.connect() as db:
            return db.execute("SELECT MAX(at) FROM fact_review_history").fetchone()[0]

    def run_info(self):
        """Which build-profile run the server shows and when it was made and last reviewed."""
        source = secure.resolve_path(self.source)
        return {
            "name": self.run.name,
            "path": str(self.run),
            "generated_at": (
                datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
                if source.is_file()
                else None
            ),
            "reviewed_at": self.reviewed_at(),
            "style": style_view.complete(self.run / pipeline.STYLE_DIR),
        }

    def intro(self):
        data, _ = self.read()
        # Demo profiles carry their message counts beside the facts.
        return profile_intro({**self.profile(), "_demo": data.get("_demo")})

    def profile(self, export=False):
        """The profile as the owner has decided it, or with `export` the facts the owner did not reject, for other
        programs."""
        data, raw = self.read()
        view = self.shown(data)
        facts = view.facts
        kept = [index for index, fact in enumerate(facts) if not export or fact["status"] != "rejected"]
        numbered = {index: position for position, index in enumerate(kept)}

        def expand(group: dict) -> dict | None:
            items = []
            for kind, child in group["children"]:
                if kind == "group":
                    expanded = expand(view.tree.groups[child])
                    if expanded is not None:
                        items.append(expanded)
                    continue
                refs = [numbered[index] for index in group["attrs"][child] if index in numbered]
                if refs:
                    path = view.tree.ids[group["id"]]
                    items.append({"id": node_id(path, child), "attr": child, "fact_indices": refs})
            if export and not items:
                return None
            return {"id": group["id"], "name": group["name"], "items": items}

        dimensions = []
        for root in view.tree.roots():
            group = expand(root)
            if group is None:
                continue
            direct = [item for item in group["items"] if "attr" in item]
            groups = [item for item in group["items"] if "attr" not in item]
            if direct:
                groups.append({"id": f"{root['id']}{DIRECT}", "name": "直属属性", "items": direct})
            dimensions.append({"dim": root["dim"], "name": root["name"], "groups": groups})
        facts = [facts[index] for index in kept]
        used = {sid for fact in facts for sid in fact["source_ids"]}
        sources = {sid: data["sources"][sid] for sid in used if sid in data.get("sources", {})}
        if export:
            # Unreviewed facts go out too, so the privacy level goes with them for the reader to filter on.
            facts = [
                {
                    key: fact[key]
                    for key in ("id", "dim", "attr", "value", "source_ids", "origin", "sensitivity")
                    if key in fact
                }
                for fact in facts
            ]
            return {"dimensions": dimensions, "facts": facts, "sources": sources}
        return {
            "dimensions": dimensions,
            "facts": facts,
            "sources": sources,
            "locations": [
                {key: group[key] for key in ("id", "parent_id", "kind", "name", "dim")}
                for group in view.tree.groups.values()
            ],
            "snapshot_sha256": hashlib.sha256(raw).hexdigest(),
            # Each dimension is grouped by domain, then topic. The domain view of the review UI regroups that tree,
            # taking order and descriptions from here.
            "domains": [
                {
                    "name": domain["name"],
                    "description": domain["description"],
                    "topics": [topic["name"] for topic in domain["topics"]],
                }
                for domain in data["domains"]
            ],
        }


class Runs:
    """The build-profile run the server shows. Switching replaces its review and summary stores as a pair, and a
    request takes the pair once, so one that is running during a switch finishes on the run it started with."""

    def __init__(self, settings: AuthStore, run: Path | None = None):
        self.settings = settings
        self.lock = threading.Lock()
        self.pairs: dict[Path, tuple[ReviewStore, SummaryStore]] = {}
        self.pair: tuple[ReviewStore, SummaryStore] | None = None
        # Whether the server was started on this run, as by `server --run`.
        self.chosen = run is not None
        if run is None:
            saved = settings.setting("current_run")
            run = Path(saved) if saved and pipeline.of_all_chats(Path(saved)) else pipeline.newest_run()
        elif (pipeline.read_status(run) or {}).get("format") != pipeline.PROFILE_FORMAT:
            # A run of this version whose profile is not written yet is served, and shows as missing until it is.
            raise ValueError(f"{run} 不是这个版本的 WeClone 构建的画像，请重新构建")
        if run is not None:
            self.pair = self.stores(run)

    def stores(self, run: Path) -> tuple[ReviewStore, SummaryStore]:
        key = run.resolve()
        if key not in self.pairs:
            store = ReviewStore(run)
            self.pairs[key] = (store, SummaryStore(store))
        return self.pairs[key]

    def current(self) -> tuple[ReviewStore, SummaryStore]:
        pair = self.pair
        if pair is None:
            raise FileNotFoundError(pipeline.RUNS_DIR)
        return pair

    def store(self) -> ReviewStore:
        return self.current()[0]

    def summaries(self) -> SummaryStore:
        return self.current()[1]

    def run_dir(self) -> Path | None:
        pair = self.pair
        return pair[0].run if pair else None

    def clone_run(self) -> Path | None:
        """The run a clone is given now: the one shown, or a quick build while there is no profile."""
        return self.run_dir() or pipeline.quick_run()

    def switch(self, run: Path):
        if not pipeline.run_complete(run):
            raise ApiError(409, "run_incomplete", "这个版本没有生成完整的画像")
        with self.lock:
            self.pair = self.stores(run)
            self.settings.save_setting("current_run", str(run.resolve()))

    def remove(self, run: Path):
        """Removes a run's folder, or only the link when it is linked from elsewhere, with the stores opened on it.
        Not the run shown, nor one that summaries may be read from. The conclusions stay."""
        with self.lock:
            if same(self.run_dir(), run):
                raise ApiError(409, "run_current", "正在显示的版本不能删除")
            if run.resolve() in self.pairs and GENERATING.locked():
                raise ApiError(409, "summary_generating", "正在生成画像总结，请稍候")
            self.pairs.pop(run.resolve(), None)
            if run.is_symlink():
                run.unlink()
            else:
                shutil.rmtree(run)


def create_app(
    run: Path | None = None,
    static_dir: Path | None = None,
    *,
    inference_router: APIRouter | None = None,
    harness_router: APIRouter | None = None,
    demo_password: str | None = None,
    build_script: Path | None = None,
):
    """Serves `run`, or else the run last opened on the web, or else the newest one.
    `build_script` replaces weclone/cli.py as the program a web build runs, for tests."""
    app = FastAPI(title="WeClone")
    install_errors(app)
    # Sessions and settings outlive the run being shown.
    auth = AuthStore(secure.configure()["state_dir"] / AUTH_FILE)
    install_auth(app, auth, demo_password)
    install_bots(app, inference=inference_router is not None)
    # The clone's routes import the profile shown.
    runs = app.state.runs = Runs(auth, run)
    builds = install_build(app, runs, script=build_script)
    install_upload(app, builds)
    install_model_settings(app)

    @app.exception_handler(secure.SecurityError)
    async def security_error(request, exc):
        return security_response(exc, 401 if isinstance(exc, secure.StorageLocked) else 409)

    @app.exception_handler(FileNotFoundError)
    async def missing_profile(request, exc):
        return error_response(404, "profile_missing", "画像数据尚未生成，请先完成抽取和整理")

    for router in (inference_router, harness_router):
        if router is not None:
            app.include_router(router)

    @app.get("/api/profile")
    def profile():
        builds.settle()
        return runs.store().profile()

    @app.get("/api/run")
    def run_info():
        builds.settle()
        try:
            info = runs.store().run_info()
        except FileNotFoundError:
            info = {"name": None, "path": None, "generated_at": None, "reviewed_at": None, "style": False}
        shown, clone = runs.run_dir(), runs.clone_run()
        return {
            **info,
            "level": pipeline.level_of(pipeline.read_status(shown)) if shown else None,
            "clone": {"run": clone.name, "level": pipeline.level_of(pipeline.read_status(clone))}
            if clone
            else None,
            "version": weclone_version(),
        }

    @app.get("/api/profile/intro")
    def intro():
        return runs.store().intro()

    @app.get("/api/avatar-profile")
    def avatar(download: bool = False):
        headers = {"Content-Disposition": 'attachment; filename="avatar_profile.json"'} if download else {}
        # Other programs know nothing of the marks the texts name people by.
        profile = as_first_person(encode(runs.store().profile(export=True)))
        return Response(profile, media_type="application/json", headers=headers)

    @app.get("/api/facts/{fact_id}/history")
    def history(fact_id: str):
        return runs.store().history(fact_id)

    @app.get("/api/sources/{source_id}/chat")
    def chat(source_id: str):
        return runs.store().chat(source_id)

    @app.post("/api/facts", status_code=201)
    def create(request: FactWrite):
        return runs.store().create(request)

    @app.patch("/api/facts/{fact_id}")
    def edit(fact_id: str, request: FactEdit):
        return runs.store().edit(fact_id, request)

    @app.post("/api/reviews/batch")
    def review(request: ReviewBatch):
        return runs.store().review(request)

    @app.get("/api/summaries")
    def summary_view(level: Level = "full"):
        return runs.summaries().view(level)

    @app.post("/api/summaries/generate")
    def summary_generate(request: SummaryGenerate):
        return runs.summaries().generate(request.level)

    @app.patch("/api/summaries")
    def summary_edit(request: SummaryEdit):
        return runs.summaries().edit(request)

    @app.post("/api/summaries/review")
    def summary_review(request: SummaryReview):
        return runs.summaries().review(request)

    install_assistant(app, runs)

    @app.get("/api/style")
    def style():
        # The style of the run the profile comes from. Read per request: the files are read with the session key,
        # and a style stage that finishes after the server started shows up without a restart.
        run = runs.store().run / pipeline.STYLE_DIR
        if not style_view.complete(run):
            raise ApiError(
                404, "style_missing", "这个版本没有抽取语言风格，要用 AI 分身，请在构建画像时选择 AI 分身"
            )
        return style_view.build_view(run)

    @app.get("/api/{path:path}", include_in_schema=False)
    def unknown_api(path: str):
        raise ApiError(404, "api_not_found", "接口不存在")

    static_dir = static_dir or DEFAULT_STATIC_DIR
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    return app
