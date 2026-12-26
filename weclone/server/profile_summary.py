"""Domain summaries of the reviewed profile for the owner's assistant to keep in context, one per life domain and
level, written by the LLM from the domain's facts.

The full level summarises every fact still true and is written by build-profile. The public and normal levels are
shorter, written from identity, skills, goals, conditions and preferences at or below that privacy level. A summary
keeps the hash of the prompt it was written from: the domain's facts under the current rules. Once either changes it is
stale and leaves the export until it is regenerated and approved again. Each summary is stored as soon as it comes back,
so a model that fails on some domains still leaves the others done. build-profile stores its summaries only once the
build has succeeded: until then the version shown is the previous one, whose summaries they replace. A summary the owner
wrote is not replaced: the new one waits beside it until the owner takes it or decides on their own.
"""

import argparse
import contextvars
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from weclone.data.agent import visibility
from weclone.prompts.memory_organization import dimension_name
from weclone.prompts.people import OWNER
from weclone.prompts.profile_summary import SUMMARY_CHARS, SUMMARY_SCHEMA, summary_prompt
from weclone.server.errors import ApiError
from weclone.utils import secure_storage as secure
from weclone.utils.log import logger

Level = Literal["full", "normal", "public"]
LENGTHS = {"full": "long", "normal": "short", "public": "short"}
# Privacy levels an assistant's summary draws on. Private facts never go into its always-on text.
ASSISTANT_LEVELS = {level: visibility.levels_up_to(level) for level in ("normal", "public")}
# Identity, skills, goals, conditions and preferences. Plans and commitments date too fast for an assistant's
# always-on text.
ASSISTANT_DIMS = (1, 2, 3, 4, 8)
# Facts of one domain the model reads, most supported first. The model picks what the assistant needs, often a fact
# mentioned once, so it reads every fact of a real domain. The cap only keeps a runaway domain within INPUT_TOKENS.
SUMMARY_FACTS = 150
# Bounds one prompt of SUMMARY_FACTS facts. A guard against runaway input, not the model's context window.
INPUT_TOKENS = 16_000
TITLE_CHARS = 12
# The model counts Chinese characters loosely, so only clear overruns of the length it is asked for are rejected.
SUMMARY_MAX_CHARS = {level: SUMMARY_CHARS[length] * 3 // 2 for level, length in LENGTHS.items()}
EXPORT_HEADER = (
    "以下是我的背景资料，由 WeClone 根据我的聊天记录整理，可能已经过时，涉及重要决定时请先跟我确认。"
)
# One generation at a time, held until its summaries are stored. Its model calls run outside any database connection.
GENERATING = threading.Lock()


def clean(text: str) -> str:
    return " ".join(text.split())


def month_span(fact: dict, sources: dict) -> tuple[str, str]:
    """First and last month the fact came up in chat, empty without source times."""
    months = sorted(
        str(sources[sid]["sample_time"])[:7]
        for sid in fact.get("source_ids", [])
        if sources.get(sid, {}).get("sample_time")
    )
    return (months[0], months[-1]) if months else ("", "")


def in_scope(fact: dict, level: str) -> bool:
    if fact["status"] == "rejected" or fact.get("time_scope") == "superseded":
        return False
    return level == "full" or (
        fact["dim"] in ASSISTANT_DIMS and visibility.allowed(fact.get("sensitivity"), level)
    )


def domain_members(profile: dict) -> dict[str, list[int]]:
    """Fact indices of each domain of the review store's profile, in domain order."""
    members: dict[str, list[int]] = {domain["name"]: [] for domain in profile["domains"]}

    def collect(items: list[dict], domain: str):
        for item in items:
            if "attr" in item:
                members.setdefault(domain, []).extend(item["fact_indices"])
            else:
                collect(item["items"], domain)

    for dimension in profile["dimensions"]:
        for group in dimension["groups"]:
            # Attributes placed directly on a dimension belong to no domain.
            if not group["id"].endswith(":direct"):
                collect(group["items"], group["name"])
    return members


def domain_inputs(profile: dict, level: str) -> list[dict]:
    """For each domain of the review store's profile, in order: the facts a summary at `level` is written from,
    as prompt lines, the prompt with its hash, and the last month any of them came up."""
    sources = profile.get("sources", {})
    inputs = []
    for domain, indices in domain_members(profile).items():
        rows = []
        for index in indices:
            fact = profile["facts"][index]
            if not in_scope(fact, level):
                continue
            first, last = month_span(fact, sources)
            rows.append(
                {"fact": fact, "support": fact.get("support_count") or 1, "first": first, "last": last}
            )
        # Most supported first, then the most recent.
        rows.sort(key=lambda row: row["last"], reverse=True)
        rows.sort(key=lambda row: row["support"], reverse=True)
        used = rows[:SUMMARY_FACTS]
        lines = []
        for row in used:
            fact = row["fact"]
            span = row["first"] if row["first"] == row["last"] else f"{row['first']}~{row['last']}"
            lines.append(
                f"{fact['attr']}：{clean(fact['value'])}"
                f"（{dimension_name(fact['dim'])}，{row['support']} 次{'，' + span if span else ''}）"
            )
        prompt = summary_prompt(LENGTHS[level], lines)
        inputs.append(
            {
                "domain": domain,
                "facts": len(rows),
                "fact_ids": [row["fact"]["id"] for row in used],
                "lines": lines,
                "prompt": prompt,
                "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "as_of": max((row["last"] for row in used), default=""),
            }
        )
    return inputs


def due(item: dict, rows: dict[str, dict]) -> bool:
    """Generation writes domains that have facts and no summary, or a summary whose facts or rules have since
    changed. Domains left out of export stay as they are."""
    row = rows.get(item["domain"])
    if not item["lines"]:
        return False
    return row is None or (row["status"] != "rejected" and row["input_sha256"] != item["sha256"])


def validate_summary(payload, level: str) -> dict:
    from weclone.data.agent.llm_profile_hierarchy import PEER_ID

    if not isinstance(payload, dict) or set(payload) != {"title", "summary"}:
        raise ValueError("Summary requires title and summary")
    if not all(isinstance(value, str) for value in payload.values()):
        raise ValueError("Title and summary must be strings")
    title, summary = clean(payload["title"]), clean(payload["summary"])
    if not 0 < len(title) <= TITLE_CHARS or not 0 < len(summary) <= SUMMARY_MAX_CHARS[level]:
        raise ValueError("Title or summary is empty or too long")
    # Peer ids only mean something next to the chats they number.
    if PEER_ID.search(title) or PEER_ID.search(summary):
        raise ValueError("Summary must not contain chat peer ids")
    if OWNER in title + summary:
        raise ValueError("Summary must not name the owner")
    return {"title": title, "summary": summary}


def exported(inputs: list[dict], rows: dict[str, dict]) -> list[tuple[dict, dict]]:
    """The summaries that leave WeClone, in domain order: approved and written from the facts as they are now."""
    return [
        (item, row)
        for item in inputs
        if (row := rows.get(item["domain"])) is not None
        and row["status"] == "approved"
        and row["input_sha256"] == item["sha256"]
    ]


def export_text(chosen: list[tuple[dict, dict]]) -> str:
    """Approved, current summaries as text to paste into an assistant."""
    lines = []
    for item, row in chosen:
        as_of = f"（截至 {item['as_of']}）" if item["as_of"] else ""
        lines.append(f"- {row['title']}{as_of}：{row['summary']}")
    return f"{EXPORT_HEADER}\n\n" + "\n".join(lines) if lines else ""


def summary_runner(output_dir: Path):
    """build-profile's LLM task runner with the configured model. Its answers stay in output_dir instead of the
    shared LLM cache, so generating again writes new summaries."""
    from weclone.data.agent.organize_memories import LLMTasks

    return LLMTasks(
        argparse.Namespace(
            config_path=Path(os.environ.get("WECLONE_CONFIG_PATH", "settings.jsonc")),
            llm_provider=None,
            max_context_tokens=INPUT_TOKENS,
            token_encoding="o200k_base",
            tokenizer_file=None,
        ),
        cache_path=output_dir / "llm_cache.sqlite",
    )


class SummaryGenerate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: Level


class SummaryEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: Level
    domain: str
    title: str
    summary: str
    version: int = Field(ge=1)

    @field_validator("title", "summary")
    @classmethod
    def cleaned(cls, value):
        return clean(value)

    @model_validator(mode="after")
    def bounded(self):
        limit = SUMMARY_MAX_CHARS[self.level]
        if not 0 < len(self.title) <= TITLE_CHARS or not 0 < len(self.summary) <= limit:
            raise ValueError(f"标题和总结不能为空，标题不超过 {TITLE_CHARS} 字，总结不超过 {limit} 字")
        return self


class SummaryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: str
    version: int = Field(ge=1)


class SummaryReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: Level
    items: list[SummaryItem] = Field(min_length=1)
    status: Literal["pending", "approved", "rejected"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def public_row(row: dict, stale: bool) -> dict:
    # A new summary only matters beside the facts it was written from.
    suggested = row["suggested_title"] is not None and not stale
    return {
        **{key: row[key] for key in ("title", "summary", "origin", "status", "version")},
        "stale": stale,
        "suggestion": {"title": row["suggested_title"], "summary": row["suggested_summary"]}
        if suggested
        else None,
    }


class SummaryStore:
    """Summary rows kept in the conclusions database, by level and domain name, so they hold across runs. The facts
    they are written from come from the review store's run, and a run whose facts differ makes them stale."""

    def __init__(self, store):
        self.store = store
        # How many domains the last generation of each level left without a summary, and why. The reason is empty
        # when the model calls gave up after their retries.
        self.failures: dict[str, dict] = {}

    @contextmanager
    def connect(self):
        with self.store.connect() as db:
            yield db

    def state(self, level: str) -> tuple[list[dict], dict[str, dict]]:
        inputs = domain_inputs(self.store.profile(), level)
        # Reading leaves the conclusions database uncreated.
        if not secure.file_exists(self.store.path()):
            return inputs, {}
        with self.connect() as db:
            rows = {
                row["domain"]: dict(row)
                for row in db.execute("SELECT * FROM domain_summaries WHERE level=?", (level,))
            }
        return inputs, rows

    def view(self, level: str) -> dict:
        inputs, rows = self.state(level)
        domains = []
        for item in inputs:
            row = rows.get(item["domain"])
            stale = row is not None and row["input_sha256"] != item["sha256"]
            domains.append(
                {
                    "domain": item["domain"],
                    "facts": item["facts"],
                    "as_of": item["as_of"],
                    "summary": public_row(row, stale) if row is not None else None,
                }
            )
        return {
            "level": level,
            "generating": GENERATING.locked(),
            # Shown while the domains it is about still wait for a summary.
            "failure": self.failures.get(level) if any(due(item, rows) for item in inputs) else None,
            "limits": {"title": TITLE_CHARS, "summary": SUMMARY_MAX_CHARS[level]},
            "domains": domains,
            "text": export_text(exported(inputs, rows)),
        }

    def generate(self, level: str, *, wait: bool = False, held: list | None = None) -> dict:
        """Generate the domains that are due. The server runs the model calls in a background thread and the view
        shows when they end. build-profile waits for them, and collects them in `held` instead of storing them."""
        if not GENERATING.acquire(blocking=False):
            raise ApiError(409, "summary_generating", "正在生成画像总结，请稍候")
        started = False
        try:
            inputs, rows = self.state(level)
            # Each with the version of the summary it replaces, so that a summary the owner changes meanwhile keeps
            # the owner's change.
            todo = [
                {**item, "replaces": rows[item["domain"]]["version"] if item["domain"] in rows else None}
                for item in inputs
                if due(item, rows)
            ]
            if todo:
                self.failures.pop(level, None)
                if wait:
                    started = True
                    self.run(level, todo, held)
                else:
                    # The thread reads and writes storage with this request's key.
                    context = contextvars.copy_context()
                    threading.Thread(
                        target=context.run, args=(self.run, level, todo, None), daemon=True
                    ).start()
                    started = True
            return {"generating": len(todo)}
        finally:
            if not started:
                GENERATING.release()

    def run(self, level: str, todo: list[dict], held: list | None):
        """One generation. Releases GENERATING when it ends."""
        try:
            tasks = [
                {
                    "stage": "domain_summary",
                    "schema": SUMMARY_SCHEMA,
                    "prompt": item["prompt"],
                }
                for item in todo
            ]
            items = {id(task): item for task, item in zip(tasks, todo)}
            stored: dict[int, dict] = {}

            def accept(payload, task):
                # Called for each answer as it comes back, and again for every task once all have.
                if id(task) not in stored:
                    result = validate_summary(payload, level)
                    if held is None:
                        self.store_results(level, [(items[id(task)], result)])
                    else:
                        held.append((items[id(task)], result))
                    stored[id(task)] = result
                return stored[id(task)]

            try:
                # Stored summaries are the checkpoint. The runner's own lasts one generation, so it never holds a
                # summary the store lacks.
                with secure.runtime_directory("weclone-summary-") as directory:
                    runner = summary_runner(directory)
                    try:
                        runner.run(tasks, accept)
                    finally:
                        runner.close()
            except Exception as exc:
                logger.warning(f"板块总结生成失败：{type(exc).__name__}: {exc}")
                # A bare RuntimeError is LLMTasks giving up after retries, pointing to a cache that is gone.
                reason = "" if type(exc) is RuntimeError else str(exc) or type(exc).__name__
                self.failures[level] = {"failed": len(todo) - len(stored), "reason": reason}
        finally:
            GENERATING.release()

    def store_results(self, level: str, results: list[tuple[dict, dict]]):
        """Stores generated summaries in one transaction. A summary the owner changed since its generation began
        keeps the owner's change, and one the owner wrote gets the new one beside it."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for item, result in results:
                values = (
                    result["title"],
                    result["summary"],
                    item["sha256"],
                    json.dumps(item["fact_ids"]),
                    now(),
                )
                if item["replaces"] is None:
                    db.execute(
                        "INSERT OR IGNORE INTO domain_summaries(level,domain,title,summary,input_sha256,fact_ids,"
                        "at,origin,status,version) VALUES (?,?,?,?,?,?,?,'generated','pending',1)",
                        (level, item["domain"], *values),
                    )
                else:
                    db.execute(
                        "UPDATE domain_summaries SET suggested_title=?,suggested_summary=?,input_sha256=?,fact_ids=?,"
                        "at=?,status='pending',version=version+1 "
                        "WHERE level=? AND domain=? AND version=? AND origin='edited'",
                        (*values, level, item["domain"], item["replaces"]),
                    )
                    db.execute(
                        "UPDATE domain_summaries SET title=?,summary=?,input_sha256=?,fact_ids=?,at=?,"
                        "origin='generated',status='pending',suggested_title=NULL,suggested_summary=NULL,"
                        "version=version+1 WHERE level=? AND domain=? AND version=? AND origin='generated'",
                        (*values, level, item["domain"], item["replaces"]),
                    )

    def edit(self, request: SummaryEdit) -> dict:
        inputs, rows = self.state(request.level)
        current = {item["domain"]: item["sha256"] for item in inputs}
        row = rows.get(request.domain)
        if row is None:
            raise ApiError(404, "summary_not_found", "板块总结不存在")
        if row["version"] != request.version:
            raise ApiError(409, "summary_changed", "总结已被修改，请刷新后核对并重试")
        if row["input_sha256"] != current.get(request.domain):
            raise ApiError(409, "summary_stale", "这个板块的画像或总结规则有变动，请先重新生成总结")
        # What the owner writes is checked by the owner, so saving a change approves the summary. Saving it as it
        # stands beside a new one keeps it.
        written = (request.title, request.summary)
        if written == (row["title"], row["summary"]) and row["suggested_title"] is None:
            return public_row(row, False)
        # The new summary taken as it is stays the model's, for the next one to replace.
        origin = "generated" if written == (row["suggested_title"], row["suggested_summary"]) else "edited"
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                "UPDATE domain_summaries SET title=?,summary=?,origin=?,status='approved',at=?,"
                "suggested_title=NULL,suggested_summary=NULL,version=version+1 "
                "WHERE level=? AND domain=? AND version=?",
                (
                    request.title,
                    request.summary,
                    origin,
                    now(),
                    request.level,
                    request.domain,
                    request.version,
                ),
            ).rowcount
            if updated != 1:
                raise ApiError(409, "summary_changed", "总结已被修改，请刷新后核对并重试")
            after = db.execute(
                "SELECT * FROM domain_summaries WHERE level=? AND domain=?", (request.level, request.domain)
            ).fetchone()
            return public_row(dict(after), False)

    def review(self, request: SummaryReview) -> dict:
        if len({item.domain for item in request.items}) != len(request.items):
            raise ApiError(422, "duplicate_domains", "批量操作不能包含重复板块")
        inputs, _ = self.state(request.level)
        current = {item["domain"]: item["sha256"] for item in inputs}
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = []
            for item in request.items:
                row = db.execute(
                    "SELECT * FROM domain_summaries WHERE level=? AND domain=?", (request.level, item.domain)
                ).fetchone()
                if row is None:
                    raise ApiError(404, "summary_not_found", "板块总结不存在")
                if row["version"] != item.version:
                    raise ApiError(409, "summary_batch_changed", "总结已被修改，整批操作未保存，请刷新后重试")
                if request.status == "approved" and row["input_sha256"] != current.get(item.domain):
                    raise ApiError(
                        409, "summary_batch_stale", "有板块的画像或总结规则已变动，请先重新生成总结再确认"
                    )
                rows.append(row)
            # Deciding on a summary with a new one beside it keeps the owner's and leaves the new one.
            for row in rows:
                if row["status"] != request.status or row["suggested_title"] is not None:
                    db.execute(
                        "UPDATE domain_summaries SET status=?,at=?,suggested_title=NULL,suggested_summary=NULL,"
                        "version=version+1 WHERE level=? AND domain=?",
                        (request.status, now(), request.level, row["domain"]),
                    )
            return {"updated": len(rows)}


def build_summaries(run: Path) -> tuple[Callable[[], str], str]:
    """build-profile's summary stage: the full summary of each domain of the run's profile. Returns a function that
    stores them in the conclusions database, for build-profile to call once the build has succeeded, and why some
    domains have none, empty when all do. The function returns why the summaries were not stored, empty when they
    were."""
    from weclone.server.profile_review import ReviewStore

    held: list[tuple[dict, dict]] = []

    def save() -> str:
        # The profile is already written, so any failure here only leaves the summaries for a later run.
        try:
            if held:
                store.store_results("full", held)
        except Exception as exc:
            logger.warning(f"板块总结保存失败：{type(exc).__name__}: {exc}")
            return f"没有保存成功。原因：{str(exc) or type(exc).__name__}"
        return ""

    try:
        store = SummaryStore(ReviewStore(run))
        store.generate("full", wait=True, held=held)
    except Exception as exc:
        logger.warning(f"板块总结生成失败：{type(exc).__name__}: {exc}")
        return save, f"没有生成成功。原因：{str(exc) or type(exc).__name__}"
    failure = store.failures.get("full")
    if not failure:
        return save, ""
    note = f"{failure['failed']} 个板块没有生成成功，下次生成只补这些板块。"
    return save, note + (f"原因：{failure['reason']}" if failure["reason"] else "")
