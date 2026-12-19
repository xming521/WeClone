"""Organize extracted profile/event memories by life domain and dimension without reading chat messages.

Stages: prepare reads the extracted memories, each named by its memory key, and notes which chat each peer id stands
for (the stable contact id, P1, P2, ..., from the people files). domains induces the person's life domains from
extraction tags and maps the tags to them. peers writes one line per chat peer on how they relate to B, from the
memories that mention them. classify assigns each memory dimensions and, per dimension, the domains it belongs to, in
batches grouped by the tags' domains, places what passes between B and a peer by that relation, and gives
every memory a privacy level.
summarize writes facts per (domain, dimension), each with its own privacy level and time scope (stable,
current, superseded or dated); dimensions 6 and 7 are summarized per chat peer too. A large group is summarized in
time-ordered parts whose facts are then merged. Identity facts of every domain share one request, so the model
can tell which candidate a later one replaced, and profile groups of different domains that share a memory
share one request, so its fact is written once. Last, each fact gets the fact key of the fact it continues
(fact_keys). llm_profile_hierarchy later groups the profile facts into topics.

An update of a previous version (--previous-run) keeps its domains, maps only the tags new to it, and reuses the
classification of each memory and the facts of each summary group whose input is unchanged, so only what new data
touches is asked. --from-scratch induces the domains anew and asks every stage but the peer relations again.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import fmean
from typing import Any

from weclone.data.agent import conclusions, distill_profile, fact_keys
from weclone.data.agent.contacts import CONTACT_ID
from weclone.data.agent.llm_cache import LLMCache, cache_key
from weclone.data.agent.profile_pipeline import PROFILE_FORMAT
from weclone.prompts.memory_organization import (
    BATCH_SUMMARY_SCHEMA,
    CLASSIFY_SCHEMA,
    DOMAIN_SCHEMA,
    NEW_DOMAIN_SCHEMA,
    PEER_SCHEMA,
    PROFILE_DIMS,
    SENSITIVITY_LEVELS,
    SUMMARY_SCHEMA,
    TAG_DOMAIN_SCHEMA,
    TIME_SCOPES,
    batch_summary_prompt,
    classify_prompt,
    classify_rules,
    domain_block,
    domain_prompt,
    new_domain_prompt,
    peer_prompt,
    summarize_prompt,
    summary_rules,
    tag_domain_prompt,
)
from weclone.utils import secure_storage
from weclone.utils.log import logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGES = ("prepare", "domains", "peers", "classify", "summarize")
# Stages a from-scratch organization still reads from the cache: a peer's relation follows from the peer's memories
# alone, whatever the domains.
CACHED_FROM_SCRATCH = {"peers"}
# The hex digits a memory key keeps, as a contact key and a session key do.
KEY_CHARS = 16
# The context window assumed when neither the settings nor the model catalog give one: what mainstream API models took
# at least as of 2026-11. Prompts rarely come near it (other caps bound each batch), so it is a safety margin.
DEFAULT_CONTEXT_WINDOW = 128_000
# The share of the window a prompt may fill, the rest left for the answer; Codex's catalog uses the same by default.
INPUT_PERCENT = 95
# Domain induction and tag mapping read the tags used at least DOMAIN_TAG_MIN_COUNT times, keeping at least
# DOMAIN_TAG_FLOOR and at most DOMAIN_TAG_LIMIT of the most used tags.
DOMAIN_TAG_MIN_COUNT = 3
DOMAIN_TAG_FLOOR = 200
DOMAIN_TAG_LIMIT = 1000
TAG_BATCH = 250
MAX_DOMAINS = 20
# A peer's relation is read from at most PEER_MEMORY_LIMIT of the memories that mention the peer.
PEER_MEMORY_LIMIT = 200
PEER_RELATION_CHARS = 100
# Extraction writes the chat peer as A; prompts show the peer id in its place.
# A contact id written in a memory's text, not part of a longer word such as APP1.
WRITTEN_ID = re.compile(rf"(?<![A-Za-z0-9_])({CONTACT_ID.pattern})(?!\d)")
PEER_PLACEHOLDER = re.compile(r"(?<![A-Za-zＡ-Ｚａ-ｚ0-9０-９_])[AＡ](?![A-Za-zＡ-Ｚａ-ｚ0-9０-９_]|股)")


def memory_key(session: str, kind: str, content: str) -> str:
    """A memory's name across builds: its session's key, its kind (S or ES) and its text, however the chats are
    read."""
    text = json.dumps([session, kind, content], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:KEY_CHARS]


def local_ids(count: int) -> list[str]:
    """The numbers a prompt names its memories by, S1, S2, ..., short for the model to copy. The answer is mapped
    back to memory keys by place."""
    return [f"S{i}" for i in range(1, count + 1)]


def numbered(rows: list[dict]) -> list[dict]:
    return [{**row, "id": local} for row, local in zip(rows, local_ids(len(rows)), strict=True)]


def save(path: Path, value: Any) -> None:
    distill_profile.atomic_save_any_json(path, value, indent=2)


def load(path: Path) -> Any:
    return secure_storage.read_json(path)


def source_statistics(source_ids: list[str], by_id: dict[str, dict]) -> dict:
    """同一聊天内先平均，再对不同聊天等权平均。"""
    samples = defaultdict(list)
    for sid in source_ids:
        record = by_id[sid]
        samples[(record["peer"], record["sample"])].append(record)
    return {
        "support_count": len(samples),
        **{
            f"source_{field}_mean": round(
                fmean(fmean(record[field] for record in records) for records in samples.values()), 4
            )
            for field in ("confidence", "importance")
        },
    }


def allowed_dimensions(record: dict) -> tuple[int, ...]:
    if record["kind"] != "S":
        return (5, 7)
    if record["type"] == "preference":
        return (8,)
    if record["type"] == "goal":
        return (1, 3, 4, 5, 6)
    # Habits and skills arrive as stable facts, recent ones as current states.
    return (1, 2, 3, 4, 6, 8)


def read_memories(input_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    """Memories passing the score filters, named by their memory keys, and the chat_with name behind each peer id.
    A sample's id is its session key."""
    records: dict[str, dict] = {}
    peers: dict[str, dict] = {}
    for directory, field in (("state_people", "state_memories"), ("event_people", "event_memories")):
        for path in secure_storage.iter_files(input_dir / directory):
            if "manifest" in path.name:
                continue
            samples = load(path)
            if not isinstance(samples, list):
                raise ValueError(f"Expected sample array: {path}")
            for index, sample in enumerate(samples):
                sid = distill_profile.sample_id_for(sample, index)
                peer = sample.get("chat_with_id")
                if not isinstance(peer, str) or not CONTACT_ID.fullmatch(peer):
                    raise ValueError(f"chat_with_id must be a contact id such as P3: {path}, sample {sid}")
                peers.setdefault(peer, {"chat_with": sample.get("chat_with")})
                payload = sample.get(field)
                # A sample whose extraction failed has no answer, and the next build asks it again.
                if payload is None:
                    continue
                branches = (
                    [("S", payload, "content")]
                    if field == "state_memories"
                    else [("ES", payload.get("surface_events", []), "surface_event")]
                )
                for kind, memories, content_field in branches:
                    for memory_index, memory in enumerate(memories):
                        content = memory.get(content_field)
                        if not isinstance(content, str) or not content.strip():
                            raise ValueError(f"Empty memory: {path}, sample {sid}, index {memory_index}")
                        key = memory_key(sid, kind, content)
                        origin = {
                            "file": str(secure_storage.logical_path(path)),
                            "sample_id": sid,
                            "sample_index": index,
                            "kind": kind,
                            "memory_index": memory_index,
                        }
                        if key in records:
                            records[key]["origins"].append(origin)
                            continue
                        record = {
                            "id": key,
                            "sample": sid,
                            "peer": peer,
                            "kind": kind,
                            "sample_time": sample.get("time", ""),
                            "content": content,
                            "type": memory.get("type", kind),
                            "tags": memory.get("tags", []),
                            "importance": memory["importance"],
                            "confidence": memory["confidence"],
                            "origins": [origin],
                        }
                        for name in (
                            "preference_type",
                            "status",
                            "event_types",
                            "people",
                            "locations",
                        ):
                            if name in memory:
                                record[name] = memory[name]
                        records[key] = record
    selected = [row for row in records.values() if row["importance"] >= 2 and row["confidence"] >= 3]
    if not selected:
        raise ValueError(f"No extracted memories match the input and score filters in {input_dir}")
    # Ordered by what the memories are, not by the order the files were read in, so prompts follow suit.
    ordered = sorted(
        selected,
        key=lambda row: (row["sample_time"], row["sample"], row["kind"], row["origins"][0]["memory_index"]),
    )
    return ordered, {peer: peers[peer] for peer in sorted(peers, key=lambda peer: (len(peer), peer))}


def prompt_record(record: dict, *, include_sample_time: bool = False) -> dict:
    row = {key: record[key] for key in ("id", "content")}
    if record.get("status"):
        row["status"] = record["status"]
    if include_sample_time and record.get("sample_time"):
        row["sample_time"] = record["sample_time"]
    if record.get("sensitivity"):
        row["sensitivity"] = record["sensitivity"]
    if record.get("peer"):
        row["content"] = PEER_PLACEHOLDER.sub(lambda _: record["peer"], row["content"])
        if record["type"] == "preference":
            row["peer"] = record["peer"]
    return row


async def codex_config(command: str) -> dict:
    process = await asyncio.create_subprocess_exec(
        command,
        "app-server",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def read_config():
        messages = [
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": {"name": "weclone-context", "version": "1.0"},
                },
            },
            {
                "id": 2,
                "method": "config/read",
                "params": {
                    "cwd": str(PROJECT_ROOT),
                    "includeLayers": False,
                },
            },
        ]
        for message in messages:
            process.stdin.write((json.dumps(message) + "\n").encode())
            await process.stdin.drain()
            while line := await process.stdout.readline():
                response = json.loads(line)
                if response.get("id") == message["id"]:
                    if "error" in response:
                        raise ValueError(f"Codex {message['method']} failed: {response['error']}")
                    break
            else:
                raise ValueError("Codex exited before returning its configuration")
        return response["result"]["config"]

    try:
        return await asyncio.wait_for(read_config(), timeout=30)
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


def resolve_context_window(args: argparse.Namespace) -> int:
    """The input token budget: --max-context-tokens as given, else a share of the model's context window, taken from
    the settings for the API and from Codex's model catalog, or DEFAULT_CONTEXT_WINDOW when neither tells."""
    if args.max_context_tokens is not None:
        return args.max_context_tokens
    distill_config = distill_profile.load_agent_distill_config(args.config_path)
    provider = args.llm_provider or distill_config.get("llm_provider")
    if distill_profile.normalize_llm_provider(provider) == "api":
        window = distill_profile.optional_positive_config_int(
            distill_config,
            "context_window",
            None,
            section="agent_distill_args",
            config_path=args.config_path,
        )
        return (window or DEFAULT_CONTEXT_WINDOW) * INPUT_PERCENT // 100
    config = distill_profile.load_codex_exec_config(args.config_path)
    command = config.get("command", "codex")
    try:
        effective_config = asyncio.run(codex_config(command))
        catalog = json.loads(
            subprocess.run(
                [command, "debug", "models", "--bundled"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout
        )
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError):
        catalog, effective_config = {}, {}
    for model in catalog.get("models", []):
        if model.get("slug") == config.get("model"):
            window = effective_config.get("model_context_window") or model.get("context_window")
            percent = model.get("effective_context_window_percent", INPUT_PERCENT)
            if type(window) is int and window > 0:
                return window * percent // 100
    return DEFAULT_CONTEXT_WINDOW * INPUT_PERCENT // 100


def input_budget(args: argparse.Namespace) -> InputBudget:
    args.max_context_tokens = resolve_context_window(args)
    return InputBudget(args.max_context_tokens, args.token_encoding, args.tokenizer_file)


class InputBudget:
    def __init__(self, max_tokens: int, encoding: str, tokenizer_file: Path | None = None):
        self.max_tokens = max_tokens
        if tokenizer_file is not None:
            from weclone.utils.token_counter import count_tokens

            self.tokenizer = str(tokenizer_file.resolve())
            self.count = lambda text: count_tokens(text, tokenizer_file=tokenizer_file)
        else:
            import tiktoken

            tokenizer = tiktoken.get_encoding(encoding)
            self.tokenizer = encoding
            self.count = lambda text: len(tokenizer.encode(text, disallowed_special=()))

    def fits(self, prompt: str) -> bool:
        return self.count(prompt) <= self.max_tokens

    def check(self, prompt: str) -> dict:
        tokens = self.count(prompt)
        if tokens > self.max_tokens:
            raise ValueError(
                "Prompt exceeds input budget: "
                f"{tokens}/{self.max_tokens} tokens ({self.tokenizer}); rerun prepare or increase the budget"
            )
        return {"chars": len(prompt), "tokens": tokens, "tokenizer": self.tokenizer}


def record_tags(record: dict) -> list[str]:
    return list(dict.fromkeys(tag.strip() for tag in record["tags"] if isinstance(tag, str) and tag.strip()))


def tag_counts(records: list[dict]) -> Counter:
    return Counter(tag for row in records for tag in record_tags(row))


def domain_tags(counts: Counter) -> list[str]:
    ranked = sorted(counts, key=lambda tag: (-counts[tag], tag))
    frequent = sum(counts[tag] >= DOMAIN_TAG_MIN_COUNT for tag in ranked)
    return ranked[: min(DOMAIN_TAG_LIMIT, max(frequent, DOMAIN_TAG_FLOOR))]


def domain_entries(entries: Any, taken: set[str]) -> list[dict]:
    """Domains with names and descriptions stripped, their names Chinese and unlike each other and the taken ones."""
    if not isinstance(entries, list):
        raise ValueError("Domains must be an array")
    domains, names = [], set(taken)
    for domain in entries:
        if not isinstance(domain, dict) or set(domain) != {"name", "description"}:
            raise ValueError("Domain requires name and description")
        name = domain["name"].strip() if isinstance(domain["name"], str) else ""
        if not chinese_attr(name) or name in names:
            raise ValueError("Domain names must be unique Chinese names")
        if not isinstance(domain["description"], str) or not domain["description"].strip():
            raise ValueError("Domain description is empty")
        names.add(name)
        domains.append({"name": name, "description": domain["description"].strip()})
    return domains


def validate_domains(payload: Any) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"domains"}:
        raise ValueError("Domain induction requires domains array")
    domains = domain_entries(payload["domains"], set())
    if not 1 <= len(domains) <= MAX_DOMAINS:
        raise ValueError(f"Domain induction must return 1 to {MAX_DOMAINS} domains")
    return domains


def validate_tag_domains(
    payload: Any, ids: set[int], domain_count: int, *, unplaced: bool = False
) -> dict[int, int]:
    """Each tag's domain number; 0 for a tag that fits none, when `unplaced` allows it."""
    if not isinstance(payload, dict) or set(payload) != {"items"} or not isinstance(payload["items"], list):
        raise ValueError("Tag mapping requires items array")
    mapping = {}
    for item in payload["items"]:
        if not isinstance(item, dict) or set(item) != {"id", "domain"}:
            raise ValueError("Tag mapping item requires id and domain")
        if type(item["id"]) is not int or item["id"] not in ids or item["id"] in mapping:
            raise ValueError("Unknown or duplicate tag id")
        if type(item["domain"]) is not int or not (0 if unplaced else 1) <= item["domain"] <= domain_count:
            raise ValueError("Unknown domain id")
        mapping[item["id"]] = item["domain"]
    if len(mapping) != len(ids):
        raise ValueError("Missing tag ids")
    return mapping


def validate_new_domains(
    payload: Any, ids: set[int], domains: list[dict], limit: int
) -> tuple[list[dict], dict[int, int]]:
    """The domains added after the given ones, at most `limit` and each holding a tag, and each tag's domain."""
    if not isinstance(payload, dict) or set(payload) != {"domains", "items"}:
        raise ValueError("New domains require domains and items")
    added = domain_entries(payload["domains"], {domain["name"] for domain in domains})
    if len(added) > limit:
        raise ValueError(f"At most {limit} domains may be added")
    mapping = validate_tag_domains({"items": payload["items"]}, ids, len(domains) + len(added))
    if set(range(len(domains) + 1, len(domains) + len(added) + 1)) - set(mapping.values()):
        raise ValueError("A new domain holds no tag")
    return added, mapping


def induce_domains(tags: list[str], counts: Counter, runner: LLMTasks) -> tuple[list[dict], dict[str, int]]:
    """Domains induced from the tags, and the domain number of each tag."""
    domains = runner.run(
        [{"stage": "domains", "prompt": domain_prompt([(tag, counts[tag]) for tag in tags])}],
        lambda payload, _: validate_domains(payload),
    )[0]
    tasks = [
        {"stage": "tag_domains", "ids": [i for i, _ in batch], "prompt": tag_domain_prompt(domains, batch)}
        for batch in distill_profile.batched(list(enumerate(tags, 1)), TAG_BATCH)
    ]
    results = runner.run(
        tasks, lambda payload, task: validate_tag_domains(payload, set(task["ids"]), len(domains))
    )
    return domains, {tags[i - 1]: domain for result in results for i, domain in result.items()}


def extend_domains(
    previous: dict, tags: list[str], counts: Counter, runner: LLMTasks
) -> tuple[list[dict], dict[str, int]]:
    """The previous version's domains and tag mapping, with the tags new to it mapped, onto domains added for them
    when none fits. Domains keep their numbers, also those without memories this time, so the domain list each
    classification unit holds stays the same."""
    domains, mapping = list(previous["domains"]), dict(previous["tags"])
    new = [tag for tag in tags if tag not in mapping]
    if not new:
        return domains, mapping
    tasks = [
        {
            "stage": "tag_domains",
            "ids": [i for i, _ in batch],
            "prompt": tag_domain_prompt(domains, batch, new=True),
        }
        for batch in distill_profile.batched(list(enumerate(new, 1)), TAG_BATCH)
    ]
    results = runner.run(
        tasks,
        lambda payload, task: validate_tag_domains(payload, set(task["ids"]), len(domains), unplaced=True),
    )
    placed = {new[i - 1]: domain for result in results for i, domain in result.items()}
    mapping.update((tag, domain) for tag, domain in placed.items() if domain)
    homeless = [tag for tag in new if not placed[tag]]
    room = MAX_DOMAINS - len(domains)
    # With no room for a domain the tags stay unmapped, which only leaves their memories out of the batching by domain.
    if homeless and room > 0:
        numbered_tags = [(i, tag, counts[tag]) for i, tag in enumerate(homeless, 1)]
        [(added, placed)] = runner.run(
            [
                {
                    "stage": "new_domains",
                    "ids": [i for i, _, _ in numbered_tags],
                    "prompt": new_domain_prompt(domains, numbered_tags, room),
                }
            ],
            lambda payload, task: validate_new_domains(payload, set(task["ids"]), domains, room),
        )
        domains += added
        mapping.update((homeless[i - 1], domain) for i, domain in placed.items())
    return domains, mapping


def peer_memories(records: list[dict], limit: int = PEER_MEMORY_LIMIT) -> dict[str, list[dict]]:
    """Each peer's memories that mention the peer: state memories first, then events by importance, oldest first."""
    mentions = defaultdict(list)
    for row in records:
        if PEER_PLACEHOLDER.search(row["content"]):
            mentions[row["peer"]].append(row)
    selected = {}
    for peer in sorted(mentions, key=lambda peer: (len(peer), peer)):
        ranked = sorted(
            mentions[peer],
            key=lambda row: (row["kind"] != "S", -row["importance"], row["sample_time"], row["id"]),
        )
        selected[peer] = sorted(ranked[:limit], key=lambda row: (row["sample_time"], row["id"]))
    return selected


def validate_peer(payload: Any) -> str:
    """The peer's relation to B in one line; empty when the memories do not show it."""
    if (
        not isinstance(payload, dict)
        or set(payload) != {"relation"}
        or not isinstance(payload["relation"], str)
    ):
        raise ValueError("Peer relation requires relation")
    relation = " ".join(payload["relation"].split())
    if len(relation) > PEER_RELATION_CHARS:
        raise ValueError("Peer relation is too long")
    return relation


def provisional_domains(records: list[dict], mapping: dict[str, int], counts: Counter) -> list[int | None]:
    """Majority domain of each memory's mapped tags; ties go to the domain of the rarest tag."""
    domains = []
    for row in records:
        tags = [tag for tag in record_tags(row) if tag in mapping]
        votes = Counter(mapping[tag] for tag in tags)
        if not votes:
            domains.append(None)
            continue
        best = max(votes.values())
        rarest = min((tag for tag in tags if votes[mapping[tag]] == best), key=lambda tag: (counts[tag], tag))
        domains.append(mapping[rarest])
    return domains


def classification_batches(
    records: list[dict],
    domains: list[int | None],
    counts: Counter,
    *,
    max_records: int,
    prompt: Callable[[list[dict], tuple[int, ...]], str],
    budget: InputBudget | None = None,
) -> list[list[dict]]:
    """Batch memories by allowed dimensions, ordered by provisional domain, rarest shared tag and time."""

    def rarest(row):
        tags = [tag for tag in record_tags(row) if counts[tag] >= 2]
        return min(tags, key=lambda tag: (counts[tag], tag)) if tags else None

    def fit(rows, dims):
        if budget is None or budget.fits(prompt(rows, dims)):
            return [rows]
        batches, current = [], []
        for row in rows:
            if not budget.fits(prompt([row], dims)):
                raise ValueError(f"Record {row['id']} exceeds the token input budget")
            if current and not budget.fits(prompt(current + [row], dims)):
                batches.append(current)
                current = []
            current.append(row)
        return batches + [current]

    partitions: dict[tuple[int, ...], list[tuple[tuple, dict]]] = defaultdict(list)
    for row, domain in zip(records, domains, strict=True):
        tag = rarest(row)
        key = (domain is None, domain or 0, tag is None, tag or "", row["sample_time"], row["id"])
        partitions[allowed_dimensions(row)].append((key, row))
    batches = []
    for dims, rows in partitions.items():
        ordered = [row for _, row in sorted(rows, key=lambda pair: pair[0])]
        for start in range(0, len(ordered), max_records):
            batches.extend(fit(ordered[start : start + max_records], dims))
    return batches


def chinese_attr(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and bool(re.search(r"[\u3400-\u9fff]", value))


def named(record: dict) -> set[str]:
    """The memory's own peer and the peers its text names."""
    return {record.get("peer"), *WRITTEN_ID.findall(record.get("content", ""))}


def validate_classification(
    payload: Any, records: list[dict], domain_count: int, peers: set[str] | None = None
) -> list[dict]:
    """A classify answer's items, checked. `mentions` must name chat peers: with `peers` given, one of them, the
    memory's own peer or one its text names."""
    if not isinstance(payload, dict) or set(payload) != {"items"} or not isinstance(payload["items"], list):
        raise ValueError("Classification requires items array")
    expected = {row["id"]: row for row in records}
    seen = set()
    for item in payload["items"]:
        if not isinstance(item, dict) or set(item) != {"id", "fields", "sensitivity", "mentions"}:
            raise ValueError("Classification item requires id, fields, sensitivity and mentions")
        if item["sensitivity"] not in SENSITIVITY_LEVELS:
            raise ValueError("Unknown sensitivity level")
        mentions = item["mentions"]
        if (
            not isinstance(mentions, list)
            or len(mentions) != len(set(mentions))
            or not all(isinstance(peer, str) and CONTACT_ID.fullmatch(peer) for peer in mentions)
            or (peers is not None and not set(mentions) <= peers | named(expected.get(item["id"], {})))
        ):
            raise ValueError("mentions must name chat peers once each")
        rid = item["id"]
        if not isinstance(rid, str) or rid not in expected or rid in seen:
            raise ValueError("Unknown or duplicate classification id")
        seen.add(rid)
        if not isinstance(item["fields"], list):
            raise ValueError("fields must be an array")
        pairs = set()
        for field in item["fields"]:
            if (
                not isinstance(field, dict)
                or set(field) != {"dim", "domain"}
                or type(field["dim"]) is not int
                or field["dim"] not in allowed_dimensions(expected[rid])
                or type(field["domain"]) is not int
                or not 1 <= field["domain"] <= domain_count
            ):
                raise ValueError("Invalid dimension/source combination or domain")
            pair = (field["dim"], field["domain"])
            if pair in pairs:
                raise ValueError("Duplicate dimension and domain assignment")
            pairs.add(pair)
    if seen != set(expected):
        raise ValueError("Missing classification ids")
    return payload["items"]


def classification_answer(
    payload: Any, task: dict, by_id: dict[str, dict], domain_count: int, peers: set[str]
) -> list[dict]:
    """A classify request's items, checked against the numbers its prompt gave the memories, with memory keys."""
    keys = dict(zip(task["ids"], task["keys"], strict=True))
    items = validate_classification(
        payload, [{**by_id[keys[i]], "id": i} for i in task["ids"]], domain_count, peers
    )
    return [{**item, "id": keys[item["id"]]} for item in items]


def validate_summary(payload: Any, source_ids: set[str]) -> dict:
    if not isinstance(payload, dict) or set(payload) != {"facts"}:
        raise ValueError("Summary requires facts")
    if not isinstance(payload["facts"], list):
        raise ValueError("Summary facts must be an array")
    for fact in payload["facts"]:
        if not isinstance(fact, dict) or set(fact) != {
            "attr",
            "value",
            "source_ids",
            "sensitivity",
            "time_scope",
        }:
            raise ValueError("Fact requires attr, value, source_ids, sensitivity and time_scope")
        if fact["sensitivity"] not in SENSITIVITY_LEVELS:
            raise ValueError("Unknown sensitivity level")
        if fact["time_scope"] not in TIME_SCOPES:
            raise ValueError("Unknown time scope")
        if not chinese_attr(fact["attr"]) or not isinstance(fact["value"], str) or not fact["value"].strip():
            raise ValueError("Missing Chinese attribute or value")
        ids = fact["source_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(i, str) for i in ids)
            or len(ids) != len(set(ids))
            or set(ids) - source_ids
        ):
            raise ValueError("Duplicate or unknown fact sources")
    return payload


def summary_groups(classifications: list[dict], by_id: dict[str, dict], domains: list[dict]) -> list[dict]:
    """Summary units: chat peer for dimension 6, (domain, dimension) for the others, named by the domain, and split by
    chat peer for dimension 7 too, so a new chat leaves the groups of the others as they were."""
    members: dict[tuple[int, int, str], set[str]] = defaultdict(set)
    for item in classifications:
        peer = by_id[item["id"]]["peer"]
        for field in item["fields"]:
            if field["dim"] == 6:
                members[(6, 0, peer)].add(item["id"])
            else:
                members[(field["dim"], field["domain"], peer if field["dim"] == 7 else "")].add(item["id"])
    groups = []
    for (dim, domain, peer), ids in sorted(
        members.items(), key=lambda pair: (*pair[0][:2], len(pair[0][2]), pair[0][2])
    ):
        label = {} if dim == 6 else {"domain": domains[domain - 1]["name"]}
        if peer:
            label["peer"] = peer
        groups.append({"dim": dim, **label, "source_ids": sorted(ids)})
    return groups


def summary_unit(group: dict, by_id: dict[str, dict]) -> str:
    """What a group's facts follow from: the rules of its dimension, its domain and peer, and its memories with their
    privacy levels."""
    records = sorted(
        (by_id[rid] for rid in group["source_ids"]), key=lambda row: (row["sample_time"], row["id"])
    )
    return cache_key(
        "summary_unit",
        *summary_rules(group["dim"]),
        group["dim"],
        group.get("domain"),
        group.get("peer"),
        [prompt_record(row, include_sample_time=True) for row in records],
    )


def classify_unit(row: dict, domains: list[dict], relations: dict[str, str]) -> str:
    """What a memory's classification follows from: the rules for its dimensions, the domains, the relation of its
    chat peer and the memory as a prompt shows it. Its mentions also follow from the other peers' relations, left
    out here so that a new chat does not classify every memory again: a memory keeps the mentions it got when it was
    classified."""
    shown = prompt_record(row)
    del shown["id"]
    return cache_key(
        "classify_unit",
        *classify_rules(allowed_dimensions(row)),
        CLASSIFY_SCHEMA,
        domain_block(domains),
        relations.get(row["peer"], ""),
        shown,
    )


def task_schema(task: dict) -> dict:
    if "schema" in task:
        return task["schema"]
    if "members" in task:
        return BATCH_SUMMARY_SCHEMA
    return {
        "domains": DOMAIN_SCHEMA,
        "tag_domains": TAG_DOMAIN_SCHEMA,
        "new_domains": NEW_DOMAIN_SCHEMA,
        "peers": PEER_SCHEMA,
        "classify": CLASSIFY_SCHEMA,
    }.get(task["stage"], SUMMARY_SCHEMA)


class LLMTasks:
    """Runs prompt tasks on the configured model. Answers live in an LLM cache keyed by stage, prompt and schema, so
    tasks answered by an earlier run, or before a failure, are not asked again. From scratch (args.from_scratch),
    tasks of other stages than CACHED_FROM_SCRATCH are asked again and their answers replace the cached ones."""

    def __init__(self, args: argparse.Namespace, cache_path: Path | None = None):
        from weclone.core.inference.llm_client import build_llm_client

        self.from_scratch = bool(getattr(args, "from_scratch", False))

        options = distill_profile.default_args()
        options.config_path = args.config_path
        options.llm_provider = args.llm_provider
        options = self.options = distill_profile.resolve_llm_args(options)
        self.budget = input_budget(args)
        self.cache = LLMCache(cache_path)
        self.client = build_llm_client(
            options.llm_provider,
            config_path=options.config_path,
            model=options.model,
            max_workers=options.batch_size,
            timeout=options.timeout,
            effort=options.effort,
            reasoning_effort=options.reasoning_effort,
            extra_body=options.extra_body,
            structured_output=options.structured_output,
            command=options.codex_command,
            sandbox=options.codex_sandbox,
        )

    def run(self, tasks: list[dict], validate) -> list[Any]:
        """Each task's answer as `validate` returns it. `validate` is called for each answer as it comes back, and
        again for every task once all have. Raises when a task got no valid answer, after the others are asked."""
        from weclone.core.inference.llm_client import LLMRequest, generate_each

        input_stats = [self.budget.check(task["prompt"]) for task in tasks]
        schemas = [task_schema(task) for task in tasks]
        keys = [cache_key(task["stage"], task["prompt"], schema) for task, schema in zip(tasks, schemas)]
        fresh = {
            key
            for key, task in zip(keys, tasks)
            if getattr(self, "from_scratch", False) and task["stage"] not in CACHED_FROM_SCRATCH
        }
        answers = self.cache.get_many(key for key in keys if key not in fresh)
        # One request per question, even when several tasks ask the same one.
        first: dict[str, int] = {}
        for i, key in enumerate(keys):
            if key not in answers:
                first.setdefault(key, i)
        pending = list(first.values())
        if tasks:
            logger.info(
                "{stage}: tasks={counts[tasks]} pending={counts[pending]} max_input_tokens={counts[max_input_tokens]}",
                stage=tasks[0]["stage"],
                counts={
                    "tasks": len(tasks),
                    "pending": len(pending),
                    "max_input_tokens": max(item["tokens"] for item in input_stats),
                },
            )

        def check(i: int, response) -> Any:
            if not response.ok or response.finish_reason in {"length", "max_tokens"}:
                raise ValueError(response.error or "Failed or truncated response")
            validate(response.parsed_json, tasks[i])
            return response.parsed_json

        jobs = (
            (
                i,
                LLMRequest.from_prompt(
                    tasks[i]["prompt"],
                    provider=self.options.llm_provider,
                    model=self.options.model,
                    effort=self.options.effort,
                    max_tokens=self.options.max_tokens,
                    timeout=self.options.timeout,
                    json_mode=True,
                    metadata={"stage": tasks[i]["stage"], "task_id": keys[i]},
                    json_schema=schemas[i],
                ),
            )
            for i in pending
        )
        errors: Counter[str] = Counter()
        answered = []

        def keep():
            self.cache.put_many((row for row in answered if row[0] not in fresh))
            self.cache.put_many((row for row in answered if row[0] in fresh), replace=True)
            answered.clear()

        try:
            for settled in generate_each(self.client, jobs, check):
                i = settled.job
                if settled.error:
                    errors[settled.error] += 1
                    continue
                answers[keys[i]] = settled.result
                answered.append((keys[i], tasks[i]["stage"], settled.result, settled.attempts[-1].model))
                # Each write of an encrypted cache rewrites all of it, so answers are kept a few at a time.
                if len(answered) >= self.options.batch_size:
                    keep()
        finally:
            keep()
        failed = errors.total()
        if failed:
            logger.error(
                "{stage}: {counts[failed]} LLM tasks failed",
                stage=tasks[0]["stage"],
                counts={"failed": failed},
            )
            reasons = "; ".join(f"{error} ×{count}" for error, count in errors.most_common(3))
            raise RuntimeError(
                f"{failed} LLM tasks failed ({reasons}). Rerun the same command to retry them, "
                f"answered tasks are read from {self.cache.path}"
            )
        return [validate(answers[key], task) for key, task in zip(keys, tasks)]

    def close(self) -> None:
        self.client.close()


def localize(tasks: list[dict]) -> tuple[list[dict], list[str]]:
    """Copies of the summary tasks of one prompt that name memories by its numbers, S1, S2, ... in the order the
    prompt shows them, and the memory key behind each number."""
    numbers: dict[str, str] = {}

    def number(key: str) -> str:
        return numbers.setdefault(key, f"S{len(numbers) + 1}")

    copies = []
    for task in tasks:
        if task["stage"] == "reduce":
            rows = [
                {**fact, "source_ids": [number(sid) for sid in fact["source_ids"]]} for fact in task["rows"]
            ]
        else:
            rows = [{**row, "id": number(row["id"])} for row in task["rows"]]
        local = sorted((number(sid) for sid in task["source_ids"]), key=lambda local: int(local[1:]))
        copies.append({**task, "rows": rows, "source_ids": local})
    return copies, list(numbers)


def single_prompt(task: dict) -> str:
    """The prompt of a summary task asked on its own, the task named by its prompt's numbers."""
    return summarize_prompt(
        task["dim"],
        task["rows"],
        reduced=task["stage"] == "reduce",
        peer=task.get("peer"),
        domain=task.get("domain"),
    )


def pack_summary(
    dim: int,
    rows: list[dict],
    *,
    reduced: bool,
    budget: InputBudget | None = None,
    peer: str | None = None,
    domain: str | None = None,
    max_records: int = 300,
) -> list[dict]:
    """Summary tasks of one group's rows, cut where a prompt would exceed `max_records` memories or the budget."""

    def task(batch):
        return {
            "stage": "reduce" if reduced else "summarize",
            "dim": dim,
            "domain": domain,
            "peer": peer,
            "rows": batch,
            "source_ids": sorted(
                {sid for row in batch for sid in (row["source_ids"] if reduced else [row["id"]])}
            ),
        }

    def prompt(batch):
        return single_prompt(localize([task(batch)])[0][0])

    def fits(items):
        if not reduced and len(items) > max_records:
            return False
        return budget is None or budget.fits(prompt(items))

    batches, current = [], []
    for row in rows:
        proposed = current + [row]
        if not fits(proposed):
            if not current:
                raise ValueError("Single summary record exceeds the token input budget")
            batches.append(current)
            current = [row]
            if not fits(current):
                raise ValueError("Single summary record exceeds the token input budget")
        else:
            current = proposed
    if current:
        batches.append(current)
    return [{**task(batch), "prompt": prompt(batch)} for batch in batches]


def summary_request(tasks: list[dict]) -> dict:
    """The request of summary tasks asked together, named by its prompt's numbers, with the memory key of each
    number in `keys`."""
    members, keys = localize(tasks)
    if len(members) == 1:
        return {**members[0], "prompt": single_prompt(members[0]), "keys": keys}
    return {
        "stage": members[0]["stage"],
        "members": members,
        "prompt": batch_summary_prompt(members),
        "keys": keys,
    }


def summary_answer(payload: Any, request: dict) -> list[dict]:
    """Each task's facts of a summary request, checked against the prompt's numbers, citing memory keys."""
    results = (
        validate_summary_batch(payload, request)
        if "members" in request
        else [validate_summary(payload, set(request["source_ids"]))]
    )
    keys = dict(zip(local_ids(len(request["keys"])), request["keys"], strict=True))
    return [
        {
            "facts": [
                {**fact, "source_ids": [keys[sid] for sid in fact["source_ids"]]} for fact in result["facts"]
            ]
        }
        for result in results
    ]


def validate_summary_batch(payload: Any, task: dict) -> list[dict]:
    if not isinstance(payload, dict) or set(payload) != {"groups"} or not isinstance(payload["groups"], list):
        raise ValueError("Batched summary requires groups array")
    results = {}
    request_sources = {sid for member in task["members"] for sid in member["source_ids"]}
    for group in payload["groups"]:
        if not isinstance(group, dict) or set(group) != {"id", "facts"}:
            raise ValueError("Batched summary group requires id and facts")
        i = group["id"]
        if type(i) is not int or i not in range(len(task["members"])) or i in results:
            raise ValueError("Unknown or duplicate summary group id")
        results[i] = validate_summary({"facts": group["facts"]}, request_sources)
        used = {sid for fact in group["facts"] for sid in fact["source_ids"]}
        cross_group = used - set(task["members"][i]["source_ids"])
        if cross_group:
            logging.getLogger(__name__).warning(
                "Summary group %s references sources from other groups in this request: %s",
                i,
                sorted(cross_group),
            )
    if len(results) != len(task["members"]):
        raise ValueError("Missing summary groups")
    return [results[i] for i in range(len(task["members"]))]


def summary_partitions(
    tasks: list[dict], owners: list[int] | None = None
) -> dict[tuple, list[tuple[int, dict]]]:
    """Summary tasks that may share a request: one stage and dimension, and one domain unless memories link
    them. The parts of one group, tasks with the same owner, stay in one partition."""
    keys = []
    for task in tasks:
        # Identity candidates of one person spread over domains (study status under background and under
        # study, employment under job search and under work), and only one request can see which replaced which.
        domain = None if task["dim"] == 1 else task.get("domain")
        keys.append((task["stage"], task["dim"], domain))
    # A memory classified under several domains feeds a group in each, and separate requests each write its fact.
    # Profile groups linked by shared memories leave their domains for one partition, so one request writes the fact
    # once. Dimension 7 is summarized per domain, and linking it would merge whole domains.
    parent = list(range(len(tasks)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple, int] = {}
    for i, task in enumerate(tasks):
        if task["dim"] in PROFILE_DIMS:
            for sid in task["source_ids"]:
                parent[root(i)] = root(first.setdefault((task["stage"], task["dim"], sid), i))
        if owners is not None:
            parent[root(i)] = root(first.setdefault(("owner", owners[i]), i))
    spans = defaultdict(set)
    for i, key in enumerate(keys):
        spans[root(i)].add(key)
    partitions = defaultdict(list)
    for i, task in enumerate(tasks):
        linked = len(spans[root(i)]) > 1
        partitions[(*keys[i][:2], ("linked", root(i))) if linked else keys[i]].append((i, task))
    return partitions


def run_summary_tasks(
    tasks: list[dict],
    runner: LLMTasks,
    max_groups: int,
    budget: InputBudget | None,
    max_records: int = 300,
    owners: list[int] | None = None,
) -> list[dict]:
    """Each task's result. Tasks with the same owner are parts of one group."""
    partitions = summary_partitions(tasks, owners)
    requests, positions = [], []

    def fits(batch):
        source_count = len({sid for _, task in batch for sid in task["source_ids"]})
        return (
            len(batch) <= max_groups
            and (batch[0][1]["stage"] != "summarize" or source_count <= max_records)
            and (
                budget is None or budget.fits(batch_summary_prompt(localize([task for _, task in batch])[0]))
            )
        )

    def append(batch):
        requests.append(summary_request([task for _, task in batch]))
        positions.append([i for i, _ in batch])

    for entries in partitions.values():
        if entries[0][1]["dim"] == 6:
            for entry in entries:
                append([entry])
            continue
        # Answered in one request, the parts of a group are merged into a few broad facts that leave most of
        # their memories uncited, so the k-th parts of the partition's groups share requests and a reduce
        # merges each group's parts.
        layer, seen = {}, Counter()
        for i, _ in entries:
            owner = i if owners is None else owners[i]
            layer[i], seen[owner] = seen[owner], seen[owner] + 1
        current = []
        for entry in sorted(entries, key=lambda entry: layer[entry[0]]):
            if current and (layer[current[-1][0]] != layer[entry[0]] or not fits(current + [entry])):
                append(current)
                current = []
            current.append(entry)
        if current:
            append(current)
    results = runner.run(requests, summary_answer)
    ordered = [None] * len(tasks)
    for indices, batch in zip(positions, results):
        for i, result in zip(indices, batch):
            ordered[i] = result
    return ordered


def summarize_groups(
    groups: list[dict],
    by_id: dict[str, dict],
    runner: LLMTasks,
    budget: InputBudget | None = None,
    max_groups: int = 30,
    max_records: int = 300,
    part_records: int = 30,
) -> list[dict]:
    states = []
    for group in groups:
        records = sorted(
            (by_id[rid] for rid in group["source_ids"]), key=lambda row: (row["sample_time"], row["id"])
        )
        rows = [prompt_record(row, include_sample_time=True) for row in records]
        states.append({"rows": rows, "reduced": False, "result": None})
    while any(state["result"] is None for state in states):
        tasks, owners = [], []
        for i, (group, state) in enumerate(zip(groups, states)):
            if state["result"] is not None:
                continue
            # Summarized as one long group, a large profile group gets a few broad facts that leave most of
            # its memories uncited, so it is cut into time-ordered parts of similar size. Identity keeps
            # every domain in one request, and dimensions 6 and 7 never reach the profile, so their groups
            # stay whole.
            rows, limit = state["rows"], max_records
            if group["dim"] in PROFILE_DIMS and group["dim"] != 1:
                limit = min(max_records, math.ceil(len(rows) / math.ceil(len(rows) / part_records)))
            batch = pack_summary(
                group["dim"],
                rows,
                reduced=state["reduced"],
                budget=budget,
                # Only relations are written about the peer; a dimension 7 group keeps its peer for reuse alone.
                peer=group.get("peer") if group["dim"] == 6 else None,
                domain=group.get("domain"),
                max_records=limit,
            )
            tasks.extend(batch)
            owners.extend([i] * len(batch))
        results = run_summary_tasks(tasks, runner, max_groups, budget, max_records=max_records, owners=owners)
        by_group = defaultdict(list)
        for i, result in zip(owners, results):
            by_group[i].append(result)
        for i, batch_results in by_group.items():
            state = states[i]
            facts = [fact for result in batch_results for fact in result["facts"]]
            if len(batch_results) == 1 or not facts:
                state["result"] = {"facts": facts}
            elif state["reduced"] and len(json.dumps(facts, ensure_ascii=False)) >= len(
                json.dumps(state["rows"], ensure_ascii=False)
            ):
                raise ValueError("Cross-batch results do not shrink within the model context window")
            else:
                state["rows"], state["reduced"] = facts, True
    return [state["result"] for state in states]


def previous_version(run_dir: Path | None) -> dict | None:
    """The domains and the organized memories of the previous version, or None when it has none of the current
    format."""
    if run_dir is None:
        return None
    folder = run_dir / "memory_organization"
    paths = {"domains": folder / "domains.json", "organized": folder / "organized_memories.json"}
    if not all(secure_storage.file_exists(path) for path in paths.values()):
        return None
    found = {name: load(path) for name, path in paths.items()}
    return found if found["organized"].get("format") == PROFILE_FORMAT else None


def classify(
    records: list[dict],
    by_id: dict[str, dict],
    domains: list[dict],
    mapping: dict[str, int],
    relations: dict[str, str],
    args: argparse.Namespace,
    budget: InputBudget,
    get_runner: Callable[[], LLMTasks],
    cache: LLMCache,
    fresh: bool,
) -> tuple[list[dict], list[dict]]:
    """Each memory's classification, and the requests sent for them. A memory whose unit has a classification already
    reuses it, unless `fresh`; the others go out in batches, one per unit."""
    units = {row["id"]: classify_unit(row, domains, relations) for row in records}
    found = {} if fresh else cache.get_many(units.values())
    pending, asked = [], set()
    for row in records:
        if units[row["id"]] not in found and units[row["id"]] not in asked:
            asked.add(units[row["id"]])
            pending.append(row)
    counts = tag_counts(records)

    def prompt(rows, dims):
        return classify_prompt(numbered([prompt_record(row) for row in rows]), dims, domains, relations)

    batches = classification_batches(
        pending,
        provisional_domains(pending, mapping, counts),
        counts,
        max_records=args.max_records,
        prompt=prompt,
        budget=budget,
    )
    tasks = [
        {
            "stage": "classify",
            "ids": local_ids(len(batch)),
            "keys": [row["id"] for row in batch],
            "prompt": prompt(batch, allowed_dimensions(batch[0])),
        }
        for batch in batches
    ]
    logger.info(
        "classify: memories={counts[memories]} asked={counts[asked]}",
        counts={"memories": len(records), "asked": len(pending)},
    )
    if tasks:
        results = get_runner().run(
            tasks,
            lambda payload, task: classification_answer(payload, task, by_id, len(domains), set(relations)),
        )
        answered = {
            units[item["id"]]: {
                "fields": item["fields"],
                "sensitivity": item["sensitivity"],
                "mentions": item["mentions"],
            }
            for batch in results
            for item in batch
        }
        cache.put_many(((key, "classify_unit", value, "") for key, value in answered.items()), replace=fresh)
        found.update(answered)
    classifications = [{"id": row["id"], **found[units[row["id"]]]} for row in records]
    return validate_classification({"items": classifications}, records, len(domains)), tasks


def summarize(
    groups: list[dict],
    by_id: dict[str, dict],
    args: argparse.Namespace,
    budget: InputBudget,
    get_runner: Callable[[], LLMTasks],
    cache: LLMCache,
    fresh: bool,
) -> list[dict]:
    """Each group's facts. A group whose unit was summarized before reuses those facts, unless `fresh` or they cite
    a memory this run does not have; the others are summarized, and kept for the next build."""
    units = [summary_unit(group, by_id) for group in groups]
    found = {} if fresh else cache.get_many(units)
    results = [
        found[unit]
        if unit in found and all(sid in by_id for fact in found[unit]["facts"] for sid in fact["source_ids"])
        else None
        for unit in units
    ]
    missing = [i for i, result in enumerate(results) if result is None]
    logger.info(
        "summarize: groups={counts[groups]} reused={counts[reused]}",
        counts={"groups": len(groups), "reused": len(groups) - len(missing)},
    )
    if missing:
        answered = summarize_groups(
            [groups[i] for i in missing],
            by_id,
            get_runner(),
            budget=budget,
            max_groups=args.max_summary_groups,
            max_records=args.max_summary_records,
            part_records=args.max_part_records,
        )
        for i, result in zip(missing, answered):
            results[i] = result
        cache.put_many(((units[i], "summary_unit", results[i], "") for i in missing), replace=fresh)
    return results


def run(args: argparse.Namespace) -> dict:
    if args.dry_run:
        records, _ = read_memories(args.input_dir)
        return {"records": len(records), "by_kind": dict(Counter(row["kind"] for row in records))}
    budget = input_budget(args)
    print(f"codex_context_tokens={args.max_context_tokens}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.output_dir / "records.json"
    peer_path = args.output_dir / "peers.json"
    domain_path = args.output_dir / "domains.json"
    relation_path = args.output_dir / "peer_relations.json"
    task_path = args.output_dir / "classification_tasks.json"
    classification_path = args.output_dir / "classifications.json"
    stages = STAGES if args.stage == "all" else (args.stage,)
    previous = previous_version(args.previous_run)
    # Without a previous version there is nothing to keep, and the organization starts afresh too. It still reads the
    # model cache, so a build that failed resumes; only --from-scratch asks again.
    fresh = args.from_scratch or previous is None
    cache = LLMCache()
    runner = None

    def get_runner() -> LLMTasks:
        nonlocal runner
        runner = runner or LLMTasks(args)
        return runner

    try:
        if "prepare" in stages:
            records, peers = read_memories(args.input_dir)
            if secure_storage.file_exists(record_path) and load(record_path) != records:
                raise ValueError("Input snapshot changed; use a new output directory")
            save(record_path, records)
            save(peer_path, peers)
        else:
            records = load(record_path)
        by_id = {row["id"]: row for row in records}
        counts = tag_counts(records)
        if "domains" in stages:
            tags = domain_tags(counts)
            if not tags:
                raise ValueError("Extracted memories carry no tags; domains cannot be induced")
            if fresh:
                domains, mapping = induce_domains(tags, counts, get_runner())
            elif any(tag not in previous["domains"]["tags"] for tag in tags):
                domains, mapping = extend_domains(previous["domains"], tags, counts, get_runner())
            else:
                domains, mapping = previous["domains"]["domains"], previous["domains"]["tags"]
            save(domain_path, {"domains": domains, "tags": mapping})
        if "peers" in stages:
            tasks = [
                {
                    "stage": "peers",
                    "peer": peer,
                    "prompt": peer_prompt(
                        peer, numbered([prompt_record(row, include_sample_time=True) for row in rows])
                    ),
                }
                for peer, rows in peer_memories(records).items()
            ]
            results = get_runner().run(tasks, lambda payload, _: validate_peer(payload)) if tasks else []
            save(relation_path, {task["peer"]: relation for task, relation in zip(tasks, results)})
        if set(stages) & {"classify", "summarize"}:
            state = load(domain_path)
            domains, mapping = state["domains"], state["tags"]
        if "classify" in stages:
            if not secure_storage.file_exists(relation_path):
                raise ValueError("Run the peers stage before classify")
            relations = {peer: relation for peer, relation in load(relation_path).items() if relation}
            classifications, tasks = classify(
                records, by_id, domains, mapping, relations, args, budget, get_runner, cache, fresh
            )
            save(task_path, tasks)
            save(classification_path, classifications)
        if "summarize" in stages:
            classifications = validate_classification(
                {"items": load(classification_path)}, records, len(domains)
            )
            relations = load(relation_path)
            # Summaries see each memory's privacy level, and the output sources keep it and its mentions.
            labels = {item["id"]: item for item in classifications}
            by_id = {
                rid: {
                    **row,
                    "sensitivity": labels[rid]["sensitivity"],
                    "mentions": [peer for peer in labels[rid]["mentions"] if peer != row["peer"]],
                }
                for rid, row in by_id.items()
            }
            groups = summary_groups(classifications, by_id, domains)
            results = summarize(groups, by_id, args, budget, get_runner, cache, fresh)
            referenced_by_dim = defaultdict(set)
            for group, result in zip(groups, results):
                referenced_by_dim[group["dim"]].update(
                    sid for fact in result["facts"] for sid in fact["source_ids"]
                )
            facts, unused = [], []
            for group, result in zip(groups, results):
                labels = {"dim": group["dim"], "domain": group.get("domain")}
                if "peer" in group:
                    labels["peer"] = group["peer"]
                facts.extend(
                    {**labels, **fact, **source_statistics(fact["source_ids"], by_id)}
                    for fact in result["facts"]
                )
                unreferenced = sorted(set(group["source_ids"]) - referenced_by_dim[group["dim"]])
                if unreferenced:
                    unused.append({**labels, "source_ids": unreferenced})
            order = {domain["name"]: i for i, domain in enumerate(domains, 1)}
            facts.sort(key=lambda row: (row["dim"], order.get(row["domain"], 0), row["attr"], row["value"]))
            facts = fact_keys.assign(
                facts, by_id, previous["organized"] if previous else None, conclusions.review_candidates()
            )
            save(
                args.output_dir / "organized_memories.json",
                {
                    "format": PROFILE_FORMAT,
                    "domains": domains,
                    "facts": facts,
                    "unused": unused,
                    "unassigned_ids": [item["id"] for item in classifications if not item["fields"]],
                    "peers": {
                        peer: {**info, "relation": relations.get(peer, "")}
                        for peer, info in load(peer_path).items()
                    },
                    "sources": by_id,
                },
            )
        return {"stage": args.stage, "records": len(records), "output_dir": str(args.output_dir)}
    finally:
        if runner is not None:
            runner.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument(
        "--input-dir", type=Path, required=True, help="distill directory of a build-profile run"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, default=Path("settings.jsonc"))
    parser.add_argument("--llm-provider", choices=("api", "codex_exec"))
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        help="Input token budget; defaults to a share of the model's context window",
    )
    parser.add_argument("--token-encoding", default="o200k_base", help="tiktoken encoding used for budgeting")
    parser.add_argument("--tokenizer-file", type=Path, help="Use a local tokenizer.json instead of tiktoken")
    parser.add_argument("--max-records", type=int, default=50)
    parser.add_argument("--max-summary-groups", type=int, default=30)
    parser.add_argument(
        "--max-summary-records",
        type=int,
        default=300,
        help="Maximum unique source memories per initial summary request",
    )
    # Summarized whole, profile groups of up to 30 memories had about 80% of their memories cited and groups
    # of 100 or more had 64%. Cut into parts of 30, the large groups had 90%.
    parser.add_argument(
        "--max-part-records",
        type=int,
        default=30,
        help="Maximum memories per part when a large summary group is cut into time-ordered parts",
    )
    parser.add_argument(
        "--previous-run",
        type=Path,
        help="Run directory of the previous version, whose domains, classifications and summaries an update reuses "
        "and whose fact keys it carries over",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Induce the domains anew and ask every stage but the peer relations again; fact keys are still carried "
        "over from --previous-run",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Count extracted memories without model calls or writes"
    )
    args = parser.parse_args(argv)
    secure_storage.configure(args.config_path)
    for name in (
        "max_context_tokens",
        "max_records",
        "max_summary_groups",
        "max_summary_records",
        "max_part_records",
    ):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    try:
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
