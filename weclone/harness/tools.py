"""The reply model's tools: recall, search_chat, open_episode and hand_to_owner, and the plugins' tools.

Who is talking, what they may see and the time are bound to the tools of one reply, never taken from the arguments, so
the model cannot look up another contact. Everything returned has passed the visibility function, and what is hidden
reads the same as what does not exist: 没有相关记录.

Candidates are found by scanning, no index: keywords and names as substrings, ranked by how many of them hit. Items
blocks 4 and 5 already hold are left out.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta

from loguru import logger

from weclone.harness import knowledge
from weclone.harness.clock import iso, parse
from weclone.harness.context import Conversation
from weclone.harness.plugins import PluginTool, shown
from weclone.harness.prompt import dated, episode_text, excerpt, fact_line
from weclone.prompts import harness as text
from weclone.utils.config_models import HarnessToolsArgs

# A record of how things are right now stops being a candidate after this long.
CURRENT_STATE_DAYS = 14
# What goes first when the results run over the reply's budget: chat text, then other items, then profile facts.
DROP_ORDER = ("episode", "other", "fact")


@dataclass
class Item:
    key: str
    group: str  # fact (a profile fact) or other
    line: str
    hits: int
    rank: float  # support for facts, time for the rest; higher first
    records: tuple[str, ...] = ()
    is_record: bool = False
    episode: tuple[str, str] | None = None  # ("offline", episode key) or ("online", start time)


def terms(values) -> list[str]:
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))


def hit_count(content: str, query: list[str]) -> int:
    return sum(term in content for term in query)


def moment(value, zone, *, end: bool = False) -> str | None:
    """A date or a time the model wrote, as a stored time; a bare date ends at the end of its day."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        found = parse(value.strip(), zone)
    except ValueError:
        return None
    if end and len(value.strip()) <= 10:
        found += timedelta(days=1)
    return iso(found)


class Tools:
    def __init__(
        self,
        conversation: Conversation,
        args: HarnessToolsArgs,
        shown: set[str],
        budget: int,
        plugins: dict[str, PluginTool] | None = None,
    ):
        """`budget` is how many characters the results of this reply may take in all; `plugins` are the plugins'
        tools, by name."""
        self.conversation = conversation
        self.args = args
        self.shown = shown
        self.budget = budget
        self.plugins = plugins or {}
        self.specs = [*text.TOOLS, *(tool.spec for tool in self.plugins.values())]
        self.handles: dict[str, tuple[str, str]] = {}
        self.calls: list[dict] = []
        # What each call returned, as (key, text) items: kept for a replay's record, never stored with the run.
        self.returned: list[list[tuple[str, str]]] = []
        self.handoff: str | None = None

    def run(self, name: str, arguments: str) -> str:
        """Runs one call the model made and returns what goes back to it; the call is recorded with the keys it
        returned and how long it took."""
        started = time.monotonic()
        try:
            params = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            params = {}
        params = params if isinstance(params, dict) else {}
        handler = {
            "recall": self.recall,
            "search_chat": self.search_chat,
            "open_episode": self.open_episode,
            "hand_to_owner": self.hand_to_owner,
        }.get(name)
        if handler is None and name in self.plugins:
            handler = self.plugin(self.plugins[name])
        error = None
        try:
            sections: list[tuple[str, str, str]] = handler(params) if handler else []
        except Exception as exc:
            # Answered as finding nothing, so that the reply goes on.
            logger.exception(f"工具 {name} 出错")
            sections, error = [], f"{type(exc).__name__}: {exc}"
        result, kept = self.fit(sections)
        keys = [key for key, _ in kept if key]
        self.returned.append(kept)
        self.calls.append(
            {
                "name": name,
                "arguments": params,
                "keys": keys,
                "ms": round((time.monotonic() - started) * 1000),
                **({"error": error} if error else {}),
            }
        )
        return result

    def fit(self, sections: list[tuple[str, str, str]]) -> tuple[str, list[tuple[str, str]]]:
        """Sections (group, key, text) cut to the budget left: chat text goes first, then other items, then profile
        facts from the end. Returns the result and the (key, text) of the sections kept."""
        sections = list(sections)
        for group in DROP_ORDER:
            while sum(len(s[2]) + 1 for s in sections) > self.budget and any(s[0] == group for s in sections):
                last = max(i for i, s in enumerate(sections) if s[0] == group)
                sections.pop(last)
        if not sections:
            return text.NOTHING_FOUND, []
        result = "\n".join(s[2] for s in sections)
        self.budget -= len(result)
        return result, [(s[1], s[2]) for s in sections]

    def plugin(self, tool: PluginTool):
        """A plugin's tool, run for this conversation; what the contact may not see is left out."""

        def run(params: dict) -> list[tuple[str, str, str]]:
            return [
                ("other", "", line) for line in shown(tool.run(self.conversation, params), self.conversation)
            ]

        return run

    def handle(self, episode: tuple[str, str]) -> str:
        for name, found in self.handles.items():
            if found == episode:
                return name
        name = f"E{len(self.handles) + 1}"
        self.handles[name] = episode
        return name

    def candidates(
        self, query: list[str], start: str | None, end: str | None
    ) -> tuple[list[Item], list[Item]]:
        """Profile facts and other items the query hits, each list ranked and cut to its candidate limit."""
        conv, viewer, zone = self.conversation, self.conversation.contact_key, self.conversation.zone
        facts = [f for f in conv.facts if f.key not in self.shown and conv.visible(f)]
        profile, other = [], []
        for f in facts:
            line = fact_line(f, viewer, zone)
            hits = hit_count(line, query)
            if not hits:
                continue
            if f.dim in knowledge.PROFILE_DIMS or f.origin == "manual":
                profile.append(Item(f.key, "fact", line, hits, f.support, f.record_keys))
            elif in_range(f.last_at, start, end):
                other.append(Item(f.key, "other", line, hits, stamp(f.last_at), f.record_keys))
        stale = iso(parse(conv.now) - timedelta(days=CURRENT_STATE_DAYS))
        overruled = self.overruled()
        for row in self.records():
            if row["record_key"] in self.shown or row["record_key"] in overruled:
                continue
            if not in_range(row["sample_at"], start, end):
                continue
            if row["type"] == "current_state" and row["sample_at"] < stale:
                continue
            line = dated(row["content"], row["sample_at"], viewer, zone)
            hits = hit_count(line + " ".join(self.people(row)), query)
            if hits and conv.record_visible(row):
                episode = ("offline", row["episode_key"]) if row["contact_key"] == viewer else None
                other.append(
                    Item(row["record_key"], "other", line, hits, stamp(row["sample_at"]), (), True, episode)
                )
        for m in conv.memory:
            line = dated(m["value"], m["at"], viewer, zone)
            hits = hit_count(line, query)
            if hits and m["id"] not in self.shown and in_range(m["at"], start, end):
                other.append(Item(m["id"], "other", line, hits, stamp(m["at"])))
        for e in conv.summaries:
            line = dated(e["summary"], e["start_at"], viewer, zone)
            hits = hit_count(line, query)
            if hits and in_range(e["end_at"], start, end):
                other.append(
                    Item(
                        e["id"], "other", line, hits, stamp(e["start_at"]), episode=("online", e["start_at"])
                    )
                )
        profile.sort(key=lambda i: (-i.hits, -i.rank))
        other.sort(key=lambda i: (-i.hits, -i.rank))
        return profile[: self.args.candidate_profile_facts], other[: self.args.candidate_other]

    def records(self) -> list:
        if self.conversation.library is None:
            return []
        return self.conversation.library.query("SELECT * FROM records")

    def overruled(self) -> set[str]:
        """Records that would bring back what the owner rejected or rewrote: those behind such facts, but for the ones
        a fact the owner let stand cites too."""
        against, standing = set(), set()
        for f in self.conversation.facts:
            changed = f.status == "rejected" or f.rewritten
            (against if changed else standing).update(f.record_keys)
        return against - standing

    def expand(self, keywords: list[str]) -> list[str]:
        """Names of the people in the records behind the relation facts (dimension 6) the keywords hit, as records
        often name a person without the word the model searches by."""
        conv = self.conversation
        keys = {
            r
            for f in conv.facts
            if f.dim == 6 and conv.visible(f) and hit_count(f.attr + f.value, keywords)
            for r in f.record_keys
        }
        names = []
        for row in self.records():
            if row["record_key"] in keys:
                names += [name for name in self.people(row) if knowledge.SOMEONE not in name]
        return terms(names)

    def people(self, row) -> list[str]:
        """The people a record names, as its text names them to this contact."""
        return [knowledge.render(name, self.conversation.contact_key) for name in json.loads(row["people"])]

    def recall(self, params: dict) -> list[tuple[str, str, str]]:
        keywords, people = terms(params.get("keywords")), terms(params.get("people"))
        query = terms(keywords + people + self.expand(keywords))
        if not query:
            return []
        zone = self.conversation.zone
        start, end = moment(params.get("start"), zone), moment(params.get("end"), zone, end=True)
        profile, other = self.candidates(query, start, end)
        facts = profile[: self.args.recall_profile_facts]
        # A record goes when a fact citing it comes back too, or is in the prompt already: the fact says it, and its
        # place goes to the next one.
        in_prompt = {r for f in self.conversation.facts if f.key in self.shown for r in f.record_keys}
        cited = in_prompt | {r for item in facts for r in item.records}
        while True:
            chosen = []
            for item in other:
                if len(chosen) == self.args.recall_other:
                    break
                if not (item.is_record and item.key in cited):
                    chosen.append(item)
            more = {r for item in chosen for r in item.records} - cited
            if not more & {item.key for item in chosen if item.is_record}:
                break
            cited |= more
        found = sorted(facts + chosen, key=lambda i: -i.hits)
        sections = []
        for item in found:
            line = f"- {item.line}"
            if item.episode is not None:
                line += text.EPISODE_HANDLE.format(handle=self.handle(item.episode))
            sections.append((item.group, item.key, line))
        return sections

    def search_chat(self, params: dict) -> list[tuple[str, str, str]]:
        query = terms(params.get("keywords"))
        if not query:
            return []
        zone = self.conversation.zone
        start, end = moment(params.get("start"), zone), moment(params.get("end"), zone, end=True)
        found = []
        for episode in self.conversation.older():
            if (start and episode.end_at < start) or (end and episode.start_at >= end):
                continue
            quoted = episode_text(episode, zone)
            hits = hit_count(quoted, query)
            if hits:
                found.append((hits, episode.start_at, episode, quoted))
        # The most hits first, then the newest.
        found.sort(key=lambda f: (f[0], f[1]), reverse=True)
        found = found[: self.args.candidate_episodes][: self.args.search_chat_episodes]
        # A long episode is quoted around its hits, so that it fits its share of what the results may take.
        share = (self.budget - len(found)) // max(1, len(found))
        return [("episode", e.key, excerpt(e, zone, query, share)) for _, _, e, _ in found]

    def open_episode(self, params: dict) -> list[tuple[str, str, str]]:
        name = params.get("handle")
        # As written in the results, [片段 E1], or as the handle alone.
        words = name.strip(" []").split() if isinstance(name, str) else []
        found = self.handles.get(words[-1]) if words else None
        if found is None:
            return []
        kind, key = found
        for episode in self.conversation.episodes():
            if (kind == "offline" and not episode.online and episode.key == key) or (
                kind == "online" and episode.online and episode.start_at == key
            ):
                return [
                    ("episode", episode.key, excerpt(episode, self.conversation.zone, [], self.budget - 1))
                ]
        return []

    def hand_to_owner(self, params: dict) -> list[tuple[str, str, str]]:
        reason = params.get("reason")
        self.handoff = reason.strip() if isinstance(reason, str) and reason.strip() else ""
        return [("", "", text.HANDED_TO_OWNER)]


def in_range(at: str | None, start: str | None, end: str | None) -> bool:
    if at is None:
        return start is None and end is None
    return (start is None or at >= start) and (end is None or at < end)


def stamp(at: str | None) -> float:
    return datetime.fromisoformat(at).timestamp() if at else 0.0
