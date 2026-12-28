"""The replay set: the owner's chats after a cutoff, as one self-contained file, with the points the clone answers.

The chats are read from the sources the cutoff run read, prepared as the chat snapshot prepares them (text messages
only, one sender's burst merged into one message), but every one is kept, short chats too: the clone would have seen
them all. Times are stored in UTC, read in the owner's time zone.

A point is one utterance of the contact (their messages in a row, each within the episode gap of the one before)
that the owner answered before the contact spoke again; the answer is the owner's next utterance. An utterance the
owner never answered, or one the owner opened with, is no point.

Points are drawn into sets, each by a rule worked out from this person's data:

- labelled: LABELLED points at random, labelled by a model before any run (WC-exp) with whether the reply needs to
  know something about the owner;
- comparison: COMPARISON of the labelled points, contact by contact up to an equal quota, with those that need the
  owner's information oversampled; each carries a weight that restores, within its contact, the share of the two
  kinds among the labelled points;
- continuous: every point of the days in a row from the cutoff, up to the day that brings the count to CONTINUOUS.
"""

import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import date, datetime, timedelta, tzinfo
from pathlib import Path

import pandas as pd

from weclone.data import sources
from weclone.data.agent import chat_snapshot
from weclone.data.agent.chat_snapshot import MANIFEST_NAME, SESSION_GAP_SECONDS
from weclone.harness.clock import iso, parse, utc
from weclone.utils import secure_storage

FORMAT = 1
# The cutoff leaves at least this share of the contacts' utterances after it: enough points and contacts to test on,
# while the profile still has most of the chats.
HELD_OUT_SHARE = 0.15
LABELLED = 1000
COMPARISON = 200
CONTINUOUS = 200
# The most of a contact's comparison quota that goes to points needing the owner's information. They are about a
# sixth of all points; tool use is compared between the two kinds, and equal halves measure both as well.
NEEDS_INFO_SHARE = 0.5
SETS = ("comparison", "continuous", "labelled", "all")


class ReplaySetError(ValueError):
    pass


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:16]


def read_messages(found: list[dict], zone: tzinfo, since: datetime | None = None) -> dict[str, list[dict]]:
    """Each contact's text messages from `since` (a time of the owner's zone) on, in order, as {"side", "text",
    "at"}, by contact key."""
    secure_storage.ensure_unlocked()
    result = {}
    for key, chat in chat_snapshot.read_chats(found).items():
        tables = chat["rows"]
        if since is not None:
            tables = [rows[pd.to_datetime(rows["CreateTime"]) >= pd.Timestamp(since)] for rows in tables]
        messages = [
            message
            for session in chat_snapshot.sessions(chat_snapshot.merge_folders(tables))
            for message in session
        ]
        if messages:
            result[key] = [
                {
                    "side": "owner" if m["role"] == "assistant" else "contact",
                    "text": m["content"],
                    "at": iso(utc(datetime.fromisoformat(m["time"]), zone)),
                }
                for m in messages
            ]
    return result


def utterances(messages: list[dict]) -> list[list[int]]:
    """The positions of one contact's messages, in utterances: one side's messages in a row, each within the episode
    gap of the one before."""
    result: list[list[int]] = []
    for i, message in enumerate(messages):
        if (
            result
            and messages[result[-1][-1]]["side"] == message["side"]
            and (parse(message["at"]) - parse(messages[result[-1][-1]]["at"])).total_seconds()
            <= SESSION_GAP_SECONDS
        ):
            result[-1].append(i)
        else:
            result.append([i])
    return result


def suggest_cutoff(
    found: list[dict], zone: tzinfo, share: float = HELD_OUT_SHARE
) -> tuple[date, dict] | None:
    """The latest day whose start leaves at least `share` of the contacts' utterances after it, with what it leaves;
    None without chats."""
    by_contact = read_messages(found, zone)
    starts = sorted(
        parse(messages[u[0]]["at"])
        for messages in by_contact.values()
        for u in utterances(messages)
        if messages[u[0]]["side"] == "contact"
    )
    if not starts:
        return None
    day = starts[len(starts) - math.ceil(share * len(starts))].astimezone(zone).date()
    since = datetime.combine(day, datetime.min.time())
    after = timeline({k: [m for m in v if parse(m["at"]) >= utc(since, zone)] for k, v in by_contact.items()})
    found_points = points(after)
    return day, {
        "contact_utterances": len(starts),
        "held_out": sum(start >= utc(since, zone) for start in starts),
        "points": len(found_points),
        "contacts_with_points": len({p["contact"] for p in found_points}),
    }


def timeline(by_contact: dict[str, list[dict]]) -> list[dict]:
    """All contacts' messages in one list in time order, each with its contact; one contact's keep their order."""
    rows = [
        {"contact": key, **message, "_order": i}
        for key, messages in by_contact.items()
        for i, message in enumerate(messages)
    ]
    rows.sort(key=lambda m: (m["at"], m["contact"], m["_order"]))
    return [{k: v for k, v in m.items() if k != "_order"} for m in rows]


def points(messages: list[dict]) -> list[dict]:
    """The points of a timeline, in time order: the contact's utterance (`ask`) and the owner's answer (`reply`), as
    positions in the timeline."""
    positions: dict[str, list[int]] = defaultdict(list)
    for i, message in enumerate(messages):
        positions[message["contact"]].append(i)
    found, taken = [], set()
    for contact, where in positions.items():
        own = [messages[i] for i in where]
        turns = utterances(own)
        for ask, answer in zip(turns, turns[1:]):
            if own[ask[0]]["side"] != "contact" or own[answer[0]]["side"] != "owner":
                continue
            first = own[ask[0]]
            # Named by its first message, numbered after it in the rare case two start alike.
            point_id, number = digest(contact, first["at"], first["text"]), 0
            while point_id in taken:
                number += 1
                point_id = digest(contact, first["at"], first["text"], number)
            taken.add(point_id)
            found.append(
                {
                    "id": point_id,
                    "contact": contact,
                    "at": own[ask[-1]]["at"],
                    "ask": [where[i] for i in ask],
                    "reply": [where[i] for i in answer],
                }
            )
    found.sort(key=lambda p: p["ask"][-1])
    return found


def continuous(found: list[dict], cutoff: date, zone: tzinfo, size: int = CONTINUOUS) -> list[str]:
    """Every point of the days in a row from the cutoff's, up to the day that brings the count to `size`."""
    by_day: dict[date, int] = defaultdict(int)
    for point in found:
        by_day[parse(point["at"]).astimezone(zone).date()] += 1
    day, count = cutoff, 0
    last = max(by_day, default=cutoff)
    while count < size and day <= last:
        count += by_day.get(day, 0)
        day += timedelta(days=1)
    return [p["id"] for p in found if parse(p["at"]).astimezone(zone).date() < day]


def build(run: Path, zone: tzinfo, seed: int = 0) -> dict:
    """The replay set of a run built up to a cutoff: the chats from the cutoff on, their points, and the points to
    label and of the continuous set. The comparison set is drawn once the points are labelled (draw_comparison)."""
    manifest_path = Path(run) / "people" / MANIFEST_NAME
    if not secure_storage.file_exists(manifest_path):
        raise ReplaySetError("这个 run 没有聊天快照（people/manifest.json）")
    manifest = secure_storage.read_json(manifest_path)
    if not manifest.get("cutoff"):
        raise ReplaySetError("这个 run 不是按截止日构建的，请用 build-profile --cutoff 重新构建")
    cutoff = datetime.fromisoformat(manifest["cutoff"])
    known = {source["id"]: source for source in sources.list_sources()}
    missing = [source for source in manifest.get("sources", []) if source not in known]
    if missing:
        raise ReplaySetError("这个 run 读过的聊天来源已经不在了，没法取截止日之后的聊天")
    found = [known[source] for source in manifest.get("sources", [])]
    messages = timeline(read_messages(found, zone, cutoff))
    found_points = points(messages)
    rng = random.Random(seed)
    labelled = set(rng.sample([p["id"] for p in found_points], min(LABELLED, len(found_points))))
    return {
        "format": FORMAT,
        "cutoff": manifest["cutoff"],
        "cutoff_at": iso(utc(cutoff, zone)),
        "zone": str(zone),
        "run": str(Path(run).resolve()),
        "sources": [source["id"] for source in found],
        "seed": seed,
        "messages": messages,
        "points": found_points,
        "labelled": [p["id"] for p in found_points if p["id"] in labelled],
        "continuous": continuous(found_points, cutoff.date(), zone),
        # {point id: {"needs_owner_info": bool}}, written by the labelling.
        "labels": {},
        # [{"id", "weight"}], drawn from the labels.
        "comparison": [],
    }


def quotas(available: dict[str, int], total: int, rng: random.Random) -> dict[str, int]:
    """An equal share of `total` for each contact, as much of it as the contact has; what some cannot fill goes to
    the others alike. Contacts left one short of the level are picked at random."""
    total = min(total, sum(available.values()))
    level, top = 0, max(available.values(), default=0)
    while level < top and sum(min(n, level + 1) for n in available.values()) <= total:
        level += 1
    shares = {contact: min(n, level) for contact, n in available.items()}
    more = sorted(c for c, n in available.items() if n > level)
    for contact in rng.sample(more, total - sum(shares.values())):
        shares[contact] += 1
    return shares


def draw_comparison(replay_set: dict, size: int = COMPARISON) -> list[dict]:
    """The comparison set from the labelled points, with weights; written into the set."""
    labels = replay_set["labels"]
    by_contact: dict[str, dict[bool, list[str]]] = defaultdict(lambda: {True: [], False: []})
    contact_of = {p["id"]: p["contact"] for p in replay_set["points"]}
    for point_id in replay_set["labelled"]:
        if point_id in labels:
            by_contact[contact_of[point_id]][bool(labels[point_id]["needs_owner_info"])].append(point_id)
    if not by_contact:
        raise ReplaySetError("回放集还没有标注")
    rng = random.Random(replay_set["seed"])
    shares = quotas({c: len(k[True]) + len(k[False]) for c, k in sorted(by_contact.items())}, size, rng)
    chosen = []
    for contact, quota in shares.items():
        kinds = by_contact[contact]
        needs = min(len(kinds[True]), round(quota * NEEDS_INFO_SHARE))
        rest = min(len(kinds[False]), quota - needs)
        needs = min(len(kinds[True]), quota - rest)
        counts = {True: needs, False: rest}
        labelled = len(kinds[True]) + len(kinds[False])
        for kind, count in counts.items():
            if not count:
                continue
            # The kind's share among the contact's labelled points over its share in the sample.
            weight = (len(kinds[kind]) / labelled) / (count / quota)
            chosen += [{"id": i, "weight": round(weight, 6)} for i in rng.sample(kinds[kind], count)]
    order = {p["id"]: i for i, p in enumerate(replay_set["points"])}
    chosen.sort(key=lambda c: order[c["id"]])
    replay_set["comparison"] = chosen
    return chosen


def chosen(replay_set: dict, name: str) -> list[str]:
    """The ids of a set's points, in time order."""
    if name == "comparison":
        if not replay_set["comparison"]:
            raise ReplaySetError("回放集还没有对比集：先给点标注，再抽对比集")
        return [c["id"] for c in replay_set["comparison"]]
    if name == "all":
        return [p["id"] for p in replay_set["points"]]
    if name not in SETS:
        raise ReplaySetError(f"没有这个点集：{name}")
    return list(replay_set[name])


def save(path: Path, replay_set: dict) -> Path:
    """The file written, whose name has a suffix more in encrypted mode."""
    return secure_storage.write_json(Path(path), replay_set)


def load(path: Path) -> dict:
    replay_set = secure_storage.read_json(Path(path))
    if replay_set.get("format") != FORMAT:
        raise ReplaySetError("回放集的格式和这个版本的 WeClone 不一致，请重新生成")
    return replay_set


def file_digest(path: Path) -> str:
    return hashlib.sha256(secure_storage.read_bytes(Path(path))).hexdigest()
