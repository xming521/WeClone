"""build-profile's chat snapshot: the text messages of every source's chats, grouped by contact and cut into sessions.

Profile and event extraction and style read this instead of the SFT dataset. Nothing is dropped for the training
format or for privacy: facts are kept and get a privacy level later, and disclosure happens at export and runtime.
Non-text messages are skipped.

A contact is keyed by its source's type and account (contacts.contact_key), so its chats in several sources are one
contact, whose messages are read once (merge_folders). A session is keyed by its contact and its first message, so it
keeps its key whatever else is read with it.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from weclone.data import chat_csv, sources
from weclone.data.agent.contacts import DEFAULT_REGISTRY_PATH, assign_contact_ids, contact_key
from weclone.utils import secure_storage
from weclone.utils.log import logger

MERGE_SECONDS = 120  # one sender's messages this close together become one message, joined by newlines
SESSION_GAP_SECONDS = 600  # a longer silence starts a new session
MIN_SESSION_CHARS = 10  # shorter sessions (non-space characters) are left out to save extraction calls
MANIFEST_NAME = "manifest.json"


def read_chats(found: list[dict], cutoff: datetime | None = None) -> dict[str, dict]:
    """The remark, the relation the owner wrote in users.json, the text messages and the messages of every type of
    each contact of these sources, keyed by contact key: a table per chat folder, in the order of the sources and of
    the folders' names. With a cutoff, only messages before it."""
    chats: dict[str, dict] = {}
    for source in found:
        for folder in sources.chat_folders(sources.SOURCES_DIR / source["id"]):
            rows = chat_csv.read_chat(folder)
            rows = rows.assign(msg=rows["msg"].fillna("").astype(str))
            # Resolved over the whole folder, before any cutoff: a chunk with only B's messages would fall back to the
            # folder name, and the contact would get another key.
            talker = chat_csv.find_partner_talker(folder.name, rows)
            if cutoff is not None:
                rows = rows[pd.to_datetime(rows["CreateTime"]) < pd.Timestamp(cutoff)]
            users = chat_csv.load_users_data(folder)
            partner = users.get(talker)
            remark = str(partner.get("remark", "")).strip() if isinstance(partner, dict) else ""
            relation = users.get("relation")
            relation = relation.strip() if isinstance(relation, str) else ""
            chat = chats.setdefault(
                contact_key(source["type"], talker),
                {"chat_with": "", "relation": "", "rows": [], "all_rows": []},
            )
            chat["all_rows"].append(rows)
            rows = rows[
                rows["type_name"].astype(str).str.lower().isin(chat_csv.TEXT_TYPES)
                & (rows["msg"].str.strip() != "")
            ]
            if "is_forward" in rows.columns:
                rows = rows[~((rows["is_sender"] == 1) & (rows["is_forward"]))]
            chat["chat_with"] = chat["chat_with"] or remark
            chat["relation"] = chat["relation"] or relation
            chat["rows"].append(rows)
    return chats


def merge_folders(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """One contact's messages from its chat folders, each message once. A message of a folder with the same sender
    and text, in the same minute, as one of an earlier folder is that one's copy and goes: a WhatsApp export and a
    backup of one chat differ in seconds. Each message is the copy of at most one message of each earlier folder, so
    two alike in one minute stay two, and one that three folders have is kept once. A folder's own messages are never
    taken for copies of each other."""
    seen: list[Counter] = []
    kept = []
    for rows in tables:
        keys = list(
            zip(
                rows["is_sender"].astype(int),
                rows["msg"],
                pd.to_datetime(rows["CreateTime"]).dt.floor("min"),
            )
        )
        paired = [Counter() for _ in seen]
        keep = []
        for key in keys:
            copy = False
            for earlier, used in zip(seen, paired):
                if used[key] < earlier[key]:
                    used[key] += 1
                    copy = True
            keep.append(not copy)
        seen.append(Counter(keys))
        kept.append(rows[np.array(keep, dtype=bool)])
    return pd.concat(kept, ignore_index=True)


def session_starts(times: list[datetime]) -> list[bool]:
    """For messages in time order, whether each starts a session: the first one, and any after a silence longer than
    SESSION_GAP_SECONDS. The clone's runtime cuts its own chats with it too."""
    return [i == 0 or (t - times[i - 1]).total_seconds() > SESSION_GAP_SECONDS for i, t in enumerate(times)]


def sessions(rows: pd.DataFrame) -> list[list[dict]]:
    """Messages in time order, cut where the chat went quiet, with each sender's bursts merged."""
    rows = rows.assign(CreateTime=pd.to_datetime(rows["CreateTime"])).sort_values("CreateTime", kind="stable")
    starts = session_starts([t.to_pydatetime() for t in rows["CreateTime"]])
    result: list[list[dict]] = []
    previous = None
    for row, start in zip(rows.itertuples(index=False), starts):
        gap = (row.CreateTime - previous.CreateTime).total_seconds() if previous is not None else None
        if start:
            result.append([])
        messages = result[-1]
        role = "assistant" if int(row.is_sender) == 1 else "user"
        # A merged message carries the time of its last part.
        if (
            messages
            and messages[-1]["role"] == role
            and row.talker == previous.talker
            and gap <= MERGE_SECONDS
        ):
            messages[-1]["content"] += "\n" + row.msg
            messages[-1]["time"] = row.CreateTime.isoformat()
        else:
            messages.append({"role": role, "content": row.msg, "time": row.CreateTime.isoformat()})
        previous = row
    return result


def contact_sessions(
    found: list[dict], chats: dict[str, dict] | None = None
) -> dict[str, tuple[str, list[list[dict]], int]]:
    """Each contact's remark, its sessions long enough to keep, and how many short ones were left out, by contact
    key, read from these sources unless `chats` (read_chats) are given. Contacts with nothing kept are left out."""
    secure_storage.ensure_unlocked()
    contacts: dict[str, tuple[str, list[list[dict]], int]] = {}
    for key, chat in (read_chats(found) if chats is None else chats).items():
        found_sessions = sessions(merge_folders(chat["rows"]))
        kept = [
            s
            for s in found_sessions
            if sum(len("".join(m["content"].split())) for m in s) >= MIN_SESSION_CHARS
        ]
        if kept:
            contacts[key] = (chat["chat_with"], kept, len(found_sessions) - len(kept))
    return contacts


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def session_key(contact: str, session: list[dict]) -> str:
    """A session's key: its contact's and its first message's, as merged."""
    first = session[0]
    return _digest(contact, first["time"], first["content"])


def session_items(
    contact: str, kept: list[list[dict]], chat_with: str, chat_with_id: str | None
) -> list[dict]:
    """A contact's sessions as the items of its snapshot file. Two sessions of one contact that start with the same
    message at the same time take a number after it, in their order, so each key names one session."""
    items, taken = [], set()
    for session in kept:
        key, number = session_key(contact, session), 0
        while key in taken:
            number += 1
            key = _digest(contact, session[0]["time"], session[0]["content"], number)
        taken.add(key)
        items.append(
            {
                "id": key,
                "time": session[-1]["time"],
                "chat_with": chat_with,
                "chat_with_id": chat_with_id,
                "messages": session,
            }
        )
    return items


def contact_ids(contacts, registry_path=DEFAULT_REGISTRY_PATH, *, preview=False):
    """Use the same identifiers in a trial and its build, without registering a preview's contacts."""
    return assign_contact_ids(
        sorted(contacts, key=lambda key: (contacts[key][1][0][0]["time"], key)),
        registry_path,
        preview=preview,
    )


def build_snapshot(
    output_dir: Path,
    *,
    registry_path: Path | str = DEFAULT_REGISTRY_PATH,
    cutoff: datetime | None = None,
    rhythm_path: Path | None = None,
) -> dict:
    """Write one P{n}.json per contact (its sessions in time order) and a manifest into output_dir, from every
    source, with only the messages before `cutoff` when given. With `rhythm_path`, the interaction rhythm of the same
    messages goes there."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Snapshot directory is not empty: {output_dir}")
    found = sources.list_sources()
    secure_storage.ensure_unlocked()
    chats = read_chats(found, cutoff)
    contacts = contact_sessions(found, chats)
    # New contacts are numbered in the order they first appear.
    ids = contact_ids(contacts, registry_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for key in sorted(contacts, key=lambda key: int(ids[key][1:])):
        chat_with, kept, skipped = contacts[key]
        items = session_items(key, kept, chat_with, ids[key])
        secure_storage.write_json(output_dir / f"{ids[key]}.json", items, indent=4)
        summary.append(
            {
                "chat_with_id": ids[key],
                "chat_with": chat_with,
                "relation": chats[key]["relation"],
                "sessions": len(items),
                "messages": sum(len(session) for session in kept),
                "skipped_short_sessions": skipped,
            }
        )
    manifest = {
        "sources": [source["id"] for source in found],
        "merge_seconds": MERGE_SECONDS,
        "session_gap_seconds": SESSION_GAP_SECONDS,
        "min_session_chars": MIN_SESSION_CHARS,
        "cutoff": cutoff.isoformat() if cutoff is not None else None,
        "contacts": summary,
    }
    secure_storage.write_json(output_dir / MANIFEST_NAME, manifest)
    if rhythm_path is not None:
        from weclone.data.agent import interaction_rhythm

        rhythm = interaction_rhythm.compute(
            {
                key: interaction_rhythm.chat_messages(merge_folders(chat["all_rows"]))
                for key, chat in chats.items()
            }
        )
        secure_storage.write_json(rhythm_path, {**rhythm, "cutoff": manifest["cutoff"]})
    logger.info(
        "Chat snapshot: {counts[contacts]} contacts, {counts[sessions]} sessions ({counts[skipped]} short ones "
        "skipped), {counts[messages]} messages, saved to {output_dir}",
        output_dir=output_dir,
        counts={
            "contacts": len(summary),
            "sessions": sum(c["sessions"] for c in summary),
            "skipped": sum(c["skipped_short_sessions"] for c in summary),
            "messages": sum(c["messages"] for c in summary),
        },
    )
    return manifest


def run_sources(run: Path | None) -> set[str]:
    """The ids of the sources a run's snapshot read; none for a run whose snapshot cannot be read."""
    if run is None:
        return set()
    try:
        return set(secure_storage.read_json(run / "people" / MANIFEST_NAME).get("sources", []))
    except (OSError, ValueError, AttributeError, secure_storage.SecurityError):
        return set()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the chat snapshot that profile extraction reads.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-path", type=Path, default=Path("settings.jsonc"))
    parser.add_argument("--contacts", type=Path, default=DEFAULT_REGISTRY_PATH, help="Contact id registry")
    parser.add_argument("--cutoff", type=datetime.fromisoformat, help="Keep only messages before this time")
    args = parser.parse_args(argv)
    secure_storage.configure(args.config_path)
    build_snapshot(args.output_dir, registry_path=args.contacts, cutoff=args.cutoff)


if __name__ == "__main__":
    main()
