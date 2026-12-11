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


def read_chats(found: list[dict]) -> dict[str, dict]:
    """The remark and text messages of each contact of these sources, keyed by contact key: a table per chat folder,
    in the order of the sources and of the folders' names."""
    chats: dict[str, dict] = {}
    for source in found:
        for folder in sources.chat_folders(sources.SOURCES_DIR / source["id"]):
            rows = chat_csv.read_chat(folder)
            # Resolved over the whole folder: a chunk with only B's messages would fall back to the folder name.
            talker = chat_csv.find_partner_talker(folder.name, rows)
            partner = chat_csv.load_users_data(folder).get(talker)
            remark = str(partner.get("remark", "")).strip() if isinstance(partner, dict) else ""
            rows = rows[
                rows["type_name"].astype(str).str.lower().isin(chat_csv.TEXT_TYPES)
                & (rows["msg"].str.strip() != "")
            ]
            if "is_forward" in rows.columns:
                rows = rows[~((rows["is_sender"] == 1) & (rows["is_forward"]))]
            chat = chats.setdefault(contact_key(source["type"], talker), {"chat_with": "", "rows": []})
            chat["chat_with"] = chat["chat_with"] or remark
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


def sessions(rows: pd.DataFrame) -> list[list[dict]]:
    """Messages in time order, cut where the chat went quiet, with each sender's bursts merged."""
    rows = rows.assign(CreateTime=pd.to_datetime(rows["CreateTime"])).sort_values("CreateTime", kind="stable")
    result: list[list[dict]] = []
    previous = None
    for row in rows.itertuples(index=False):
        gap = (row.CreateTime - previous.CreateTime).total_seconds() if previous is not None else None
        if gap is None or gap > SESSION_GAP_SECONDS:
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


def contact_sessions(found: list[dict]) -> dict[str, tuple[str, list[list[dict]], int]]:
    """Each contact's remark, its sessions long enough to keep, and how many short ones were left out, by contact
    key, read from these sources. Contacts with nothing kept are left out."""
    secure_storage.ensure_unlocked()
    contacts: dict[str, tuple[str, list[list[dict]], int]] = {}
    for key, chat in read_chats(found).items():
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


def build_snapshot(output_dir: Path, *, registry_path: Path | str = DEFAULT_REGISTRY_PATH) -> dict:
    """Write one P{n}.json per contact (its sessions in time order) and a manifest into output_dir, from every
    source."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Snapshot directory is not empty: {output_dir}")
    found = sources.list_sources()
    contacts = contact_sessions(found)
    # New contacts are numbered in the order they first appear.
    ids = assign_contact_ids(
        sorted(contacts, key=lambda key: (contacts[key][1][0][0]["time"], key)), registry_path
    )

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
        "contacts": summary,
    }
    secure_storage.write_json(output_dir / MANIFEST_NAME, manifest)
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
    args = parser.parse_args(argv)
    secure_storage.configure(args.config_path)
    build_snapshot(args.output_dir, registry_path=args.contacts)


if __name__ == "__main__":
    main()
