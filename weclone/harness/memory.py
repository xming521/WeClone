"""Online memory: the chats since the clone went online, cut into episodes at the nightly tidy-up, with a summary of
each and what to remember about the contact (chat_episodes, memory_facts).

Only the contact's own news, the relationship and what either side promised are kept. What the clone said about the
owner stays in the raw chat and never becomes a memory, so that nothing it made up turns into a fact. A memory is
used only in chats with its contact, once its episode has left the recent raw chat (see context.load).

Extraction is a job (memory_jobs): one per contact and tidy-up, over all of the contact's episodes waiting for it.
"""

import json
import sqlite3
from dataclasses import dataclass
from datetime import tzinfo

from weclone.core.inference.llm_client import INCOMPLETE, LLMRequest, LLMResponse
from weclone.data.agent.visibility import LEVELS
from weclone.harness import history
from weclone.harness.clock import parse
from weclone.harness.db import dumps, new_id
from weclone.prompts import harness as text
from weclone.prompts.people import CONTACT, from_first_person

KINDS = ("user", "relationship", "commitment")
EXTRACT = "extract_episodes"
ACTIVE_JOBS = ("pending", "running")


def cut(
    db: sqlite3.Connection, user_id: str, character_id: str, messages: list[dict], now: str, *, extract: bool
) -> None:
    """Stores the episodes of `messages` (said, in order, all since the pair's last tidy-up), waiting for extraction,
    or skipped when it is off. An episode already stored stays as it is, so a tidy-up done again cuts nothing twice."""
    for episode in history.online(messages):
        db.execute(
            "INSERT OR IGNORE INTO chat_episodes (id, user_id, character_id, start_at, end_at, summary_status, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                new_id(),
                user_id,
                character_id,
                episode.start_at,
                episode.end_at,
                "pending" if extract else "skipped",
                now,
                now,
            ),
        )


def queue(db: sqlite3.Connection, user_id: str, character_id: str, now: str) -> str | None:
    """A job for the pair's episodes waiting for extraction and in no job yet; None when there are none."""
    episodes = [
        row["id"]
        for row in db.execute(
            "SELECT id FROM chat_episodes WHERE user_id=? AND character_id=? AND summary_status='pending' "
            "AND deleted_at IS NULL AND id NOT IN (SELECT e.value FROM memory_jobs j, json_each(j.payload, "
            "'$.episodes') e WHERE j.user_id=? AND j.character_id=? AND j.status IN (?, ?)) ORDER BY start_at",
            (user_id, character_id, user_id, character_id, *ACTIVE_JOBS),
        )
    ]
    if not episodes:
        return None
    job_id = new_id()
    db.execute(
        "INSERT INTO memory_jobs (id, job_type, user_id, character_id, payload, status, run_after, created_at, "
        "updated_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
        (job_id, EXTRACT, user_id, character_id, dumps({"episodes": episodes}), now, now, now),
    )
    return job_id


@dataclass
class Extraction:
    """A job's request, and what its numbers stand for: episodes and messages, from 1 in the order shown."""

    job: dict
    request: LLMRequest
    episodes: list[dict]
    messages: list[dict]
    # The numbers of each episode's messages.
    numbers: list[range]


def local(moment: str, zone: tzinfo, pattern: str) -> str:
    return parse(moment).astimezone(zone).strftime(pattern)


def start(db: sqlite3.Connection, job: dict, zone: tzinfo, now: str) -> Extraction | None:
    """Marks the job running, one more attempt, and writes its request; None when it is no longer waiting."""
    if not db.execute(
        "UPDATE memory_jobs SET status='running', attempts=attempts+1, updated_at=? WHERE id=? AND status='pending'",
        (now, job["id"]),
    ).rowcount:
        return None
    ids = json.loads(job["payload"])["episodes"]
    rows = {
        row["id"]: dict(row)
        for row in db.execute(f"SELECT * FROM chat_episodes WHERE id IN ({','.join('?' * len(ids))})", ids)
    }
    episodes = [rows[i] for i in ids if i in rows]
    said = history.said_messages(db, job["user_id"], job["character_id"])
    blocks, numbered, numbers = [], [], []
    for number, episode in enumerate(episodes, 1):
        first = len(numbered) + 1
        day = local(episode["start_at"], zone, "%Y-%m-%d")
        lines = [
            text.EXTRACTION_EPISODE.format(
                number=number, start=local(episode["start_at"], zone, "%Y-%m-%d %H:%M")
            )
        ]
        for message in said:
            if not episode["start_at"] <= history.said_at(message) <= episode["end_at"]:
                continue
            numbered.append(message)
            moment = history.said_at(message)
            time = local(
                moment, zone, "%H:%M" if local(moment, zone, "%Y-%m-%d") == day else "%Y-%m-%d %H:%M"
            )
            lines.append(
                text.EXTRACTION_LINE.format(
                    number=len(numbered),
                    time=time,
                    speaker=text.EXTRACTION_SPEAKERS[
                        "contact" if message["author"] == "contact" else "owner"
                    ],
                    text=message["content"],
                )
            )
        blocks.append("\n".join(lines))
        numbers.append(range(first, len(numbered) + 1))
    request = LLMRequest.from_prompt(
        "\n\n".join([text.EXTRACTION_RULES, *blocks]),
        max_tokens=None,
        json_mode=True,
        metadata={"task": "online_memory", "version": text.EXTRACTION_VERSION, "job_id": job["id"]},
    )
    return Extraction(job, request, episodes, numbered, numbers)


def read(extraction: Extraction, response: LLMResponse) -> list[dict]:
    """The answer's episodes, in the order of the request, each with its summary and items. ValueError when the
    answer is cut off or not of the form asked for."""
    if not response.ok or response.finish_reason in INCOMPLETE:
        raise ValueError(response.error or "Failed or truncated answer")
    answer = response.parsed_json
    found = answer.get("episodes") if isinstance(answer, dict) else None
    if not isinstance(found, list):
        raise ValueError("Expected an episodes array")
    numbers = [e.get("id") if isinstance(e, dict) else None for e in found]
    if sorted(n for n in numbers if type(n) is int) != list(range(1, len(extraction.episodes) + 1)) or len(
        numbers
    ) != len(extraction.episodes):
        raise ValueError("Every episode once")
    by_number = dict(zip(numbers, found))
    result = []
    for number in range(1, len(extraction.episodes) + 1):
        episode = by_number[number]
        if not isinstance(episode.get("summary"), str) or not episode["summary"].strip():
            raise ValueError(f"Episode {number} has no summary")
        items = episode.get("items")
        if not isinstance(items, list) or any(
            not isinstance(item, dict)
            or item.get("type") not in KINDS
            or item.get("sensitivity") not in LEVELS
            or not isinstance(item.get("value"), str)
            or not item["value"].strip()
            for item in items
        ):
            raise ValueError(f"Episode {number} has a bad item")
        result.append(episode)
    return result


def as_contact(value: str) -> str:
    """The contact as the prompt calls them: memory is only ever shown in chats with them."""
    return value.strip().replace(CONTACT, text.SPEAKERS["contact"])


def store(db: sqlite3.Connection, extraction: Extraction, episodes: list[dict], now: str) -> int:
    """Writes the summaries and memories of a job that went through, and returns how many memories it found. A memory
    points at the message its number names when that is one of its own episode, and keeps the message as its
    evidence."""
    job = extraction.job
    count = 0
    for row, numbers, episode in zip(extraction.episodes, extraction.numbers, episodes):
        db.execute(
            "UPDATE chat_episodes SET summary=?, summary_status='ready', updated_at=? WHERE id=?",
            (as_contact(episode["summary"]), now, row["id"]),
        )
        for item in episode["items"]:
            number = item.get("msg")
            message = extraction.messages[number - 1] if type(number) is int and number in numbers else None
            db.execute(
                "INSERT INTO memory_facts (id, user_id, character_id, subject_type, value, sensitivity, "
                "source_episode_id, source_message_id, evidence, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (
                    new_id(),
                    job["user_id"],
                    job["character_id"],
                    item["type"],
                    as_contact(item["value"]),
                    item["sensitivity"],
                    row["id"],
                    message["id"] if message else None,
                    message["content"] if message else None,
                    now,
                    now,
                ),
            )
            count += 1
    db.execute(
        "UPDATE memory_jobs SET status='succeeded', result=?, error_code=NULL, error_message=NULL, updated_at=?, "
        "completed_at=? WHERE id=?",
        (dumps({"memories": count}), now, now, job["id"]),
    )
    return count


def fail(db: sqlite3.Connection, job: dict, error: str, now: str, retry_at: str) -> None:
    """A failed attempt: the job waits for `retry_at`, or after its last attempt fails with its episodes."""
    attempts = db.execute(
        "SELECT attempts, max_attempts FROM memory_jobs WHERE id=?", (job["id"],)
    ).fetchone()
    if attempts["attempts"] < attempts["max_attempts"]:
        db.execute(
            "UPDATE memory_jobs SET status='pending', run_after=?, error_code='extraction_failed', error_message=?, "
            "updated_at=? WHERE id=?",
            (retry_at, error, now, job["id"]),
        )
        return
    db.execute(
        "UPDATE memory_jobs SET status='failed', error_code='extraction_failed', error_message=?, updated_at=?, "
        "completed_at=? WHERE id=?",
        (error, now, now, job["id"]),
    )
    db.execute(
        "UPDATE chat_episodes SET summary_status='failed', updated_at=? WHERE summary_status='pending' AND id IN "
        "(SELECT value FROM json_each(?))",
        (now, json.dumps(json.loads(job["payload"])["episodes"])),
    )


def postpone(db: sqlite3.Connection, job: dict, error: str, now: str, retry_at: str) -> None:
    """The account's usage limit is reached, which says nothing of the job: it waits for `retry_at`, and an attempt
    under way is not counted."""
    db.execute(
        "UPDATE memory_jobs SET status='pending', attempts=attempts-(status='running'), run_after=?, "
        "error_code='usage_limit', error_message=?, updated_at=? WHERE id=? AND status IN ('pending', 'running')",
        (retry_at, error, now, job["id"]),
    )


def recover(db: sqlite3.Connection, now: str) -> None:
    """Jobs left running by a server that stopped: the attempt counts as a failed one."""
    for job in db.execute("SELECT * FROM memory_jobs WHERE status='running'").fetchall():
        fail(db, dict(job), "interrupted", now, now)


def list_facts(db: sqlite3.Connection, user_id: str, character_id: str) -> list[dict]:
    return [
        dict(row)
        for row in db.execute(
            "SELECT * FROM memory_facts WHERE user_id=? AND character_id=? AND deleted_at IS NULL "
            "ORDER BY created_at DESC",
            (user_id, character_id),
        )
    ]


def get_fact(db: sqlite3.Connection, memory_id: str) -> dict | None:
    row = db.execute("SELECT * FROM memory_facts WHERE id=? AND deleted_at IS NULL", (memory_id,)).fetchone()
    return dict(row) if row else None


def add_fact(
    db: sqlite3.Connection, user_id: str, character_id: str, kind: str, value: str, sensitivity: str, now: str
) -> dict:
    """A memory the owner wrote: from no chat, so in use at once."""
    memory_id = new_id()
    db.execute(
        "INSERT INTO memory_facts (id, user_id, character_id, subject_type, value, sensitivity, status, created_at, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)",
        (memory_id, user_id, character_id, kind, from_first_person(value), sensitivity, now, now),
    )
    return get_fact(db, memory_id)


def edit_fact(db: sqlite3.Connection, memory_id: str, changes: dict, now: str) -> dict | None:
    if "value" in changes:
        changes = {**changes, "value": from_first_person(changes["value"])}
    if changes:
        assignments = ", ".join(f"{key}=?" for key in changes)
        db.execute(
            f"UPDATE memory_facts SET {assignments}, updated_at=? WHERE id=? AND deleted_at IS NULL",
            (*changes.values(), now, memory_id),
        )
    return get_fact(db, memory_id)


def delete_fact(db: sqlite3.Connection, memory_id: str, now: str) -> None:
    db.execute("UPDATE memory_facts SET deleted_at=?, updated_at=? WHERE id=?", (now, now, memory_id))
