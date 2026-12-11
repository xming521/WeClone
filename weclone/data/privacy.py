"""Privacy controls for turning chat history into training data.

The report keeps only counts, entity types and chat names, never the text that was removed. A consent manifest can
limit training to the chats the owner lists, and preview mode can build the report without writing a dataset or
calling a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

REPORT_NAME = "privacy_report.json"


class ConsentRequired(RuntimeError):
    """Raised when consent must be confirmed but nobody can be asked."""


@dataclass
class ChatPrivacy:
    messages: int = 0
    pii_removed: int = 0
    blocked_removed: int = 0

    def as_dict(self) -> dict:
        return {
            "messages": self.messages,
            "pii_removed": self.pii_removed,
            "blocked_removed": self.blocked_removed,
        }


class PrivacyReport:
    """Counts what training-data preparation looked at and removed, keeping removed text out of the report."""

    def __init__(self) -> None:
        self.chats: dict[str, ChatPrivacy] = {}
        self.skipped_chats: list[str] = []
        self.messages = 0
        self.pii_messages = 0
        self.blocked_messages = 0
        self.pii_entities: dict[str, int] = {}
        self.blocked_words: dict[str, int] = {}

    def _chat(self, chat: str) -> ChatPrivacy:
        return self.chats.setdefault(chat, ChatPrivacy())

    def scanned(self, chat: str, messages: int) -> None:
        self.messages += messages
        self._chat(chat).messages += messages

    def pii_removed(self, chat: str, entities: Iterable[str]) -> None:
        self.pii_messages += 1
        self._chat(chat).pii_removed += 1
        for entity in entities:
            self.pii_entities[entity] = self.pii_entities.get(entity, 0) + 1

    def blocked_removed(self, chat: str, word: str) -> None:
        self.blocked_messages += 1
        self._chat(chat).blocked_removed += 1
        self.blocked_words[word] = self.blocked_words.get(word, 0) + 1

    def skipped(self, chat: str) -> None:
        if chat not in self.skipped_chats:
            self.skipped_chats.append(chat)

    def as_dict(self, *, datasets: int | None = None) -> dict:
        report = {
            "version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "messages_scanned": self.messages,
            "messages_removed_for_pii": self.pii_messages,
            "messages_removed_for_blocked_words": self.blocked_messages,
            "pii_entities": dict(sorted(self.pii_entities.items())),
            "blocked_words": dict(sorted(self.blocked_words.items())),
            "chats": {name: counts.as_dict() for name, counts in sorted(self.chats.items())},
            "skipped_chats": sorted(self.skipped_chats),
        }
        if datasets is not None:
            report["training_entries"] = datasets
        return report

    def summary(self) -> str:
        removed = self.pii_messages + self.blocked_messages
        parts = [f"{self.messages} messages checked, {removed} removed"]
        if self.pii_messages:
            parts.append(f"{self.pii_messages} for personal information")
        if self.blocked_messages:
            parts.append(f"{self.blocked_messages} for blocked words")
        if self.skipped_chats:
            parts.append(f"{len(self.skipped_chats)} chats without consent skipped")
        return "; ".join(parts)


def load_consent(path: str | Path | None) -> set[str] | None:
    """Chat folder names the owner listed in a consent manifest, or None when no manifest is configured.

    The manifest is JSON: either a list of names, or an object whose ``allowed_chats`` (or ``chats``) key is that
    list. Unknown shapes are rejected instead of silently training on every chat.
    """
    if path is None or str(path).strip() == "":
        return None
    manifest = Path(path)
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Consent manifest not found: {manifest}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Consent manifest is not valid JSON: {manifest}") from exc

    names = data.get("allowed_chats", data.get("chats")) if isinstance(data, dict) else data
    if not isinstance(names, list) or not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError(
            f"Consent manifest must be a list of chat names or an object with allowed_chats: {manifest}"
        )
    return {name.strip() for name in names}


def chat_allowed(chat: str, allowed: set[str] | None) -> bool:
    return allowed is None or chat in allowed
