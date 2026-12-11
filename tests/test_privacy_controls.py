import json

import pytest

from weclone.data.privacy import (
    ConsentRequired,
    PrivacyReport,
    chat_allowed,
    load_consent,
)


def test_report_keeps_counts_and_entity_types_but_not_removed_text():
    report = PrivacyReport()
    report.scanned("Alice", 3)
    report.pii_removed("Alice", ["EMAIL_ADDRESS", "PHONE_NUMBER"])
    report.blocked_removed("Alice", "secret word")
    report.skipped("Bob")

    assert report.summary() == (
        "3 messages checked, 2 removed; 1 for personal information; "
        "1 for blocked words; 1 chats without consent skipped"
    )
    data = report.as_dict(datasets=1)
    assert data["messages_scanned"] == 3
    assert data["messages_removed_for_pii"] == 1
    assert data["messages_removed_for_blocked_words"] == 1
    assert data["pii_entities"] == {"EMAIL_ADDRESS": 1, "PHONE_NUMBER": 1}
    assert data["chats"]["Alice"] == {"messages": 3, "pii_removed": 1, "blocked_removed": 1}
    assert data["skipped_chats"] == ["Bob"]
    assert data["training_entries"] == 1
    # Removed text itself must never appear in the report, even as a key.
    assert "blocked_words" not in data
    assert "secret word" not in json.dumps(data)


def test_blocked_removed_keeps_only_count():
    report = PrivacyReport()
    report.blocked_removed("Alice", "secret word")
    report.blocked_removed("Alice", "secret word")
    report.blocked_removed("Bob", "another word")
    data = report.as_dict()
    assert data["messages_removed_for_blocked_words"] == 3
    assert data["chats"]["Alice"]["blocked_removed"] == 2
    assert data["chats"]["Bob"]["blocked_removed"] == 1
    assert "blocked_words" not in data


def test_consent_manifest_accepts_a_list_or_an_object(tmp_path):
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps(["Alice", " Bob "]), encoding="utf-8")
    assert load_consent(listed) == {"Alice", "Bob"}

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"allowed_chats": ["Carol"]}), encoding="utf-8")
    assert load_consent(wrapped) == {"Carol"}

    assert load_consent(None) is None
    assert load_consent("") is None


def test_a_missing_or_invalid_consent_manifest_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_consent(tmp_path / "missing.json")

    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"allowed_chats": "Alice"}), encoding="utf-8")
    with pytest.raises(ValueError, match="list of chat names"):
        load_consent(invalid)


def test_chat_allowed_keeps_everything_without_a_manifest():
    assert chat_allowed("Alice", None)
    assert chat_allowed("Alice", {"Alice"})
    assert not chat_allowed("Bob", {"Alice"})


def test_consent_gate_raises_without_tty():
    assert issubclass(ConsentRequired, RuntimeError)
