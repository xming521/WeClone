import json

import pandas as pd

from tests.test_chat_snapshot import add_source, text
from weclone.data.agent import chat_snapshot
from weclone.data.agent import interaction_rhythm as rhythm
from weclone.data.agent.contacts import contact_key
from weclone.utils import secure_storage

START = pd.Timestamp("2025-01-01 10:00:00")


def message(seconds, owner, body="好", kind="文本"):
    return rhythm.Message(owner=owner, time=START + pd.Timedelta(seconds=seconds), kind=kind, text=body)


def exchanges(count, *, delay, warm, step=3600, offset=7):
    """`count` exchanges an hour apart: the other side asks, the owner answers after `delay` seconds in two
    messages, the second of 5 characters `offset` seconds later. `warm` puts an owner message just before each
    question, so the owner is still chatting."""
    messages = []
    for index in range(count):
        at = index * step
        if warm:
            messages.append(message(at - 60, True))
        messages += [
            message(at, False, "在吗"),
            message(at + 4, False, "问你个事"),
            message(at + 4 + delay, True, "在"),
            message(at + 4 + delay + offset, True, "什么事呀"),
        ]
    return messages


def test_items_with_enough_samples_are_the_owners_and_the_rest_fall_back():
    result = rhythm.compute({"a": exchanges(60, delay=12, warm=True, offset=7)})
    person = result["person"]
    chatting = person["first_delay"]["chatting"]
    assert chatting["source"] == "own" and chatting["n"] == 60 and set(chatting["quantiles"]) == {12.0}
    # No cold starts here, and a single opening: each falls back to the sample data's default.
    assert person["first_delay"]["cold"] == {
        "quantiles": rhythm.DEFAULTS["first_delay"]["cold"],
        "n": 0,
        "source": "default",
    }
    assert person["message_gap"]["3-4"]["source"] == "own"
    assert set(person["message_gap"]["3-4"]["quantiles"]) == {7.0}
    assert person["message_gap"]["1-2"]["source"] == "default"
    assert set(person["contact_gap"]["quantiles"]) == {4.0}
    assert person["hourly_replies_max"] == {"value": 1, "n": 60, "source": "own"}
    assert person["no_reply_rate"]["value"] == 0.0
    # Too few owner messages for the contact's own items.
    assert result["contacts"] == {}


def test_cold_starts_late_replies_and_unanswered_utterances():
    cold = exchanges(55, delay=30, warm=False)
    late = exchanges(55, delay=1800, warm=False, step=3 * 3600)
    late = [rhythm.Message(m.owner, m.time + pd.Timedelta(days=30), m.kind, m.text) for m in late]
    unanswered = [message(90 * 86400 + i * 7200, False, "在吗") for i in range(5)]
    person = rhythm.compute({"a": cold + late + unanswered})["person"]
    assert set(person["first_delay"]["cold"]["quantiles"]) == {30.0}
    assert set(person["late_delay"]["quantiles"]) == {1800.0}
    assert person["no_reply_rate"]["n"] == 55 + 55 + 4
    # The last question has no utterance after it yet.
    assert person["no_reply_rate"]["value"] == round(4 / 114, 4)


def test_minute_precise_chats_give_no_second_level_items():
    messages = [
        rhythm.Message(m.owner, m.time.floor("min"), m.kind, m.text)
        for m in exchanges(60, delay=60, warm=True, offset=60)
    ]
    person = rhythm.compute({"a": messages})["person"]
    assert person["first_delay"]["chatting"]["source"] == "default"
    assert person["contact_gap"]["source"] == "default"
    # Hours and replies per hour count every chat.
    assert person["hour_shares"]["source"] == "own"
    assert person["hourly_replies_max"]["source"] == "own"


def test_draw_interpolates_between_quantiles():
    values = [float(i) for i in range(21)]
    assert rhythm.draw(values, 0) == 0 and rhythm.draw(values, 1) == 20
    assert rhythm.draw(values, 0.525) == 10.5


def test_the_snapshot_keeps_the_relation_drops_messages_after_the_cutoff_and_writes_the_rhythm(tmp_path):
    rows = [text(0, 0, "周末一起去爬山吗"), text(1, 1, "好啊好啊"), text(60 * 24 * 3, 0, "截止日以后的消息")]
    rows.append((2, 0, "系统通知", "你撤回了一条消息", False))
    add_source("20250101_000000_000000_csv", {"wxid_a": (rows, "老同学")})
    folder = chat_snapshot.sources.SOURCES_DIR / "20250101_000000_000000_csv" / "wxid_a"
    users = json.loads((folder / "users.json").read_text(encoding="utf-8"))
    (folder / "users.json").write_text(json.dumps({**users, "relation": "大学室友"}, ensure_ascii=False))
    out = tmp_path / "people"
    cutoff = START + pd.Timedelta(days=1)
    manifest = chat_snapshot.build_snapshot(
        out,
        registry_path=tmp_path / "contacts.json",
        cutoff=cutoff.to_pydatetime(),
        rhythm_path=tmp_path / "interaction.json",
    )
    assert manifest["cutoff"] == "2025-01-02T10:00:00"
    assert manifest["contacts"][0]["relation"] == "大学室友"
    sessions = json.loads((out / "P1.json").read_text(encoding="utf-8"))
    assert [m["content"] for s in sessions for m in s["messages"]] == ["周末一起去爬山吗", "好啊好啊"]
    found = secure_storage.read_json(tmp_path / "interaction.json")
    assert found["cutoff"] == manifest["cutoff"]
    # The system notice is no message of either side, and the message after the cutoff is gone.
    assert found["person"]["no_reply_rate"]["n"] == 1
    assert contact_key("csv", "wxid_a") not in found["contacts"]
