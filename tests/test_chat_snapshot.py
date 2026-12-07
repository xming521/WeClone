import json

import pandas as pd

from weclone.data import sources
from weclone.data.agent import chat_snapshot
from weclone.data.agent.contacts import contact_key

START = pd.Timestamp("2025-01-01 10:00:00")


def write_chat(root, folder, rows, remark=None):
    """rows: (minutes after START, is_sender, type_name, msg, forwarded)."""
    path = root / folder
    path.mkdir(parents=True)
    records = [
        {
            "id": index,
            "MsgSvrID": f"{folder}-{index}",
            "type_name": type_name,
            "is_sender": sender,
            "talker": "me" if sender else folder,
            "room_name": "",
            "msg": msg,
            "src": "",
            "CreateTime": (START + pd.Timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S"),
            "is_forward": forwarded,
        }
        for index, (minutes, sender, type_name, msg, forwarded) in enumerate(rows)
    ]
    pd.DataFrame(records).to_csv(path / f"{folder}_1_{len(rows)}.csv", index=False)
    if remark is not None:
        (path / "users.json").write_text(
            json.dumps({folder: {"remark": remark}}, ensure_ascii=False), encoding="utf-8"
        )


def add_source(source_id, chats, source_type="csv"):
    """A source of these chats, {folder: (rows, remark)}, as an import leaves it."""
    folder = sources.SOURCES_DIR / source_id
    for name, (rows, remark) in chats.items():
        write_chat(folder, name, rows, remark)
    info = {"type": source_type, "imported_at": "", "chats": len(chats), "first_at": None, "last_at": None}
    (folder / sources.SOURCE_FILE).write_text(json.dumps({**info, "skipped": 0}))


def snapshot(tmp_path, name):
    out = tmp_path / name
    manifest = chat_snapshot.build_snapshot(out, registry_path=tmp_path / "contacts.json")
    return out, {contact["chat_with_id"]: contact for contact in manifest["contacts"]}, manifest


def text(minutes, sender, msg, forwarded=False):
    return (minutes, sender, "文本", msg, forwarded)


def test_snapshot_keeps_every_text_message_and_cuts_sessions_at_silences(tmp_path):
    rows = [
        text(0, 0, "周末一起去爬山吗"),
        text(5, 0, "我在北京上学，周六有空"),  # unanswered before the next one, place name included
        text(6, 1, "好啊"),
        text(7.5, 1, "几点出发"),  # within two minutes of B's last message
        (7.8, 1, "图片", "图片", False),
        text(8, 1, "转发的一篇文章正文很长很长", forwarded=True),
        text(30, 1, "我到了"),  # after a silence, too short to keep
        text(60, 0, "下周三的会议改到下午三点了"),  # a session B never answered
    ]
    add_source("20250101_000000_000000_csv", {"wxid_a": (rows, "老同学")})
    out, contacts, manifest = snapshot(tmp_path, "people")

    sessions = json.loads((out / "P1.json").read_text(encoding="utf-8"))
    assert [[(m["role"], m["content"]) for m in s["messages"]] for s in sessions] == [
        [("user", "周末一起去爬山吗"), ("user", "我在北京上学，周六有空"), ("assistant", "好啊\n几点出发")],
        [("user", "下周三的会议改到下午三点了")],
    ]
    first = sessions[0]
    assert first["id"] == chat_snapshot.session_key(contact_key("csv", "wxid_a"), first["messages"])
    assert len(first["id"]) == 16 and first["id"] != sessions[1]["id"]
    assert (first["chat_with"], first["chat_with_id"]) == ("老同学", "P1")
    assert first["time"] == first["messages"][-1]["time"] == "2025-01-01T10:07:30"
    assert (contacts["P1"]["sessions"], contacts["P1"]["skipped_short_sessions"]) == (2, 1)
    assert manifest["sources"] == ["20250101_000000_000000_csv"]


def test_snapshot_ids_come_from_the_registry_and_survive_new_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "SOURCES_DIR", tmp_path / "first")
    add_source(
        "1_csv",
        {
            "wxid_a": ([text(60, 0, "明天下午一起打球吧"), text(61, 1, "好的没问题，几点")], None),
            "wxid_b": ([text(0, 0, "论文的初稿写完了吗"), text(1, 1, "还差最后一节实验")], None),
        },
    )
    out, contacts, _ = snapshot(tmp_path, "people-first")
    # Two contacts without a remark stay apart, numbered by their first message.
    assert {cid: c["chat_with"] for cid, c in contacts.items()} == {"P1": "", "P2": ""}
    assert sorted(p.name for p in out.iterdir()) == ["P1.json", "P2.json", chat_snapshot.MANIFEST_NAME]
    assert (
        json.loads((out / "P1.json").read_text(encoding="utf-8"))[0]["messages"][0]["content"]
        == "论文的初稿写完了吗"
    )

    # Later sources where a new contact comes first and a remark changed keep the old ids.
    monkeypatch.setattr(sources, "SOURCES_DIR", tmp_path / "second")
    add_source("1_csv", {"wxid_c": ([text(-60, 0, "你好，我是新来的同事小李")], "新朋友")})
    add_source(
        "2_csv", {"wxid_b": ([text(0, 0, "论文的初稿写完了吗"), text(1, 1, "还差最后一节实验")], "老同学")}
    )
    _, contacts, _ = snapshot(tmp_path, "people-second")
    assert {cid: c["chat_with"] for cid, c in contacts.items()} == {"P1": "老同学", "P3": "新朋友"}


def session_ids(out):
    return {
        item["chat_with"]: [session["id"] for session in json.loads(path.read_text(encoding="utf-8"))]
        for path in out.glob("P*.json")
        for item in json.loads(path.read_text(encoding="utf-8"))[:1]
    }


def test_session_keys_stay_when_the_chats_are_read_in_another_order_or_with_another_contact(
    tmp_path, monkeypatch
):
    alice = (
        [
            text(0, 0, "下午三点开会别忘了"),
            text(1, 1, "收到，我会准时到"),
            text(90, 0, "会议改到明天上午十点了"),
        ],
        "Alice",
    )
    bob = ([text(30, 1, "周末去不去看电影呀"), text(31, 0, "好啊，看哪一部呢")], "Bob")
    monkeypatch.setattr(sources, "SOURCES_DIR", tmp_path / "first")
    add_source("1_csv", {"alice": alice, "bob": bob})
    first = session_ids(snapshot(tmp_path, "people-first")[0])
    assert len(first["Alice"]) == 2

    # Each chat in a source of its own, Bob's first, and a contact more that comes before both.
    monkeypatch.setattr(sources, "SOURCES_DIR", tmp_path / "second")
    add_source("1_csv", {"bob": bob})
    add_source("2_csv", {"carol": ([text(-30, 0, "早上好，今天天气不错")], "Carol"), "alice": alice})
    second = session_ids(snapshot(tmp_path, "people-second")[0])
    assert second["Alice"] == first["Alice"] and second["Bob"] == first["Bob"]
    assert len(second) == 3


def frame(*rows):
    """rows: (minute, is_sender, msg, second)."""
    return pd.DataFrame(
        {
            "is_sender": [sender for _, sender, _, _ in rows],
            "msg": [msg for _, _, msg, _ in rows],
            "CreateTime": [
                str(START + pd.Timedelta(minutes=minute, seconds=second)) for minute, _, _, second in rows
            ],
        }
    )


def test_copies_of_a_message_in_other_folders_are_read_once():
    first = frame((0, 0, "在吗", 5), (0, 0, "在吗", 40), (1, 1, "在", 0))
    # Same sender, text and minute, seconds apart: the copy of one message of the first folder each.
    second = frame((0, 0, "在吗", 20), (1, 1, "在", 30), (1, 0, "在", 30), (2, 1, "好的", 0))
    third = frame((0, 0, "在吗", 0), (0, 0, "在吗", 1), (0, 0, "在吗", 2), (2, 1, "好的", 0))
    merged = chat_snapshot.merge_folders([first, second, third])
    # Two alike in a minute stay two; the third folder's third one finds no message left in the others to copy.
    assert merged[["is_sender", "msg"]].values.tolist() == [
        [0, "在吗"],
        [0, "在吗"],
        [1, "在"],
        [0, "在"],
        [1, "好的"],
        [0, "在吗"],
    ]
    # A folder's own messages are never copies of each other.
    assert len(chat_snapshot.merge_folders([first])) == 3


def test_sessions_that_start_alike_get_keys_of_their_own():
    session = [{"role": "user", "content": "早", "time": "2025-01-01T10:00:00"}]
    items = chat_snapshot.session_items("k", [session, session, session], "", None)
    assert items[0]["id"] == chat_snapshot.session_key("k", session)
    assert len({item["id"] for item in items}) == 3
    assert [item["id"] for item in chat_snapshot.session_items("k", [session, session], "", None)] == [
        item["id"] for item in items[:2]
    ]


def test_a_removed_source_is_not_read(tmp_path):
    add_source("1_csv", {"alice": ([text(0, 0, "下午三点开会别忘了")], "Alice")})
    add_source("2_csv", {"bob": ([text(0, 0, "周末要不要一起去看电影")], "Bob")})
    sources.remove(sources.find("1_csv"))
    out, contacts, manifest = snapshot(tmp_path, "people")
    assert [contact["chat_with"] for contact in contacts.values()] == ["Bob"]
    assert manifest["sources"] == ["2_csv"]
    assert chat_snapshot.run_sources(tmp_path) == {"2_csv"}
    assert chat_snapshot.run_sources(tmp_path / "missing") == set()
