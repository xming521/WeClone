import json
import secrets
import shutil
from datetime import datetime

import pandas as pd
import pytest
from click.testing import CliRunner

from weclone import cli
from weclone.data import chat_csv, sources
from weclone.data.agent import chat_snapshot
from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.chat_parsers.whatsapp import backup


def add(tmp_path, files: dict[str, str | bytes], **answers) -> dict:
    """Adds these files, by their paths in a folder given to the import, as a source."""
    given = tmp_path / f"in-{secrets.token_hex(4)}"
    for name, content in files.items():
        path = given / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
    staging = sources.new_staging()
    try:
        sources.stage_paths([given], staging)
        return sources.place(sources.prepare(staging, **answers))
    finally:
        shutil.rmtree(staging)


def messages(tmp_path) -> dict[str, list[tuple[str, str]]]:
    """Each contact's messages in the snapshot of every source, by its remark."""
    out = tmp_path / f"people-{secrets.token_hex(4)}"
    chat_snapshot.build_snapshot(out, registry_path=tmp_path / "contacts.json")
    found = {}
    for path in sorted(out.glob("P*.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        found[items[0]["chat_with"]] = [(m["role"], m["content"]) for s in items for m in s["messages"]]
    return found


def android(*lines: tuple[str, str, str]) -> str:
    """lines: (time on 2025/3/9 evening, sender, text), as an Android phone in Chinese exports them."""
    return "".join(f"2025/3/9 晚上{time} - {sender}: {text}\n" for time, sender, text in lines)


TALK = [
    ("7:10", "Mia", "周末去爬山吗"),
    ("7:13", "Leo", "好啊，几点出发"),
    ("7:16", "Mia", "早上八点山脚见"),
]


def test_a_whatsapp_chat_exported_twice_is_read_once(tmp_path, storage):
    storage()
    add(tmp_path, {"WhatsApp Chat with Leo.txt": android(*TALK)})
    # A later export of the same chat, from a phone set to another time zone, holds the first one's messages too.
    later = [(f"{int(time[0]) + 1}{time[1:]}", sender, text) for time, sender, text in TALK]
    add(tmp_path, {"WhatsApp Chat with Leo.txt": android(*later, ("8:19", "Leo", "我带上相机"))})
    assert messages(tmp_path) == {
        "Leo": [
            ("assistant", "周末去爬山吗"),
            ("user", "好啊，几点出发"),
            ("assistant", "早上八点山脚见"),
            ("user", "我带上相机"),
        ]
    }


def test_a_whatsapp_export_of_a_backed_up_chat_takes_its_number_and_clock(tmp_path, storage, monkeypatch):
    storage()
    # The backup's times are the computer's, eight hours before the phone's, to the second.
    rows = [
        backup.Row(
            f"K{index}", sender == "Mia", datetime(2025, 3, 9, 11, int(time[2:]), 20), "文本", text, False
        )
        for index, (time, sender, text) in enumerate(TALK)
    ]
    found = backup.Backup("Mia", {"442079460958@s.whatsapp.net": rows}, groups=0)
    monkeypatch.setattr(backup, "read", lambda path, key, directory: found)
    first = add(tmp_path, {"msgstore.db.crypt15": b""}, whatsapp_key="0" * 64)
    assert (first["chats"], first["first_at"], first["last_at"]) == (
        1,
        "2025-03-09T11:10:20",
        "2025-03-09T11:16:20",
    )

    second = add(
        tmp_path,
        {"WhatsApp Chat with Leo.txt": android(*TALK, ("7:19", "Leo", "我带上相机"))},
    )
    assert (second["first_at"], second["last_at"]) == ("2025-03-09T11:10:00", "2025-03-09T11:19:00")
    chat = sources.SOURCES_DIR / second["id"] / "Leo"
    rows = chat_csv.read_chat(chat)
    assert rows.loc[rows["is_sender"] == 0, "talker"].astype(str).unique().tolist() == ["442079460958"]
    assert chat_csv.load_users_data(chat) == {"442079460958": {"remark": "Leo"}}
    assert messages(tmp_path) == {
        "Leo": [
            ("assistant", "周末去爬山吗"),
            ("user", "好啊，几点出发"),
            ("assistant", "早上八点山脚见"),
            ("user", "我带上相机"),
        ]
    }


def telegram_export(name: str, *texts: tuple[int, str]) -> str:
    """A one-to-one chat with user 11, called `name` there, a message from each (user id, text) in turn."""
    senders = {9: "我", 11: name}
    found = [
        {
            "id": index,
            "type": "message",
            "date": f"2025-01-01T10:0{index}:00",
            "from": senders[user],
            "from_id": f"user{user}",
            "text": text,
        }
        for index, (user, text) in enumerate(texts, start=1)
    ]
    return json.dumps(
        {"name": name, "type": "personal_chat", "id": 11, "messages": found}, ensure_ascii=False
    )


def test_a_telegram_contact_is_its_account_whatever_it_is_called(tmp_path, storage):
    storage()
    source = add(
        tmp_path,
        {"ChatExport/result.json": telegram_export("Leo", (11, "明天一起吃午饭吗"), (9, "好的，中午十二点"))},
    )
    rows = chat_csv.read_chat(sources.SOURCES_DIR / source["id"] / "Leo")
    assert rows[["talker", "is_sender"]].values.tolist() == [["user11", 0], ["user9", 1]]
    assert chat_csv.load_users_data(sources.SOURCES_DIR / source["id"] / "Leo") == {
        "user11": {"remark": "Leo"}
    }
    # Exported again after Leo renamed himself, with a message more.
    add(
        tmp_path,
        {
            "ChatExport/result.json": telegram_export(
                "Leo Wang", (11, "明天一起吃午饭吗"), (9, "好的，中午十二点"), (11, "那我订好位置了")
            )
        },
    )
    assert messages(tmp_path) == {
        "Leo": [("user", "明天一起吃午饭吗"), ("assistant", "好的，中午十二点"), ("user", "那我订好位置了")]
    }


CSV = (
    "id,MsgSvrID,type_name,is_sender,talker,msg,src,CreateTime\n1,1,文本,0,alice,你好,,2026-01-01 10:00:00\n"
)


def test_one_import_is_one_source_of_one_kind(tmp_path, storage):
    storage()
    with pytest.raises(sources.SourceError) as refused:
        add(tmp_path, {"alice/alice_0_1.csv": CSV, "WhatsApp Chat with Leo.txt": android(*TALK)})
    assert refused.value.code == "upload_mixed_sources"
    with pytest.raises(sources.SourceError) as refused:
        add(tmp_path, {"alice/alice_0_1.csv": CSV, "ChatExport/result.json": telegram_export("Leo")})
    assert refused.value.code == "upload_mixed_sources"
    # A text file that is no WhatsApp export is passed over.
    source = add(tmp_path, {"alice/alice_0_1.csv": CSV, "notes/readme.txt": "not a chat"})
    assert source["type"] == "csv" and source["chats"] == 1
    assert sorted(path.name for path in (sources.SOURCES_DIR / source["id"]).iterdir()) == [
        "alice",
        sources.SOURCE_FILE,
    ]
    with pytest.raises(sources.SourceError) as refused:
        add(tmp_path, {"alice/alice_0_1.csv": "id,msg\n1,hi\n"})
    assert (refused.value.code, refused.value.params) == ("upload_csv_invalid", {"name": "alice"})
    # Nothing is left of the imports that failed.
    assert [source["id"] for source in sources.list_sources()] == [source["id"]]
    assert [path.name for path in sources.SOURCES_DIR.iterdir()] == [source["id"]]


def invoke(command, args, **options):
    result = CliRunner().invoke(command, args, **options)
    assert result.exit_code == 0, result.output
    return result.output


def test_the_command_line_adds_lists_and_removes_sources(tmp_path, storage):
    storage()
    given = tmp_path / "exports"
    (given / "alice").mkdir(parents=True)
    (given / "alice" / "alice_0_1.csv").write_text(CSV)
    (given / "chat.txt").write_text(android(*TALK))
    # Two kinds at once are refused, and nothing is added.
    result = CliRunner().invoke(cli.add_source, [str(given)])
    assert result.exit_code == 1 and "一次只能添加一种来源" in result.output
    output = invoke(cli.add_source, [str(given / "alice")])
    assert "1 个聊天" in output
    # The owner is asked for when the exports don't tell.
    output = invoke(cli.add_source, [str(given / "chat.txt")], input="1\n")
    assert "分不出哪个名字是你" in output and "1. Mia" in output
    [csv_source, whatsapp_source] = sources.list_sources()
    assert whatsapp_source["type"] == "whatsapp"
    rows = chat_csv.read_chat(sources.SOURCES_DIR / whatsapp_source["id"] / "Leo")
    assert rows.loc[rows["is_sender"] == 1, "talker"].unique().tolist() == ["Mia"]

    listed = invoke(cli.list_sources, []).splitlines()
    assert listed[0].startswith(f"{csv_source['id']}  CSV  1 个聊天  2026-01 至 2026-01")
    with pipeline.build_lock():
        result = CliRunner().invoke(cli.add_source, [str(given / "alice")])
        assert result.exit_code == 1 and "正在运行" in result.output
    invoke(cli.remove_source, [csv_source["id"]])
    assert [source["id"] for source in sources.list_sources()] == [whatsapp_source["id"]]
    assert CliRunner().invoke(cli.remove_source, [csv_source["id"]]).exit_code == 1


def test_times_off_by_whole_minutes_still_make_the_same_chat():
    stamp = pd.Timestamp
    texts = [(1, "hi", stamp("2025-03-09 19:10:05")), (0, "hey", stamp("2025-03-09 19:11:50"))]
    other = [(1, "hi", stamp("2025-03-09 11:10:59")), (0, "hey", stamp("2025-03-09 11:11:00"))]
    assert chat_csv.same_chat(texts, {"a": [], "b": other}) == ("b", pd.Timedelta(hours=-8))
    # One message in common proves nothing.
    assert chat_csv.same_chat(texts, {"b": other[:1]}) is None
