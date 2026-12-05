import sqlite3
from datetime import datetime

import pandas as pd
import pytest

from weclone.data import chat_csv
from weclone.data.agent import chat_snapshot
from weclone.data.chat_parsers import whatsapp
from weclone.data.chat_parsers.whatsapp import backup, vcard
from weclone.utils.config_models import MakeDatasetArgs

LRM = "‎"

ANDROID = f"""2025/3/9 晚上7:10 - 消息和通话已进行端到端加密。
2025/3/9 晚上7:10 - 林小雨: 周末去爬山吗
2025/3/9 晚上7:11 - 陈默: 好啊
几点出发
2025/3/9 晚上7:12 - 陈默: {LRM}IMG-20250309-WA0001.jpg (文件附件)
山顶的照片
2025/3/10 凌晨2:05 - 林小雨: {LRM}PTT-20250310-WA0002.opus (文件附件)
2025/3/10 上午8:00 - 陈默: <省略影音内容>
2025/3/10 上午8:01 - 林小雨: 你已删除这条消息
2025/3/10 中午12:30 - 陈默: 位置: https://maps.google.com/?q=31.2,121.4
2025/3/10 下午3:03 - 林小雨: 改到四点 {LRM}<已编辑>
2025/3/10 下午3:04 - 林小雨: report.pdf (final)
2025/3/10 下午3:05 - 陈默: VID-20250310-WA0003.mp4 (文件附件)
2025/3/10 下午3:06 - 陈默 将群组名称更改为"周末: 爬山"
"""


def iphone(lines: list[tuple[str, str, str]]) -> str:
    """lines: (day.month.year, sender, text) in the iPhone's day-first format."""
    return "".join(f"[{date}, 19:10:05] {sender}: {text}\n" for date, sender, text in lines)


def files(tmp_path, texts: dict[str, str]) -> list[tuple[str, object]]:
    found = []
    for name, text in texts.items():
        path = tmp_path / "in" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        found.append((name, path))
    return found


def rows(chat: chat_csv.Chat) -> list[tuple]:
    return [
        (
            message.CreateTime.strftime("%m-%d %H:%M"),
            message.is_sender,
            message.type_name,
            message.msg,
            message.src,
        )
        for message in chat.messages
    ]


def test_an_android_export_reads_its_times_attachments_and_what_whatsapp_wrote(tmp_path):
    imported = whatsapp.read(files(tmp_path, {"与陈默的 WhatsApp 聊天/与陈默的 WhatsApp 聊天.txt": ANDROID}))
    assert imported.skipped == 0
    [chat] = imported.chats
    assert (chat.name, chat.talker, chat.remark) == ("陈默", "陈默", "陈默")
    assert rows(chat) == [
        ("03-09 19:10", 1, "文本", "周末去爬山吗", ""),
        ("03-09 19:11", 0, "文本", "好啊\n几点出发", ""),
        ("03-09 19:12", 0, "图片", "图片", "IMG-20250309-WA0001.jpg"),
        ("03-09 19:12", 0, "文本", "山顶的照片", ""),
        ("03-10 02:05", 1, "语音", "语音", "PTT-20250310-WA0002.opus"),
        ("03-10 08:01", 1, "消息撤回", "消息撤回", ""),
        ("03-10 12:30", 0, "位置", "位置", "https://maps.google.com/?q=31.2,121.4"),
        ("03-10 15:03", 1, "文本", "改到四点", ""),
        # A file name typed as text stays text; older exports mark no attachment, whose name WhatsApp made.
        ("03-10 15:04", 1, "文本", "report.pdf (final)", ""),
        ("03-10 15:05", 0, "视频", "视频", "VID-20250310-WA0003.mp4"),
    ]


def test_iphone_exports_take_the_date_order_that_fits_and_their_folder_names(tmp_path):
    number = "‪+44 20 7946 0958‬"
    imported = whatsapp.read(
        files(
            tmp_path,
            {
                "WhatsApp Chat - Leo/_chat.txt": iphone(
                    [
                        ("09.03.25", "Mia", "hi"),
                        ("13.03.25", "Leo", "hey"),
                        ("13.03.25", "Mia", f"{LRM}<attached: 00000012-PHOTO-2025-03-13-19-10-05.jpg>"),
                    ],
                ),
                f"WhatsApp Chat - {number}/_chat.txt": iphone(
                    [("10.03.25", number, "who is this"), ("10.03.25", "Mia", "a friend of Leo")]
                ),
            },
        )
    )
    chats = {chat.name: chat for chat in imported.chats}
    # A number as WhatsApp shows it goes by its digits, as a backup names the chat.
    assert sorted(chats) == ["+442079460958", "Leo"]
    assert rows(chats["Leo"]) == [
        ("03-09 19:10", 1, "文本", "hi", ""),
        ("03-13 19:10", 0, "文本", "hey", ""),
        ("03-13 19:10", 1, "图片", "图片", "00000012-PHOTO-2025-03-13-19-10-05.jpg"),
    ]


def test_the_owner_is_asked_for_when_the_file_names_do_not_tell(tmp_path):
    given = files(tmp_path, {"chat.txt": ANDROID})
    with pytest.raises(whatsapp.OwnerUnknown) as caught:
        whatsapp.read(given)
    assert caught.value.names == ["林小雨", "陈默"]
    with pytest.raises(whatsapp.OwnerUnknown):
        whatsapp.read(given, owner="王五")
    [chat] = whatsapp.read(given, owner="陈默").chats
    assert chat.name == "林小雨"
    assert [message.is_sender for message in chat.messages][:2] == [0, 1]


def test_the_owner_is_asked_for_before_a_backup_is_read(tmp_path, monkeypatch):
    def read(path, key, directory):
        raise AssertionError("the backup was read before the owner was known")

    monkeypatch.setattr(backup, "read", read)
    given = files(tmp_path, {"chat.txt": ANDROID})
    (tmp_path / "msgstore.db.crypt15").write_bytes(b"")
    given.append(("msgstore.db.crypt15", tmp_path / "msgstore.db.crypt15"))
    with pytest.raises(whatsapp.OwnerUnknown):
        whatsapp.read(given, key="0" * 64)


def test_a_chat_the_owner_wrote_no_text_in_is_left_out(tmp_path):
    text = f"2025/3/9 晚上7:10 - 陈默: 在吗\n2025/3/9 晚上7:12 - 林小雨: {LRM}IMG-20250309-WA0001.jpg (文件附件)\n"
    imported = whatsapp.read(files(tmp_path, {"chat.txt": text}), owner="林小雨")
    assert (imported.chats, imported.skipped) == ([], 1)


def test_the_address_book_names_numbers_typed_with_or_without_the_country_code():
    book = vcard.names(
        [
            "BEGIN:VCARD\r\nVERSION:3.0\r\nFN:Ava\r\n  Brooks\r\nTEL;TYPE=CELL:+1 555-010-0199\r\nEND:VCARD\r\n"
            "BEGIN:VCARD\r\nVERSION:2.1\r\nN;CHARSET=UTF-8;ENCODING=QUOTED-PRINTABLE:=E9=99=88;=E9=BB=98;;;\r\n"
            "TEL;CELL:020 7946 0958\r\nEND:VCARD\r\n"
            "BEGIN:VCARD\r\nVERSION:3.0\r\nFN:Short\r\nTEL:12345\r\nEND:VCARD\r\n"
        ]
    )
    assert vcard.find("15550100199", book) == "Ava Brooks"
    assert vcard.find("442079460958", book) == "陈默"
    assert vcard.find("8612345", book) == ""


def message_table(path, messages, forwarded=()):
    """messages: (_id, key_id, from_me, time, message_type, text_data)."""
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE message (_id INTEGER, key_id TEXT, from_me INTEGER, timestamp INTEGER, message_type INTEGER,"
            " text_data TEXT)"
        )
        connection.execute("CREATE TABLE message_forwarded (message_row_id INTEGER)")
        connection.execute("CREATE TABLE props (key TEXT, value TEXT)")
        connection.execute("INSERT INTO props VALUES ('user_push_name', 'Mia')")
        connection.executemany(
            "INSERT INTO message VALUES (?, ?, ?, ?, ?, ?)",
            [
                (i, key, me, int(time.timestamp() * 1000), kind, text)
                for i, key, me, time, kind, text in messages
            ],
        )
        connection.executemany("INSERT INTO message_forwarded VALUES (?)", [(i,) for i in forwarded])


def test_a_backup_keeps_its_one_to_one_chats_and_the_text_of_each_message(tmp_path, monkeypatch):
    at = datetime(2025, 3, 9, 19, 10)
    messages = [
        (1, "K1", 0, at, 7, None),  # system
        (2, "K2", 1, at, 0, "hi"),
        (3, "K3", 0, at, 1, "the summit"),  # a photo with its caption
        (4, "K4", 1, at, 15, None),
        (5, "K5", 1, at, 57, "a template's text"),
        (6, "K6", 1, at, 0, "forwarded"),
        (7, "K7", 0, at, 0, "in a group"),
    ]
    monkeypatch.setattr(backup, "decrypt", lambda path, key, database: message_table(database, messages, [6]))
    chats = {"15550100199@s.whatsapp.net": [1, 2, 3, 4, 5, 6], "120363000000000000@g.us": [7]}
    monkeypatch.setattr(backup, "list_chats", lambda database, directory: chats)
    found = backup.read(tmp_path / "msgstore.db.crypt15", "0" * 64, tmp_path)
    assert (found.owner, found.groups) == ("Mia", 1)
    [(jid, kept)] = found.chats.items()
    assert jid == "15550100199@s.whatsapp.net"
    assert [(row.id, row.from_me, row.type_name, row.text, row.forwarded) for row in kept] == [
        ("K2", True, "文本", "hi", False),
        ("K3", False, "图片", "图片", False),
        ("K3-caption", False, "文本", "the summit", False),
        ("K4", True, "消息撤回", "消息撤回", False),
        ("K5", True, "文本", "a template's text", False),
        ("K6", True, "文本", "forwarded", True),
    ]
    assert kept[0].time == at


def row(row_id, from_me, text):
    return backup.Row(row_id, from_me, datetime(2025, 3, 9, 19, 10), "文本", text, False)


def test_a_backup_chat_takes_its_name_from_the_address_book_or_an_export_of_it(tmp_path, monkeypatch):
    found = backup.Backup(
        "Mia",
        {
            "442079460958@s.whatsapp.net": [
                row("A1", True, "hi"),
                row("A2", False, "hey"),
                row("A3", True, "ok"),
            ],
            "15550100199@s.whatsapp.net": [row("B1", True, "see you")],
            "123456789012345@lid": [row("C1", False, "hello?")],
        },
        groups=2,
    )
    monkeypatch.setattr(backup, "read", lambda path, key, directory: found)
    given = files(
        tmp_path,
        {
            "contacts.vcf": "BEGIN:VCARD\nFN:Ava Brooks\nTEL:+1 555 010 0199\nEND:VCARD\n",
            # The same chat as the backup's first: most of its text messages are there too.
            "WhatsApp Chat - Leo/_chat.txt": iphone([("09.03.25", "Mia", "hi"), ("09.03.25", "Leo", "hey")]),
            # The backup has this chat too: it is counted there, not as an export the owner wrote nothing in.
            "WhatsApp Chat - Ava Brooks/_chat.txt": iphone([("09.03.25", "Ava Brooks", "are you there")]),
            # One message in common, a day off, is not the same chat.
            "WhatsApp Chat - Zoe/_chat.txt": iphone(
                [("10.03.25", "Mia", "hi"), ("10.03.25", "Zoe", "new here")]
            ),
        },
    )
    (tmp_path / "msgstore.db.crypt15").write_bytes(b"")
    given.append(("msgstore.db.crypt15", tmp_path / "msgstore.db.crypt15"))
    with pytest.raises(whatsapp.KeyMissing):
        whatsapp.read(given)
    with pytest.raises(whatsapp.KeyWrong):
        whatsapp.read(given, key="1234")

    imported = whatsapp.read(given, key=" ".join(["abcd"] * 16))
    chats = {chat.name: chat for chat in imported.chats}
    # Group chats and the chat the owner never wrote in.
    assert imported.skipped == 3
    assert sorted(chats) == ["Ava Brooks", "Leo", "Zoe"]
    assert (chats["Leo"].talker, chats["Leo"].remark) == ("442079460958", "Leo")
    assert [message.MsgSvrID for message in chats["Leo"].messages] == ["A1", "A2", "A3"]
    assert {message.room_name for message in chats["Leo"].messages} == {"Leo"}
    assert (chats["Ava Brooks"].talker, chats["Ava Brooks"].remark) == ("15550100199", "Ava Brooks")


def test_contacts_named_alike_stay_apart_and_a_chat_in_two_backups_is_one(tmp_path, monkeypatch):
    found = backup.Backup(
        "Mia",
        {
            "15550100199@s.whatsapp.net": [row("A1", True, "hi"), row("A2", False, "hey")],
            "15550100142@s.whatsapp.net": [row("B1", True, "see you")],
        },
        groups=0,
    )
    monkeypatch.setattr(backup, "read", lambda path, key, directory: found)
    card = "BEGIN:VCARD\nFN:Ava\nTEL:+1 555 010 {}\nEND:VCARD\n"
    given = files(tmp_path, {"contacts.vcf": card.format("0199") + card.format("0142")})
    for name in ("old/msgstore.db.crypt15", "new/msgstore.db.crypt15"):
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_bytes(b"")
        given.append((name, tmp_path / name))
    chats = whatsapp.read(given, key="0" * 64).chats
    assert {chat.name: [message.MsgSvrID for message in chat.messages] for chat in chats} == {
        "Ava": ["A1", "A2"],
        "Ava (+15550100142)": ["B1"],
    }


def test_written_chats_are_read_as_chats_in_the_generic_csv_format(tmp_path):
    imported = whatsapp.read(files(tmp_path, {"与陈默的 WhatsApp 聊天/与陈默的 WhatsApp 聊天.txt": ANDROID}))
    [folder] = chat_csv.write_chats(imported.chats, tmp_path / "out", whatsapp.CSV_NAME)
    assert folder.name == "陈默"
    chats = chat_snapshot.read_chats(MakeDatasetArgs(platform="chat", csv_folder=str(tmp_path / "out")))
    [chat] = chats.values()
    assert chat["chat_with"] == "陈默"
    messages = pd.concat(chat["rows"])
    assert list(messages["msg"]) == [
        "周末去爬山吗",
        "好啊\n几点出发",
        "山顶的照片",
        "改到四点",
        "report.pdf (final)",
    ]


def test_a_zip_that_cannot_be_opened_is_reported(tmp_path):
    [(name, path)] = files(tmp_path, {"export.zip": "not a zip"})
    with pytest.raises(ValueError, match="export.zip"):
        whatsapp.read([(name, path)])
