import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from weclone.data import chat_csv, sources
from weclone.server import chat_upload, profile_build, profile_review
from weclone.server.profile_review import create_app
from weclone.utils import secure_storage

ENDPOINT = {"base_url": "u", "llm_api_key": "k", "model_name": "m"}
CSV = (
    "id,MsgSvrID,type_name,is_sender,talker,msg,src,CreateTime\n1,1,文本,0,alice,你好,,2026-01-01 10:00:00\n"
)


@pytest.fixture
def web(tmp_path, monkeypatch, storage, owner_password):
    monkeypatch.setattr(chat_upload, "STAGING_DIR", tmp_path / "uploads")

    def start(mode="plaintext", platform="chat"):
        storage(
            mode,
            {
                "agent_distill_args": {"llm_provider": "api"},
                "make_dataset_args": {"platform": platform, "csv_folder": str(tmp_path / "csv"), **ENDPOINT},
            },
        )
        client = TestClient(create_app(static_dir=tmp_path / "no-static"))
        client.headers["X-WeClone-Request"] = "1"
        if not secure_storage.is_initialized():
            assert client.post("/api/auth/setup", json=owner_password).status_code == 200
        else:
            assert (
                client.post("/api/auth/login", json={"password": owner_password["password"]}).status_code
                == 200
            )
        return client

    return start


def upload(client, files: dict[str, bytes]) -> tuple[str, list[int]]:
    upload_id = client.post("/api/data/uploads").json()["id"]
    kept = []
    for path, content in files.items():
        response = client.put(f"/api/data/uploads/{upload_id}/files", params={"path": path}, content=content)
        assert response.status_code == 200, response.text
        kept.append(response.json()["kept"])
    return upload_id, kept


def zipped(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        for name, content in members.items():
            zip_file.writestr(name, content)
    return buffer.getvalue()


SOURCE_ID = re.compile(r"\d{8}_\d{6}_\d{6}_(csv|whatsapp|telegram)")


def source_dir(done: dict):
    return sources.SOURCES_DIR / done["source"]["id"]


def test_each_upload_becomes_a_source_of_its_own(web, tmp_path):
    client = web()
    upload_id, kept = upload(
        client,
        {
            "csv/alice/alice_0_1.csv": CSV.encode(),
            "csv/alice/users.json": b"{}",
            "csv/alice/photo.jpg": b"jpg",
            "csv/.DS_Store": b"",
            "csv/qq/qq_0_1.csv": CSV.encode(),
        },
    )
    assert kept == [1, 1, 0, 0, 1]
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    source = done["source"]
    assert SOURCE_ID.fullmatch(source["id"]) and source["id"].endswith("_csv")
    assert {key: value for key, value in source.items() if key not in ("id", "imported_at")} == {
        "type": "csv",
        "chats": 2,
        "first_at": "2026-01-01T10:00:00",
        "last_at": "2026-01-01T10:00:00",
        "demo": False,
        "in_profile": False,
    }
    assert (done["chats"], done["skipped"]) == (2, 0)
    assert sorted(path.name for path in (source_dir(done) / "alice").iterdir()) == [
        "alice_0_1.csv",
        "users.json",
    ]
    assert not (tmp_path / "uploads" / upload_id).exists()

    upload_id, _ = upload(client, {"alice/alice_2_3.csv": CSV.encode()})
    second = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert second["chats"] == 1 and second["source"]["id"] > source["id"]
    assert [item["id"] for item in client.get("/api/sources").json()] == [
        source["id"],
        second["source"]["id"],
    ]
    assert client.get("/api/build/check").json()["chats"] == {"count": 3}
    assert not (tmp_path / "csv").exists()


def test_an_upload_refused_during_a_build_finishes_after_it(web, monkeypatch):
    client = web()
    upload_id, _ = upload(client, {"alice/alice_0_1.csv": CSV.encode()})
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: True)
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "build_running"
    assert client.post("/api/data/uploads").json()["code"] == "build_running"
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: False)
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert [path.name for path in (source_dir(done) / "alice").iterdir()] == ["alice_0_1.csv"]


def test_a_zip_names_loose_chunks_after_itself_and_rejects_paths_out(web, tmp_path):
    client = web()
    upload_id, kept = upload(client, {"alice.zip": zipped({"alice_0_1.csv": CSV.encode(), "a.png": b""})})
    assert kept == [1]
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done["chats"] == 1 and (source_dir(done) / "alice" / "alice_0_1.csv").is_file()

    upload_id = client.post("/api/data/uploads").json()["id"]
    response = client.put(
        f"/api/data/uploads/{upload_id}/files",
        params={"path": "chats.zip"},
        content=zipped({"../../escape/x.csv": b""}),
    )
    assert response.json()["code"] == "upload_path_invalid"
    response = client.put(f"/api/data/uploads/{upload_id}/files", params={"path": "../x.csv"}, content=b"")
    assert response.json()["code"] == "upload_path_invalid"
    assert not (tmp_path / "escape").exists()
    # On Windows a drive anywhere in the path starts it again from that drive.
    response = client.put(
        f"/api/data/uploads/{upload_id}/files", params={"path": "chats/C:/escape/x.csv"}, content=b""
    )
    assert response.json()["code"] == "upload_path_invalid"


def test_chunks_outside_a_chat_folder_are_not_a_chat(web):
    client = web()
    upload_id, _ = upload(client, {"alice_0_1.csv": CSV.encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "upload_no_chats"
    upload_id, _ = upload(client, {"a/alice/x.csv": CSV.encode(), "b/alice/y.csv": CSV.encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "upload_duplicate_chat"
    assert client.get("/api/sources").json() == []


WHATSAPP = "2025/3/9 晚上7:10 - 林小雨: 周末去爬山吗\n2025/3/9 晚上7:11 - 陈默: 好啊\n"


@pytest.mark.parametrize("mode", ["plaintext", "encrypted"])
def test_whatsapp_exports_become_a_source_once_the_owner_is_named(web, owner_password, mode):
    client = web(mode)
    upload_id, kept = upload(
        client,
        {
            "export.zip": zipped({"chat.txt": WHATSAPP.encode(), "IMG-20250309-WA0001.jpg": b"jpg"}),
            "notes/readme.txt": b"not a chat",
        },
    )
    assert kept == [1, 1]
    done = f"/api/data/uploads/{upload_id}/done"
    # Nothing in the file names tells whose messages are the owner's.
    refused = client.post(done).json()
    assert (refused["code"], refused["names"]) == ("whatsapp_owner_unknown", ["林小雨", "陈默"])
    finished = client.post(done, json={"whatsapp_owner": "林小雨"}).json()
    assert (finished["source"]["type"], finished["chats"], finished["skipped"]) == ("whatsapp", 1, 0)
    chat = source_dir(finished) / "陈默"
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        assert chat_csv.read_chat(chat)["msg"].tolist() == ["周末去爬山吗", "好啊"]
        assert chat_csv.load_users_data(chat) == {"陈默": {"remark": "陈默"}}


def test_an_upload_of_two_kinds_of_source_is_refused(web):
    client = web()
    upload_id, _ = upload(
        client, {"export.zip": zipped({"chat.txt": WHATSAPP.encode()}), "alice/alice_0_1.csv": CSV.encode()}
    )
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "upload_mixed_sources"
    assert client.get("/api/sources").json() == []


def test_a_whatsapp_backup_waits_for_its_key(web, tmp_path):
    client = web()
    upload_id, _ = upload(client, {"Databases/msgstore.db.crypt15": b"\0" * 4096})
    done = f"/api/data/uploads/{upload_id}/done"
    assert client.post(done).json()["code"] == "whatsapp_key_missing"
    assert client.post(done, json={"whatsapp_key": "0" * 64}).json()["code"] == "whatsapp_key_wrong"
    # Still open for another key.
    assert (tmp_path / "uploads" / upload_id / "Databases" / "msgstore.db.crypt15").is_file()


def telegram_chat(chat_id: int, name: str, kind: str, *senders: tuple[int, str]) -> dict:
    """An export's chat, a message from each (user id, name) in turn."""
    messages = [
        {
            "id": index,
            "type": "message",
            "date": f"2025-01-01T10:0{index}:00",
            "from": sender,
            "from_id": f"user{user}",
            "text": f"消息 {index}",
        }
        for index, (user, sender) in enumerate(senders, start=1)
    ]
    return {"name": name, "type": kind, "id": chat_id, "messages": messages}


ME, LEO, AVA = (9, "我"), (11, "Leo"), (12, "Ava")


def test_telegram_exports_name_senders_by_account(web):
    client = web()
    leo = telegram_chat(11, "Leo", "personal_chat", LEO, ME)
    group = telegram_chat(30, "alice", "private_group", LEO, ME, AVA)
    upload_id, kept = upload(
        client,
        {
            "ChatExport_1/result.json": json.dumps(leo).encode(),
            "ChatExport_1/photos/a.jpg": b"jpg",
            "ChatExport_2.zip": zipped({"ChatExport_2/result.json": json.dumps(group).encode()}),
        },
    )
    assert kept == [1, 0, 1]
    # The owner is the one sender both chats share, Leo being the other side of his own chat.
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert (done["source"]["type"], done["chats"], done["skipped"]) == ("telegram", 2, 0)
    folder = source_dir(done)
    assert sorted(path.name for path in folder.iterdir() if path.is_dir()) == ["Leo", "alice"]
    rows = chat_csv.read_chat(folder / "Leo")
    assert rows[["talker", "is_sender"]].values.tolist() == [["user11", 0], ["user9", 1]]
    assert chat_csv.load_users_data(folder / "Leo") == {"user11": {"remark": "Leo"}}
    # A group has no one other side to name.
    assert chat_csv.load_users_data(folder / "alice") == {}


def test_a_telegram_group_export_asks_whose_messages_are_yours(web):
    client = web()
    group = telegram_chat(30, "爬山群", "private_group", LEO, ME, AVA, ME)
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(group).encode()})
    done = f"/api/data/uploads/{upload_id}/done"
    refused = client.post(done).json()
    assert (refused["code"], refused["names"]) == ("telegram_owner_unknown", ["我", "Leo", "Ava"])
    assert client.post(done, json={"telegram_owner": "我"}).json()["chats"] == 1


def test_an_account_export_keeps_the_one_to_one_chats_you_wrote_in(web):
    client = web()
    account = {
        "personal_information": {"user_id": 9, "first_name": "我"},
        "chats": {
            "about": "",
            "list": [
                telegram_chat(11, "Leo", "personal_chat", LEO, ME),
                telegram_chat(12, "Ava", "personal_chat", AVA),
                telegram_chat(30, "爬山群", "private_group", LEO, ME),
                telegram_chat(9, None, "saved_messages", ME),
            ],
        },
    }
    upload_id, _ = upload(client, {"DataExport/result.json": json.dumps(account).encode()})
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert (done["chats"], done["skipped"]) == (1, 2)
    upload_id, _ = upload(client, {"DataExport/result.json": json.dumps({"chats": {"list": []}}).encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "upload_no_chats"
    only_others = {**account, "chats": {"list": [telegram_chat(12, "Ava", "personal_chat", AVA)]}}
    upload_id, _ = upload(client, {"DataExport/result.json": json.dumps(only_others).encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "telegram_no_chats"


def test_a_telegram_message_without_its_time_is_left_out_and_a_broken_export_is_reported(web):
    client = web()
    leo = telegram_chat(11, "Leo", "personal_chat", LEO, ME, ME)
    del leo["messages"][1]["date"]
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(leo).encode()})
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert chat_csv.read_chat(source_dir(done) / "Leo")["msg"].tolist() == ["消息 1", "消息 3"]

    broken = {"name": "Leo", "type": "personal_chat", "id": 11, "messages": [1]}
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(broken).encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "telegram_unreadable"


def test_an_upload_that_fails_to_take_its_place_adds_nothing_and_can_finish_again(web, monkeypatch):
    client = web()
    rename = Path.rename

    def busy(self, target):
        if Path(target).parent == sources.SOURCES_DIR and not Path(target).name.startswith("."):
            raise OSError("busy")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", busy)
    upload_id, _ = upload(client, {"bob/bob_0_1.csv": CSV.encode()})
    with pytest.raises(OSError):
        client.post(f"/api/data/uploads/{upload_id}/done")
    assert list(sources.SOURCES_DIR.iterdir()) == []

    monkeypatch.setattr(Path, "rename", rename)
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done["chats"] == 1 and [path.name for path in sources.SOURCES_DIR.iterdir()] == [
        done["source"]["id"]
    ]


def test_an_encrypted_upload_stores_ciphertext_the_build_reads(web, owner_password):
    client = web("encrypted")
    upload_id, _ = upload(
        client, {"alice/alice_0_1.csv": CSV.encode(), "qq.zip": zipped({"qq/qq_0_1.csv": CSV.encode()})}
    )
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done["chats"] == 2
    stored = source_dir(done) / "qq" / "qq_0_1.csv.enc"
    assert stored.read_bytes().startswith(secure_storage.MAGIC)
    assert not (source_dir(done) / "alice" / "alice_0_1.csv").exists()
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        assert chat_csv.read_chat(source_dir(done) / "alice")["msg"].tolist() == ["你好"]


def test_a_web_build_reads_every_source(web, tmp_path, monkeypatch):
    client = web()
    # The chats of the config are for make-dataset.
    (tmp_path / "csv" / "bob").mkdir(parents=True)
    (tmp_path / "csv" / "bob" / "bob_0_1.csv").write_text(CSV)
    found = client.get("/api/build/check").json()
    assert found["chats"] == {"count": 0} and [p["code"] for p in found["problems"]] == ["chats_missing"]
    upload_id, _ = upload(client, {"alice/alice_0_1.csv": CSV.encode()})
    client.post(f"/api/data/uploads/{upload_id}/done")

    found = client.get("/api/build/check").json()
    assert found["problems"] == [] and found["chats"] == {"count": 1}

    spawned = []

    def spawn(self, run, args):
        spawned.append(args)
        return subprocess.Popen([sys.executable, "-c", ""])

    monkeypatch.setattr(profile_build.Builds, "spawn", spawn)
    body = {"purpose": "assistant", "consent": True}
    assert client.post("/api/build", json=body).status_code == 202
    assert "--csv-folder" not in spawned[0]
    assert client.delete("/api/data/uploaded").status_code in (404, 405)


def test_sources_are_listed_with_whether_the_profile_shown_used_them_and_removed(web, tmp_path, monkeypatch):
    client = web()
    ids = []
    for name in ("alice", "bob"):
        upload_id, _ = upload(client, {f"{name}/{name}_0_1.csv": CSV.encode()})
        ids.append(client.post(f"/api/data/uploads/{upload_id}/done").json()["source"]["id"])
    run = tmp_path / "runs" / "run"
    secure_storage.write_json(run / "people" / "manifest.json", {"sources": [ids[0]], "contacts": []})
    monkeypatch.setattr(profile_review.Runs, "run_dir", lambda self: run)
    listed = client.get("/api/sources").json()
    assert [(item["id"], item["in_profile"]) for item in listed] == [(ids[0], True), (ids[1], False)]
    assert set(listed[0]) == {"id", "type", "imported_at", "chats", "first_at", "last_at", "demo", "in_profile"}

    monkeypatch.setattr(profile_build.Builds, "running", lambda self: True)
    assert client.delete(f"/api/sources/{ids[0]}").json()["code"] == "build_running"
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: False)
    assert client.delete(f"/api/sources/{ids[0]}").json() == {"ok": True}
    assert [item["id"] for item in client.get("/api/sources").json()] == [ids[1]]
    assert client.get("/api/build/check").json()["chats"] == {"count": 1}
    for missing in (ids[0], "%2E%2E", ".staging"):
        assert client.delete(f"/api/sources/{missing}").json()["code"] == "source_not_found"


@pytest.mark.parametrize("size", [0, secure_storage.CHUNK_SIZE, 2 * secure_storage.CHUNK_SIZE + 7])
def test_a_file_written_in_pieces_reads_back_whole(web, tmp_path, owner_password, size):
    web("encrypted")
    data = bytes(range(256)) * (size // 256) + b"x" * (size % 256)
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        with secure_storage.open_write(tmp_path / "piece.bin") as output:
            for start in range(0, size, 300_001):
                output.write(data[start : start + 300_001])
        assert secure_storage.read_bytes(tmp_path / "piece.bin") == data
