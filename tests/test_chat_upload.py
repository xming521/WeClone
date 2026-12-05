import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from weclone.data import chat_csv
from weclone.data.agent import profile_pipeline as pipeline
from weclone.server import chat_upload, profile_build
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


def test_an_upload_replaces_the_chats_uploaded_before_from_its_source(web, tmp_path):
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
    assert done == {"chats": 2, "skipped": 0, "sources": {"csv": 2}}
    uploaded = tmp_path / "uploaded"
    assert sorted(path.name for path in (uploaded / "alice").iterdir()) == ["alice_0_1.csv", "users.json"]
    assert not (tmp_path / "uploads" / upload_id).exists()

    upload_id, _ = upload(client, {"alice/alice_2_3.csv": CSV.encode()})
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done == {"chats": 1, "skipped": 0, "sources": {"csv": 1}}
    assert [path.name for path in uploaded.iterdir() if path.is_dir()] == ["alice"]
    assert [path.name for path in (uploaded / "alice").iterdir()] == ["alice_2_3.csv"]
    assert not (tmp_path / "csv").exists()


def test_an_upload_refused_during_a_build_finishes_after_it(web, tmp_path, monkeypatch):
    client = web()
    upload_id, _ = upload(client, {"alice/alice_0_1.csv": CSV.encode()})
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: True)
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "build_running"
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: False)
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["chats"] == 1
    assert [path.name for path in (tmp_path / "uploaded" / "alice").iterdir()] == ["alice_0_1.csv"]


def test_a_zip_names_loose_chunks_after_itself_and_rejects_paths_out(web, tmp_path):
    client = web()
    upload_id, kept = upload(client, {"alice.zip": zipped({"alice_0_1.csv": CSV.encode(), "a.png": b""})})
    assert kept == [1]
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["chats"] == 1
    assert (tmp_path / "uploaded" / "alice" / "alice_0_1.csv").is_file()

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


WHATSAPP = "2025/3/9 晚上7:10 - 林小雨: 周末去爬山吗\n2025/3/9 晚上7:11 - 陈默: 好啊\n"


@pytest.mark.parametrize("mode", ["plaintext", "encrypted"])
def test_whatsapp_exports_become_chats_once_the_owner_is_named(web, tmp_path, owner_password, mode):
    client = web(mode)
    upload_id, kept = upload(
        client,
        {
            "export.zip": zipped({"chat.txt": WHATSAPP.encode(), "IMG-20250309-WA0001.jpg": b"jpg"}),
            "notes/readme.txt": b"not a chat",
            "alice/alice_0_1.csv": CSV.encode(),
        },
    )
    assert kept == [1, 1, 1]
    done = f"/api/data/uploads/{upload_id}/done"
    # Nothing in the file names tells whose messages are the owner's.
    refused = client.post(done).json()
    assert (refused["code"], refused["names"]) == ("whatsapp_owner_unknown", ["林小雨", "陈默"])
    assert client.post(done, json={"whatsapp_owner": "林小雨"}).json() == {
        "chats": 2,
        "skipped": 0,
        "sources": {"csv": 1, "whatsapp": 1},
    }
    chat = tmp_path / "uploaded" / "陈默"
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        [csv_file] = [path for path in chat_csv.list_csv_files(tmp_path / "uploaded") if "陈默" in path]
        assert chat_csv.read_csv(csv_file)["msg"].tolist() == ["周末去爬山吗", "好啊"]
        assert chat_csv.load_users_data(chat) == {"陈默": {"remark": "陈默"}}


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


def test_telegram_exports_become_chats_beside_the_other_sources(web, tmp_path):
    client = web()
    upload_id, _ = upload(client, {"alice/alice_0_1.csv": CSV.encode()})
    client.post(f"/api/data/uploads/{upload_id}/done")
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
    assert done == {"chats": 2, "skipped": 0, "sources": {"csv": 1, "telegram": 2}}
    uploaded = tmp_path / "uploaded"
    assert sorted(path.name for path in uploaded.iterdir() if path.is_dir()) == [
        "Leo",
        "alice",
        "alice (Telegram)",
    ]
    rows = chat_csv.read_csv(uploaded / "Leo" / "telegram.csv")
    assert rows[["talker", "is_sender"]].values.tolist() == [["Leo", 0], ["我", 1]]

    # Another CSV upload leaves the Telegram chats where they are.
    upload_id, _ = upload(client, {"bob/bob_0_1.csv": CSV.encode()})
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done["sources"] == {"csv": 1, "telegram": 2}
    assert sorted(path.name for path in uploaded.iterdir() if path.is_dir()) == [
        "Leo",
        "alice (Telegram)",
        "bob",
    ]


def test_a_telegram_group_export_asks_whose_messages_are_yours(web):
    client = web()
    group = telegram_chat(30, "爬山群", "private_group", LEO, ME, AVA, ME)
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(group).encode()})
    done = f"/api/data/uploads/{upload_id}/done"
    refused = client.post(done).json()
    assert (refused["code"], refused["names"]) == ("telegram_owner_unknown", ["我", "Leo", "Ava"])
    assert client.post(done, json={"telegram_owner": "我"}).json()["chats"] == 1


def test_an_account_export_keeps_the_one_to_one_chats_you_wrote_in(web, tmp_path):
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


def test_a_telegram_message_without_its_time_is_left_out_and_a_broken_export_is_reported(web, tmp_path):
    client = web()
    leo = telegram_chat(11, "Leo", "personal_chat", LEO, ME, ME)
    del leo["messages"][1]["date"]
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(leo).encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["chats"] == 1
    rows = chat_csv.read_csv(tmp_path / "uploaded" / "Leo" / "telegram.csv")
    assert rows["msg"].tolist() == ["消息 1", "消息 3"]

    broken = {"name": "Leo", "type": "personal_chat", "id": 11, "messages": [1]}
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(broken).encode()})
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["code"] == "telegram_unreadable"


def test_an_upload_that_fails_to_take_its_place_keeps_the_chats_before_and_can_finish_again(
    web, tmp_path, monkeypatch
):
    client = web()
    leo = telegram_chat(11, "Leo", "personal_chat", LEO, ME)
    upload_id, _ = upload(client, {"ChatExport/result.json": json.dumps(leo).encode()})
    client.post(f"/api/data/uploads/{upload_id}/done")
    rename = Path.rename

    def busy(self, target):
        if self.name == ".placed":
            raise OSError("busy")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", busy)
    upload_id, _ = upload(client, {"bob/bob_0_1.csv": CSV.encode()})
    with pytest.raises(OSError):
        client.post(f"/api/data/uploads/{upload_id}/done")
    uploaded = tmp_path / "uploaded"
    assert [path.name for path in uploaded.iterdir() if path.is_dir()] == ["Leo"]
    assert (uploaded / "Leo" / "telegram.csv").is_file()

    monkeypatch.setattr(Path, "rename", rename)
    done = client.post(f"/api/data/uploads/{upload_id}/done").json()
    assert done == {"chats": 1, "skipped": 0, "sources": {"telegram": 1, "csv": 1}}
    assert sorted(path.name for path in uploaded.iterdir() if path.is_dir()) == ["Leo", "bob"]


def test_an_encrypted_upload_stores_ciphertext_the_build_reads(web, tmp_path, owner_password):
    client = web("encrypted")
    upload_id, _ = upload(
        client, {"alice/alice_0_1.csv": CSV.encode(), "qq.zip": zipped({"qq/qq_0_1.csv": CSV.encode()})}
    )
    assert client.post(f"/api/data/uploads/{upload_id}/done").json()["chats"] == 2
    stored = tmp_path / "uploaded" / "qq" / "qq_0_1.csv.enc"
    assert stored.read_bytes().startswith(secure_storage.MAGIC)
    assert not (tmp_path / "uploaded" / "alice" / "alice_0_1.csv").exists()
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        files = chat_csv.list_csv_files(tmp_path / "uploaded")
        assert len(files) == 2 and chat_csv.read_csv(files[0])["msg"].tolist() == ["你好"]


def test_a_web_build_reads_only_the_uploaded_chats(web, tmp_path, monkeypatch):
    client = web()
    # The chats of the config are for the command line.
    (tmp_path / "csv" / "bob").mkdir(parents=True)
    (tmp_path / "csv" / "bob" / "bob_0_1.csv").write_text(CSV)
    found = client.get("/api/build/check").json()
    assert found["chats"]["count"] == 0 and [p["code"] for p in found["problems"]] == ["chats_missing"]
    upload_id, _ = upload(client, {"alice/alice_0_1.csv": CSV.encode()})
    client.post(f"/api/data/uploads/{upload_id}/done")

    found = client.get("/api/build/check").json()
    assert found["problems"] == []
    assert found["chats"] == {
        "platform": "chat",
        "folder": str(pipeline.UPLOAD_DIR),
        "count": 1,
    }

    spawned = []

    def spawn(self, run, args):
        spawned.append(args)
        return subprocess.Popen([sys.executable, "-c", ""])

    monkeypatch.setattr(profile_build.Builds, "spawn", spawn)
    body = {"purpose": "assistant", "consent": True}
    assert client.post("/api/build", json=body).status_code == 202
    assert spawned[0][-2:] == ["--csv-folder", str(pipeline.UPLOAD_DIR)]
    # A new build clears the chats uploaded for the one before, which a running build still reads.
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: True)
    assert client.delete("/api/data/uploaded").json()["code"] == "build_running"
    monkeypatch.setattr(profile_build.Builds, "running", lambda self: False)
    assert client.delete("/api/data/uploaded").json() == {"ok": True}
    assert client.get("/api/build/check").json()["chats"]["count"] == 0


@pytest.mark.parametrize("size", [0, secure_storage.CHUNK_SIZE, 2 * secure_storage.CHUNK_SIZE + 7])
def test_a_file_written_in_pieces_reads_back_whole(web, tmp_path, owner_password, size):
    web("encrypted")
    data = bytes(range(256)) * (size // 256) + b"x" * (size % 256)
    with secure_storage.use_key(secure_storage.unlock_key(owner_password["password"])):
        with secure_storage.open_write(tmp_path / "piece.bin") as output:
            for start in range(0, size, 300_001):
                output.write(data[start : start + 300_001])
        assert secure_storage.read_bytes(tmp_path / "piece.bin") == data
