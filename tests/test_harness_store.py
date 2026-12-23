import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from filelock import FileLock

from weclone.harness import characters, clock
from weclone.harness.clock import SimulatedClock, iso, parse, utc
from weclone.harness.db import HarnessStore, migrate, migrations
from weclone.harness.runtime import Harness
from weclone.server.app import create_app
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs


def harness(tmp_path, **kwargs):
    return Harness(HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"), **kwargs)


def test_the_schema_is_made_once_and_migrations_run_in_order(tmp_path, storage):
    storage()
    store = HarnessStore(tmp_path / "harness")
    for _ in range(2):
        with store.connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == len(migrations())
            assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with store.connect() as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "characters", "messages", "reply_runs", "memory_jobs", "knowledge_snapshots"} <= tables


def test_concurrent_writers_never_reuse_a_number(tmp_path, storage):
    storage()
    store = HarnessStore(tmp_path / "harness")
    with store.connect() as db:
        character = characters.create_character(db, "B", "t")
        user = characters.create_user(db, "t")

    def write():
        for _ in range(20):
            with store.connect() as db:
                number = db.execute("SELECT COALESCE(MAX(sequence_no), 0) + 1 FROM messages").fetchone()[0]
                db.execute(
                    "INSERT INTO messages (id, user_id, character_id, sequence_no, content, author, status, "
                    "created_at) VALUES (lower(hex(randomblob(16))), ?, ?, ?, '', 'contact', 'received', 't')",
                    (user["id"], character["id"], number),
                )

    threads = [threading.Thread(target=write) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with store.connect(write=False) as db:
        numbers = [row[0] for row in db.execute("SELECT sequence_no FROM messages ORDER BY sequence_no")]
    assert numbers == list(range(1, 81))


def test_in_encrypted_mode_the_database_is_ciphertext_and_survives_a_restart(tmp_path, storage):
    storage("encrypted")
    secure_storage.ensure_initialized("harness-test")
    try:
        store = HarnessStore(tmp_path / "harness")
        with store.connect() as db:
            characters.create_character(db, "小明", "t")
        stored = secure_storage.encrypted_path(store.path)
        assert (
            stored.read_bytes().startswith(secure_storage.MAGIC)
            and "小明".encode() not in stored.read_bytes()
        )
        with HarnessStore(tmp_path / "harness").connect(write=False) as db:
            assert [row["name"] for row in characters.list_characters(db)] == ["小明"]
    finally:
        secure_storage.lock()


def test_times_are_utc_strings_that_sort_as_times_do():
    clock = SimulatedClock(datetime(2026, 1, 1, 8, tzinfo=timezone.utc))
    first = iso(clock.now())
    clock.advance(0.5)
    assert first == "2026-01-01T08:00:00.000+00:00" and iso(clock.now()) > first
    zone = timezone(timedelta(hours=8))
    # Chat exports carry the owner's local time.
    assert parse("2026-01-01T16:00:00", zone) == utc(datetime(2026, 1, 1, 8))


def test_the_harness_routes_are_served_before_the_catch_all(tmp_path, storage):
    storage()
    runtime = harness(tmp_path)
    with runtime.store.connect() as db:
        character = characters.create_character(db, "B", runtime.now_iso())
    client = TestClient(create_app(static_dir=tmp_path / "no-static", harness=runtime))
    client.headers["X-WeClone-Request"] = "1"
    assert client.get("/api/v1/characters").status_code == 401
    password = {"password": "harness-test", "confirmation": "harness-test"}
    assert client.post("/api/auth/setup", json=password).status_code == 200
    assert [c["name"] for c in client.get("/api/v1/characters").json()] == ["B"]
    edited = client.patch(
        f"/api/v1/characters/{character['id']}",
        json={"owner_rules": "借钱一律说没钱", "model_config": {"temperature": 0.7}},
    ).json()
    assert edited["owner_rules"] == "借钱一律说没钱" and edited["model_config"] == {"temperature": 0.7}
    assert (
        client.patch("/api/v1/characters/missing", json={"name": "C"}).json()["code"] == "character_not_found"
    )
    assert client.get("/api/v1/nothing").json()["code"] == "api_not_found"


def test_the_machines_zone_keeps_its_summer_time(tmp_path, monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    link = tmp_path / "localtime"
    link.symlink_to("/usr/share/zoneinfo/America/New_York")
    zone = clock.machine_zone(link)
    summer = datetime(2026, 7, 15, 6, tzinfo=timezone.utc).astimezone(zone)
    assert summer.hour == 2
    monkeypatch.setenv("TZ", ":Europe/Berlin")
    assert str(clock.machine_zone(link)) == "Europe/Berlin"


def test_a_new_file_opened_by_two_processes_at_once_is_migrated_once(tmp_path):
    path, lock = tmp_path / "h.sqlite3", tmp_path / "h.lock"
    late, errors = sqlite3.connect(path, check_same_thread=False), []

    def open_late():
        try:
            migrate(late, lock)
        except Exception as exc:
            errors.append(exc)

    with FileLock(str(lock)):
        # The late one has read version 0 and waits while the early one migrates.
        thread = threading.Thread(target=open_late)
        thread.start()
        time.sleep(0.2)
        early = sqlite3.connect(path)
        for number, script in migrations():
            early.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
    thread.join()
    assert errors == []


def test_a_clone_goes_on_after_a_restart_in_encrypted_mode(tmp_path, storage):
    """Its data key is kept on this machine once there is a clone, and stays good after a password change."""
    storage("encrypted")
    body = {"password": "harness-test", "confirmation": "harness-test"}

    def server(runtime):
        client = TestClient(create_app(static_dir=tmp_path / "no-static", harness=runtime))
        client.headers["X-WeClone-Request"] = "1"
        return client

    def sign_in(http, password="harness-test"):
        assert http.post("/api/auth/login", json={"password": password}).status_code == 200

    def restarted():
        secure_storage.lock()
        return secure_storage.use_kept_key()

    try:
        runtime = harness(tmp_path)
        with server(runtime) as http:
            assert http.post("/api/auth/setup", json=body).status_code == 200
            assert http.get("/api/v1/characters").json() == []
            sign_in(http)
            # No clone yet: nothing is kept.
            assert not runtime.serving and not list(secure_storage.KEYS_DIR.iterdir())
        secure_storage.unlock("harness-test")
        with runtime.store.connect() as db:
            characters.create_character(db, "小明", runtime.now_iso())
        assert not restarted()

        with server(runtime) as http:
            assert not runtime.serving
            sign_in(http)
            wait_until(lambda: runtime.serving)
            [kept] = secure_storage.KEYS_DIR.iterdir()
            assert kept.stat().st_mode & 0o777 == 0o600
            changed = {"old_password": "harness-test", "password": "another", "confirmation": "another"}
            assert http.post("/api/auth/password", json=changed).status_code == 200
            assert secure_storage.is_unlocked()
            http.post("/api/auth/logout")
            assert secure_storage.is_unlocked() and http.get("/api/v1/characters").status_code == 401
        assert not runtime.serving

        assert restarted()
        with server(runtime):
            assert runtime.serving
            # Reset by another process: the old key no longer fits, and the clones start over.
            secure_storage.reset_password("third")
            secure_storage.lock()
            wait_until(lambda: not runtime.serving)
        assert not restarted()
        with server(runtime) as http:
            sign_in(http, "third")
            assert http.get("/api/v1/characters").json() == [] and not restarted()
    finally:
        secure_storage.lock()


def test_of_two_servers_on_the_same_data_one_runs_the_clones(tmp_path, storage):
    storage()
    first, second = harness(tmp_path), harness(tmp_path)
    with first.store.connect() as db:
        characters.create_character(db, "B", first.now_iso())
    one, other = (
        TestClient(create_app(static_dir=tmp_path / "no-static", harness=runtime)) for runtime in (first, second)
    )
    with other:
        with one:
            assert second.serving and not first.serving
    one.__enter__()
    with other:
        assert first.serving and not second.serving
        one.__exit__(None, None, None)
        wait_until(lambda: second.serving)


def wait_until(true, seconds=5):
    deadline = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < deadline
        time.sleep(0.05)
