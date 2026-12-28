import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from tests.fake_llm import FakeClient
from tests.harness_data import write_run
from tests.test_harness_chat import said, user
from weclone.core.inference.llm_client import LLMResponse
from weclone.core.inference.usage import UsageLimitReached
from weclone.data.agent.interaction_rhythm import DEFAULTS
from weclone.harness import knowledge, prompt, tasks
from weclone.harness.chat import ChatService, insert_message
from weclone.harness.clock import SimulatedClock, iso, utc
from weclone.harness.runtime import Harness
from weclone.prompts import harness as text
from weclone.server.app import create_app
from weclone.utils.config_models import HarnessArgs

ZONE = ZoneInfo("Asia/Shanghai")


def at(day, hour, minute=0, second=0):
    return datetime(2026, 1, day, hour, minute, second, tzinfo=ZONE)


def extracted(*episodes):
    """The extraction's answer: (summary, items) for each episode."""
    answer = {
        "episodes": [{"id": i, "summary": s, "items": items} for i, (s, items) in enumerate(episodes, 1)]
    }
    return LLMResponse(ok=True, text=json.dumps(answer, ensure_ascii=False), parsed_json=answer)


@pytest.fixture
def clone(tmp_path, storage):
    """A clone at 2026-01-10 20:00 in Shanghai whose night starts at 1 am (the built-in hours); `replies` and
    `dreams` are the answers of the reply and the background clients."""
    storage()
    replies: list = []
    dreams: list = []
    dream_client = FakeClient(lambda request: dreams.pop(0))
    runtime = Harness(
        HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"),
        clock=SimulatedClock(at(10, 20)),
        reply_client=FakeClient(lambda request: replies.pop(0)),
        dream_client=dream_client,
    )
    runtime.args.prompt.history_before_min_chars = 1
    registry = tmp_path / "contacts.json"
    knowledge.import_run(
        runtime.store,
        write_run(tmp_path / "run", registry),
        "c1",
        ZONE,
        runtime.now_iso(),
        registry,
        new_name="小明",
    )
    return runtime, replies, dreams, dream_client


def chat(runtime, replies, user_id, message, answer):
    replies.append(said(answer))
    return ChatService(runtime).chat(user_id, "c1", message)


def rows(runtime, sql, params=()):
    with runtime.store.connect(write=False) as db:
        return [dict(row) for row in db.execute(sql, params)]


def test_the_night_starts_at_the_longest_quiet_run_of_hours():
    assert tasks.dream_hour(DEFAULTS["hour_shares"], 0.005) == 1
    # 22:00 to 01:59 is one run across midnight.
    shares = [0.001, 0.001, *[0.05] * 20, 0.001, 0.001]
    assert tasks.dream_hour(shares, 0.005) == 22
    assert tasks.dream_hour([0.04] * 5 + [0.01] + [0.04] * 18, 0.005) == 5
    assert tasks.moments(utc(at(10, 20)), 1, ZONE) == (utc(at(10, 1)), utc(at(11, 1)))
    assert tasks.moments(utc(at(11, 1)), 1, ZONE) == (utc(at(11, 1)), utc(at(12, 1)))


def test_a_night_turns_the_days_chat_into_memory_used_once_it_leaves_the_recent_chat(clone):
    runtime, replies, dreams, dream_client = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "明天下午三点打球不", "好啊")
    clock = tasks.BodyClock(runtime, "c1")
    assert clock.tick() == utc(at(11, 1))

    runtime.clock.set(at(11, 1))
    dreams.append(
        extracted(
            (
                "<对方>约<我> 2026-01-11 下午三点打球",
                [
                    {
                        "type": "commitment",
                        "value": "<我>答应<对方> 2026-01-11 下午三点一起打球",
                        "sensitivity": "normal",
                        "msg": 1,
                    }
                ],
            )
        )
    )
    assert clock.tick() == utc(at(12, 1))
    sent = dream_client.sent[0].messages[0]["content"]
    assert sent.startswith(text.EXTRACTION_RULES)
    assert sent.endswith(
        "片段 1（2026-01-10 20:00 开始）\n[1] 20:00 <对方>：明天下午三点打球不\n[2] 20:00 <我>：好啊"
    )
    [episode] = rows(runtime, "SELECT * FROM chat_episodes")
    assert (episode["summary"], episode["summary_status"]) == ("对方约<我> 2026-01-11 下午三点打球", "ready")
    [memory] = rows(runtime, "SELECT * FROM memory_facts")
    asked = rows(runtime, "SELECT id FROM messages WHERE author='contact'")[0]["id"]
    assert memory["value"] == "<我>答应对方 2026-01-11 下午三点一起打球"
    assert (memory["source_message_id"], memory["evidence"]) == (asked, "明天下午三点打球不")
    [state] = rows(runtime, "SELECT * FROM user_character_states")
    assert state["last_dream_at"] == iso(at(11, 1))
    assert json.loads(state["state"])["recent_from"] == episode["start_at"]
    # Done twice, the night cuts nothing again.
    clock.tick()
    assert len(rows(runtime, "SELECT * FROM chat_episodes")) == 1 and len(dream_client.sent) == 1

    # While its chat is the recent raw chat, the memory stays out.
    service = ChatService(runtime)
    system = prompt.build(service.conversation("c1", uid), runtime.args.prompt).messages[0]["content"]
    assert "下午三点一起打球" not in system

    runtime.clock.set(at(11, 20))
    chat(runtime, replies, uid, "打得开心", "下次再约")
    runtime.clock.set(at(12, 1))
    dreams.append(extracted(("<对方>和<我>打完球约下次", [])))
    clock.tick()
    conversation = service.conversation("c1", uid)
    system = prompt.build(conversation, runtime.args.prompt).messages[0]["content"]
    assert "- 你答应对方 2026-01-11 下午三点一起打球（2026-01-10）" in system
    found = service.tools(conversation, prompt.build(conversation, runtime.args.prompt)).run(
        "recall", json.dumps({"keywords": ["打球"]})
    )
    assert found.startswith("- 对方约你 2026-01-11 下午三点打球（2026-01-10）")


def test_a_message_that_came_after_the_night_but_was_sent_before_it_is_tidied_the_next(clone):
    """WeClone was away: the message is read at the time it was sent, and the night after it came takes it."""
    runtime, replies, dreams, dream_client = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "明天打球不", "好啊")
    clock = tasks.BodyClock(runtime, "c1")
    runtime.clock.set(at(11, 1))
    dreams.append(extracted(("<对方>约<我>打球", [])))
    clock.tick()
    runtime.clock.set(at(11, 9))
    with runtime.store.connect() as db:
        insert_message(
            db,
            user_id=uid,
            character_id="c1",
            author="contact",
            content="改到周日吧",
            status="received",
            now=runtime.now_iso(),
            sent_at=iso(at(10, 23)),
        )
    runtime.clock.set(at(12, 1))
    dreams.append(extracted(("<对方>想改到周日", [])))
    clock.tick()
    assert "[1] 23:00 <对方>：改到周日吧" in dream_client.sent[-1].messages[0]["content"]
    assert [
        row["start_at"] for row in rows(runtime, "SELECT start_at FROM chat_episodes ORDER BY start_at")
    ] == [
        iso(at(10, 20)),
        iso(at(10, 23)),
    ]


def test_a_pair_chatting_at_night_is_tidied_once_quiet_in_one_episode(clone):
    runtime, replies, dreams, _ = clone
    uid = user(runtime, "P1")
    runtime.clock.set(at(11, 0, 55))
    chat(runtime, replies, uid, "还没睡？", "没呢")
    clock = tasks.BodyClock(runtime, "c1")
    runtime.clock.set(at(11, 1))
    assert clock.tick() == utc(at(11, 1, 5, 1))
    runtime.clock.set(at(11, 1, 3))
    chat(runtime, replies, uid, "早点睡", "嗯")
    runtime.clock.set(at(11, 1, 5, 1))
    assert clock.tick() == utc(at(11, 1, 13, 1))
    assert not rows(runtime, "SELECT * FROM chat_episodes")
    runtime.clock.set(at(11, 1, 13, 1))
    dreams.append(extracted(("<对方>催<我>早点睡", [])))
    clock.tick()
    [episode] = rows(runtime, "SELECT * FROM chat_episodes")
    assert (episode["start_at"], episode["end_at"]) == (iso(at(11, 0, 55)), iso(at(11, 1, 3)))


def test_a_failed_extraction_is_tried_again_then_fails_with_its_episodes(clone):
    runtime, replies, dreams, _ = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "在吗", "在")
    clock = tasks.BodyClock(runtime, "c1")
    for minute, status in ((0, "pending"), (10, "pending"), (20, "failed")):
        runtime.clock.set(at(11, 1, minute))
        dreams.append(extracted())
        wake = clock.tick()
        [job] = rows(runtime, "SELECT * FROM memory_jobs")
        assert job["status"] == status
    assert wake == utc(at(12, 1)) and job["attempts"] == 3
    assert rows(runtime, "SELECT summary_status FROM chat_episodes") == [{"summary_status": "failed"}]
    # The recent raw chat moved on all the same.
    assert rows(runtime, "SELECT last_dream_at FROM user_character_states") == [
        {"last_dream_at": iso(at(11, 1))}
    ]


def test_at_the_usage_limit_the_nights_jobs_wait_without_using_up_attempts(clone):
    runtime, replies, dreams, client = clone
    for contact in ("P1", "P2"):
        chat(runtime, replies, user(runtime, contact), "在吗", "在")
    answer = client.answer

    def refused(request):
        client.stopped = UsageLimitReached("limit")
        return LLMResponse(ok=False, error="limit")

    client.answer = refused
    clock = tasks.BodyClock(runtime, "c1")
    for hour in (1, 2, 3, 4):
        client.stopped = None
        runtime.clock.set(at(11, hour))
        wake = clock.tick()
        jobs = rows(runtime, "SELECT status, attempts, error_code FROM memory_jobs")
        assert jobs == [{"status": "pending", "attempts": 0, "error_code": "usage_limit"}] * 2
        assert wake == utc(at(11, hour + 1))
    # One request a try told of the limit; the other job's was not sent.
    assert len(client.sent) == 4

    client.answer, client.stopped = answer, None
    dreams += [extracted(("聊了两句", [])), extracted(("聊了两句", []))]
    runtime.clock.set(at(11, 5))
    clock.tick()
    assert rows(runtime, "SELECT DISTINCT status FROM memory_jobs") == [{"status": "succeeded"}]


def test_without_extraction_the_night_only_cuts(clone):
    runtime, replies, _, dream_client = clone
    runtime.args.memory.online_extraction = False
    chat(runtime, replies, user(runtime, "P1"), "在吗", "在")
    runtime.clock.set(at(11, 1))
    tasks.BodyClock(runtime, "c1").tick()
    assert rows(runtime, "SELECT summary_status FROM chat_episodes") == [{"summary_status": "skipped"}]
    assert not rows(runtime, "SELECT * FROM memory_jobs") and not dream_client.sent


def test_the_owner_reads_and_edits_the_memory_and_the_clock_runs_with_the_server(clone):
    runtime, replies, dreams, _ = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "在吗", "在")
    with runtime.store.connect() as db:
        db.execute(
            "INSERT INTO memory_jobs (id, job_type, user_id, character_id, payload, status, run_after, created_at, "
            "updated_at) VALUES ('j1', 'extract_episodes', ?, 'c1', '{\"episodes\":[]}', 'running', ?, ?, ?)",
            (uid, iso(at(12, 1)), runtime.now_iso(), runtime.now_iso()),
        )
    # Off, so that the clock the server starts leaves the job as the start left it.
    runtime.args.memory.online_extraction = False
    app = create_app(static_dir=runtime.store.path.parent / "no-static", harness=runtime)
    with TestClient(app) as http:
        http.headers["X-WeClone-Request"] = "1"
        http.post("/api/auth/setup", json={"password": "harness-test", "confirmation": "harness-test"})
        added = http.post(
            "/api/v1/memory/facts",
            json={
                "user_id": uid,
                "character_id": "c1",
                "subject_type": "user",
                "value": "对方怕冷",
                "sensitivity": "normal",
            },
        ).json()
        edited = http.patch(
            f"/api/v1/memory/facts/{added['id']}", json={"value": "我答应给对方带外套"}
        ).json()
        assert edited["value"] == "<我>答应给对方带外套"
        listed = http.get("/api/v1/memory/facts", params={"user_id": uid, "character_id": "c1"}).json()
        assert [m["value"] for m in listed] == ["<我>答应给对方带外套"]
        assert http.delete(f"/api/v1/memory/facts/{added['id']}").json() == {"ok": True}
        assert http.get("/api/v1/memory/facts", params={"user_id": uid, "character_id": "c1"}).json() == []
        assert http.delete(f"/api/v1/memory/facts/{added['id']}").status_code == 404
        status = http.get("/api/v1/memory/status", params={"character_id": "c1"}).json()
        assert status["next_dream_at"] == iso(at(11, 1))
        # A job a stopped server left running waits again once the server is back.
        assert [job["status"] for job in status["jobs"]] == ["pending"]


def test_with_extraction_off_a_waiting_job_waits(clone):
    runtime, replies, dreams, dream_client = clone
    chat(runtime, replies, user(runtime, "P1"), "在吗", "在")
    clock = tasks.BodyClock(runtime, "c1")
    runtime.clock.set(at(11, 1))
    dreams.append(extracted())
    clock.tick()
    runtime.args.memory.online_extraction = False
    runtime.clock.set(at(11, 1, 11))
    assert clock.tick() == utc(at(12, 1)) and len(dream_client.sent) == 1


def test_an_answer_of_the_wrong_form_fails_only_its_own_job(clone):
    runtime, replies, _, dream_client = clone
    dream_client.answer = lambda request: (
        extracted(("<对方>问<我>在不在", []))
        if "在吗" in request.messages[0]["content"]
        else LLMResponse(ok=True, parsed_json={"episodes": [{"id": [1], "summary": "坏的", "items": []}]})
    )
    chat(runtime, replies, user(runtime, "P1"), "在吗", "在")
    chat(runtime, replies, user(runtime, "P2"), "睡了没", "没")
    runtime.clock.set(at(11, 1))
    tasks.BodyClock(runtime, "c1").tick()
    jobs = rows(runtime, "SELECT status, attempts FROM memory_jobs ORDER BY status")
    assert jobs == [{"status": "pending", "attempts": 1}, {"status": "succeeded", "attempts": 1}]


def test_a_pair_that_speaks_again_before_its_tidy_up_is_left_alone(clone):
    runtime, replies, *_ = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "在吗", "在")
    runtime.clock.set(at(11, 1))
    chat(runtime, replies, uid, "还在吗", "在")
    assert tasks.BodyClock(runtime, "c1").dream_pair(uid) == utc(at(11, 1, 10, 1))
    assert not rows(runtime, "SELECT * FROM chat_episodes")
    assert rows(runtime, "SELECT last_dream_at FROM user_character_states") == [{"last_dream_at": None}]


def test_a_message_said_at_the_moment_of_a_tidy_up_goes_to_the_next(clone):
    runtime, replies, dreams, _ = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "在吗", "在")
    clock = tasks.BodyClock(runtime, "c1")
    runtime.clock.set(at(11, 1))
    dreams.append(extracted(("<对方>问<我>在不在", [])))
    clock.tick()
    chat(runtime, replies, uid, "这么晚还醒着", "嗯")
    runtime.clock.set(at(12, 1))
    dreams.append(extracted(("<对方>说<我>醒得晚", [])))
    clock.tick()
    starts = [r["start_at"] for r in rows(runtime, "SELECT start_at FROM chat_episodes ORDER BY start_at")]
    assert starts == [iso(at(10, 20)), iso(at(11, 1))]


def test_a_memory_cites_only_a_message_of_its_own_episode(clone):
    runtime, replies, dreams, _ = clone
    uid = user(runtime, "P1")
    chat(runtime, replies, uid, "周六爬山", "好")
    runtime.clock.set(at(10, 21))
    chat(runtime, replies, uid, "带水", "嗯")
    item = {"type": "commitment", "value": "<对方>和<我>周六爬山", "sensitivity": "normal", "msg": 1}
    dreams.append(extracted(("<对方>约<我>周六爬山", [item]), ("<对方>提醒<我>带水", [item])))
    runtime.clock.set(at(11, 1))
    tasks.BodyClock(runtime, "c1").tick()
    found = rows(runtime, "SELECT evidence FROM memory_facts ORDER BY evidence IS NULL")
    assert found == [{"evidence": "周六爬山"}, {"evidence": None}]


def test_a_job_interrupted_on_its_last_attempt_fails_when_the_server_starts(clone):
    runtime, replies, dreams, _ = clone
    chat(runtime, replies, user(runtime, "P1"), "在吗", "在")
    runtime.clock.set(at(11, 1))
    dreams.append(extracted())
    tasks.BodyClock(runtime, "c1").tick()
    with runtime.store.connect() as db:
        db.execute("UPDATE memory_jobs SET status='running', attempts=3")
    tasks.recover(runtime)
    assert rows(runtime, "SELECT status FROM memory_jobs") == [{"status": "failed"}]
    assert rows(runtime, "SELECT summary_status FROM chat_episodes") == [{"summary_status": "failed"}]


def test_another_time_zone_makes_another_library(tmp_path, storage):
    storage()
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    ids = {knowledge.build_library(run, "c1", zone, registry)[0] for zone in (ZONE, ZoneInfo("UTC"))}
    assert len(ids) == 2


def test_a_failed_write_back_counts_only_against_the_jobs_sent(clone, monkeypatch):
    runtime, replies, dreams, dream_client = clone
    chat(runtime, replies, user(runtime, "P1"), "在吗", "在")
    chat(runtime, replies, user(runtime, "P2"), "睡了没", "没")
    runtime.clock.set(at(11, 1))
    dreams += [extracted(("<对方>问<我>在不在", []))] * 2

    def broken(*args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(tasks.memory, "store", broken)
    with pytest.raises(sqlite3.OperationalError):
        tasks.BodyClock(runtime, "c1").tick()
    jobs = rows(runtime, "SELECT status, attempts FROM memory_jobs ORDER BY attempts")
    assert len(dream_client.sent) == 1
    assert jobs == [{"status": "pending", "attempts": 0}, {"status": "pending", "attempts": 1}]
