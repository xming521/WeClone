import json
import threading
from dataclasses import replace
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from tests.fake_llm import FakeClient
from tests.harness_data import KEYS, write_run
from weclone.core.inference.llm_client import LLMResponse
from weclone.data.agent import conclusions
from weclone.harness import characters, history, knowledge, prompt
from weclone.harness.chat import ChatService
from weclone.harness.clock import SimulatedClock
from weclone.harness.runtime import Harness
from weclone.server.app import create_app
from weclone.server.errors import ApiError
from weclone.utils.config_models import HarnessArgs

ZONE = ZoneInfo("Asia/Shanghai")


def said(text=None, calls=None):
    """A model answer: text, or tool calls as (name, arguments)."""
    tool_calls = [
        {"id": f"c{i}", "name": n, "arguments": json.dumps(a, ensure_ascii=False)}
        for i, (n, a) in enumerate(calls or [])
    ]
    message = None
    if tool_calls:
        message = {
            "role": "assistant",
            "content": None,
            "reasoning_content": "想想",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": c["arguments"]},
                }
                for c in tool_calls
            ],
        }
    return LLMResponse(
        ok=True,
        text=text,
        model="fake-model",
        tool_calls=tool_calls or None,
        message=message,
        metadata={
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "total_tokens": 110,
                "prompt_cache_hit_tokens": 60,
            }
        },
    )


@pytest.fixture
def clone(tmp_path, storage):
    """A clone with the test run imported, at 2026-01-10 20:00 in Shanghai; `script` is the model's answers."""
    storage()
    script: list = []
    client = FakeClient(lambda request: script.pop(0))
    runtime = Harness(
        HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"),
        clock=SimulatedClock(datetime(2026, 1, 10, 20, tzinfo=ZONE)),
        reply_client=client,
    )
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    knowledge.import_run(runtime.store, run, "c1", ZONE, runtime.now_iso(), registry, new_name="小明")
    return runtime, client, script


def user(runtime, contact=None, tier=None):
    with runtime.store.connect() as db:
        found = characters.create_user(db, runtime.now_iso(), nickname="测试", contact_key=KEYS.get(contact))
        if tier:
            characters.update_state(db, found["id"], "c1", {"disclosure_tier": tier}, runtime.now_iso())
    return found["id"]


def conversation(runtime, user_id, message="你好"):
    return ChatService(runtime).conversation("c1", user_id, message=message)


def test_the_prompt_holds_what_this_contact_may_know(clone):
    runtime, *_ = clone
    runtime.args.prompt.history_before_min_chars = 10
    built = prompt.build(conversation(runtime, user(runtime, "P1")), runtime.args.prompt)
    system = built.messages[0]["content"]
    assert system.startswith("现在你正在扮演小明在聊天软件聊天")
    # Block 4: the identity facts an acquaintance may know; the ID number is sensitive.
    assert "- 教育：你在北京读研究生（截至 2025-05）" in system and "身份证" not in system
    # Block 5: the relation and the facts about the contact; what was said about them behind their back stays out.
    assert "和你的关系：你的大学同学，常一起爬山" in system
    assert "- 计划：你和对方约好周六去爬山（截至 2025-05）" in system and "抠门" not in system
    # The older chats are quoted as examples; the newest day is the recent raw chat, as turns.
    assert "（2025-05-01 20:00）\n对方：最近在干嘛\n你：在北京读研呢\n你：天天写论文" in system
    assert built.messages[1:3] == [
        {"role": "user", "content": "（2025-05-03 09:00）\n泰山日出真好看"},
        {"role": "assistant", "content": "哈哈哈 下次还去"},
    ]
    turn = built.messages[-1]["content"]
    assert turn.startswith("【本轮信息】\n现在是 2026-01-10 周六 20:00。\n距上一条消息过了 252 天。")
    assert turn.endswith("对方的新消息：\n[20:00] 你好")
    assert built.shown == {"f-school", "f-job", "f-hike"}
    assert set(built.blocks) == set("1234567") and built.blocks["2"] == 0


def test_chat_runs_the_tools_and_stores_the_run(clone):
    runtime, client, script = clone
    app = create_app(static_dir=runtime.store.path.parent / "no-static", harness=runtime)
    http = TestClient(app)
    http.headers["X-WeClone-Request"] = "1"
    http.post("/api/auth/setup", json={"password": "harness-test", "confirmation": "harness-test"})
    contacts = http.get("/api/v1/contacts", params={"character_id": "c1"}).json()
    p1 = next(c for c in contacts if c["contact_id"] == "P1")
    assert p1["relation"] == "<我>的大学同学，常一起爬山" and p1["episodes"] == 3
    user_id = http.post("/api/v1/users", json={"nickname": "测试", "contact_key": p1["contact_key"]}).json()[
        "id"
    ]

    script += [said(calls=[("recall", {"keywords": ["爬山", "泰山"]})]), said("去啊\n\n几点")]
    reply = http.post(
        "/api/v1/chat", json={"user_id": user_id, "character_id": "c1", "message": "周末爬山不"}
    ).json()
    assert reply["status"] == "done" and [m["content"] for m in reply["messages"]] == ["去啊", "几点"]
    second = client.sent[1]
    # The assistant's tool-call message goes back whole, then what recall found for this contact.
    assert second.messages[-2]["reasoning_content"] == "想想"
    found = second.messages[-1]["content"]
    assert found == "- 对方和你聊了泰山日出，你喜欢B站的爬山视频（2025-05-03）[片段 E1]"
    assert second.tools and second.max_tokens is None and second.tool_choice == "auto"
    with runtime.store.connect(write=False) as db:
        run = dict(db.execute("SELECT * FROM reply_runs").fetchone())
    assert run["decision"] == "reply" and run["snapshot_id"] and run["prompt_version"] == "harness-2"
    assert json.loads(run["tool_calls"])[0]["keys"] == ["ES1"]
    assert json.loads(run["usage"])["cached_tokens"] == 120 and json.loads(run["input_message_ids"])

    # The next reply sees the last one as plain turns, without the tools.
    script.append(said("好"))
    http.post("/api/v1/chat", json={"user_id": user_id, "character_id": "c1", "message": "八点？"})
    assert client.sent[2].messages[-3:-1] == [
        {"role": "user", "content": "（2026-01-10 20:00）\n周末爬山不"},
        {"role": "assistant", "content": "去啊\n几点"},
    ]
    page = http.get("/api/v1/chat/messages", params={"user_id": user_id, "character_id": "c1"}).json()
    assert [m["author"] for m in page] == ["contact", "clone", "clone", "contact", "clone"]
    # A state edit that changes nothing gives the state back.
    state = http.patch(f"/api/v1/users/{user_id}/state", json={"character_id": "c1"}).json()
    assert state["disclosure_tier"] == "acquaintance"


def test_after_the_last_round_the_model_has_to_answer(clone):
    runtime, client, script = clone
    lookup = said(calls=[("search_chat", {"keywords": ["论文"]})])
    script += [lookup, lookup, said("忘了")]
    result = ChatService(runtime).chat(user(runtime, "P1"), "c1", "你论文写完没")
    assert result["status"] == "done"
    assert [r.tool_choice for r in client.sent] == ["auto", "auto", "none"]


def test_a_reply_handed_to_the_owner_sends_nothing(clone):
    runtime, client, script = clone
    script.append(said(calls=[("hand_to_owner", {"reason": "对方说出车祸了"})]))
    result = ChatService(runtime).chat(user(runtime, "P1"), "c1", "我出车祸了")
    assert result == {
        "run_id": result["run_id"],
        "status": "pending_approval",
        "handoff_reason": "对方说出车祸了",
        "messages": [],
    }
    assert len(client.sent) == 1


@pytest.mark.parametrize(
    "contact, tier, keywords, expected",
    [
        # A stranger gets nothing above public.
        (None, None, ["找工作"], None),
        # The contact a private fact came from sees it whatever its level, without its record; the one it talks
        # about sees neither.
        ("P2", None, ["抠门"], "- 看法：你觉得某人很抠门（截至 2025-06）"),
        ("P1", "close", ["抠门"], None),
        ("P3", "close", ["抠门"], "- 看法：你觉得某人很抠门（截至 2025-06）"),
    ],
)
def test_recall_shows_only_what_the_contact_may_see(clone, contact, tier, keywords, expected):
    runtime, *_ = clone
    conv = conversation(runtime, user(runtime, contact, tier))
    service = ChatService(runtime)
    tools = service.tools(conv, prompt.build(conv, runtime.args.prompt))
    result = tools.run("recall", json.dumps({"keywords": keywords}))
    assert result == (expected or "没有相关记录")


@pytest.mark.parametrize("review", ["rejected", "rewritten"])
def test_recall_does_not_bring_back_what_the_owner_rejected_or_rewrote(clone, review):
    runtime, *_ = clone
    user_id = user(runtime, "P1")

    def found():
        conv = conversation(runtime, user_id)
        # As when the fact did not fit in the prompt, where it would keep its records out by itself.
        tools = ChatService(runtime).tools(conv, prompt.build(conv, runtime.args.prompt))
        tools.shown = set()
        tools.run("recall", json.dumps({"keywords": ["研究生"]}))
        return tools.calls[-1]["keys"]

    def write(key, status, value=None):
        attr = "教育" if value else None
        with conclusions.connect() as db:
            db.execute(
                "INSERT INTO fact_reviews VALUES (?, 1, ?, ?, ?, NULL, '教育', '<我>在北京读研究生', ?, '[]', 1, ?)",
                (key, status, attr, value, json.dumps(["S1"]), runtime.now_iso()),
            )

    assert found() == ["f-school"]
    write("f-school", *(("rejected",) if review == "rejected" else ("approved", "<我>在上海上班")))
    assert found() == []


def test_a_record_behind_a_fact_the_owner_let_stand_is_still_found(clone):
    runtime, *_ = clone
    conv = conversation(runtime, user(runtime, "P1"))
    school = next(f for f in conv.facts if f.key == "f-school")
    conv.facts = [replace(school, status="rejected"), replace(school, key="f-study", value="<我>在读书")]
    tools = ChatService(runtime).tools(conv, prompt.build(conv, runtime.args.prompt))
    tools.shown = set()
    tools.run("recall", json.dumps({"keywords": ["研究生"]}))
    assert tools.calls[-1]["keys"] == ["S1"]


def test_a_relation_told_to_a_contact_about_someone_else_is_not_on_their_card(clone):
    runtime, *_ = clone
    built = prompt.build(conversation(runtime, user(runtime, "P2")), runtime.args.prompt)
    assert "抠门" not in built.system and "f-stingy" not in built.shown


def test_search_chat_and_open_episode_only_reach_this_contacts_chats(clone):
    runtime, *_ = clone
    runtime.args.prompt.history_before_min_chars = 10
    for contact, expected in (
        ("P1", "（2025-05-01 20:00）\n对方：最近在干嘛\n你：在北京读研呢\n你：天天写论文"),
        ("P2", "没有相关记录"),
    ):
        conv = conversation(runtime, user(runtime, contact))
        tools = ChatService(runtime).tools(conv, prompt.build(conv, runtime.args.prompt))
        assert tools.run("search_chat", json.dumps({"keywords": ["北京"]})) == expected
    conv = conversation(runtime, user(runtime, "P1"))
    tools = ChatService(runtime).tools(conv, prompt.build(conv, runtime.args.prompt))
    assert tools.run("open_episode", '{"handle": "E1"}') == "没有相关记录"
    tools.run("recall", json.dumps({"keywords": ["日出"]}))
    assert tools.run("open_episode", '{"handle": "[片段 E1]"}').endswith(
        "对方：泰山日出真好看\n你：哈哈哈 下次还去"
    )
    # Results over the reply's budget lose chat text first.
    tools.budget = 5
    assert tools.run("search_chat", json.dumps({"keywords": ["北京"]})) == "没有相关记录"


def episode(start, chars):
    return history.Episode(start, start, start, [history.Line("owner", "字" * chars, start)], online=False)


def test_the_recent_raw_chat_takes_whole_days_and_drops_the_older_half():
    days = [
        episode("2026-01-01T02:00:00.000+00:00", 600),
        episode("2026-01-02T02:00:00.000+00:00", 300),
        episode("2026-01-02T03:00:00.000+00:00", 300),
        episode("2026-01-03T02:00:00.000+00:00", 500),
    ]
    boundary = "2026-01-04T00:00:00.000+00:00"
    assert history.recent_start(days, boundary, timezone.utc, 1000, 4000) == days[1].start_at
    assert history.recent_start(days, boundary, timezone.utc, 1000, 1000) == days[2].start_at
    assert history.recent_start([], boundary, timezone.utc, 1000, 4000) == boundary
    assert history.trimmed_start(days, 2000) is None
    assert history.trimmed_start(days, 1000) == days[2].start_at


def test_online_chats_are_cut_where_they_went_quiet():
    rows = [
        {"id": str(i), "author": author, "content": "嗯", "created_at": at, "sent_at": None}
        for i, (author, at) in enumerate(
            [
                ("contact", "2026-01-01T12:00:00.000+00:00"),
                ("clone", "2026-01-01T12:09:00.000+00:00"),
                ("contact", "2026-01-01T12:20:00.000+00:00"),
            ]
        )
    ]
    assert [(e.key, len(e.lines)) for e in history.online(rows)] == [("0", 2), ("2", 1)]


def test_unbinding_moves_only_what_the_owner_left_at_the_default(clone):
    runtime, *_ = clone
    uid = user(runtime, "P1")
    now = runtime.now_iso()
    with runtime.store.connect() as db:
        characters.update_state(db, uid, "c1", {"reply_mode": "auto"}, now)
        characters.bind_contact(db, uid, None, now)
        state = characters.state(db, uid, "c1", now)
    assert (state["disclosure_tier"], state["reply_mode"]) == ("stranger", "auto")


def run_rows(runtime):
    with runtime.store.connect(write=False) as db:
        runs = [dict(r) for r in db.execute("SELECT status, error_code, tool_calls FROM reply_runs")]
        sent = [r["content"] for r in db.execute("SELECT content FROM messages WHERE author='clone'")]
    return runs, sent


def test_a_handle_that_names_nothing_finds_nothing_and_the_reply_goes_on(clone):
    runtime, client, script = clone
    script += [said(calls=[("open_episode", {"handle": "[]"})]), said("啥")]
    assert ChatService(runtime).chat(user(runtime, "P1"), "c1", "你看")["status"] == "done"
    assert client.sent[1].messages[-1]["content"] == "没有相关记录"


def test_an_answer_cut_off_is_not_sent(clone):
    runtime, _, script = clone
    script.append(LLMResponse(ok=True, text="半截回复还没", finish_reason="length"))
    with pytest.raises(ApiError, match="没有回出来"):
        ChatService(runtime).chat(user(runtime, "P1"), "c1", "在吗")
    runs, sent = run_rows(runtime)
    assert [(r["status"], r["error_code"]) for r in runs] == [("failed", "generation_failed")] and sent == []


def test_without_a_model_service_the_turn_is_kept_as_failed(clone, tmp_path):
    runtime, *_ = clone
    runtime.config_path = tmp_path / "settings.jsonc"
    runtime._given["reply"] = None
    with pytest.raises(ApiError) as raised:
        ChatService(runtime).chat(user(runtime, "P1"), "c1", "在吗")
    assert raised.value.code == "model_unavailable"
    runs, _ = run_rows(runtime)
    assert [(r["status"], r["error_code"]) for r in runs] == [("failed", "model_unavailable")]

    # On Codex, with no login to read: the owner is told to sign in to Codex instead.
    codex = {"command": "codex", "model": "m", "effort": "low", "sandbox": "read-only"}
    runtime.config_path.write_text(json.dumps({"codex_exec_args": codex}))
    with pytest.raises(ApiError) as raised:
        ChatService(runtime).chat(user(runtime, "P1"), "c1", "在吗")
    assert raised.value.code == "codex_unavailable"


def test_a_model_service_changed_in_the_settings_is_used_from_the_next_reply(clone, tmp_path):
    runtime, given, _ = clone
    assert runtime.reply_backend() == ("api", given)
    runtime.config_path = tmp_path / "service.jsonc"
    runtime._given["reply"] = None

    def service(key, **request):
        api = {"llm_api_key": key, "base_url": "https://api.example.com/v1", "model_name": "m"}
        distill = {"llm_provider": "api", **request}
        runtime.config_path.write_text(json.dumps({"make_dataset_args": api, "agent_distill_args": distill}))

    service("old")
    kind, first = runtime.reply_backend()
    assert kind == "api" and runtime.reply_backend()[1] is first and first.api_key == "old"
    service("new")
    assert runtime.reply_backend()[1].api_key == "new"
    # The request settings count as well, for replies and for the night's tidy-up.
    extra = {"thinking": {"type": "disabled"}}
    service(
        "new",
        reasoning_effort="low",
        extra_body=extra,
        structured_output="json_object",
        timeout=77,
        batch_size=2,
    )
    for client in (runtime.reply_backend()[1], runtime.dream_client()):
        assert (client.reasoning_effort, client.extra_body, client.structured_output) == (
            "low",
            extra,
            "json_object",
        )
        assert (client.timeout, client.max_workers) == (77, 2)
    # A reply under way goes on with the client it has.
    assert not first._closed


def test_an_episode_too_long_for_the_recent_raw_chat_leaves_its_start_to_search_chat(clone):
    runtime, client, script = clone
    uid, service = user(runtime, "P1"), ChatService(runtime)
    script += [said("嗯"), said("嗯")]
    service.chat(uid, "c1", "独角兽" + "啊" * 3992)
    runtime.clock.advance(60)
    service.chat(uid, "c1", "哦" * 4000)
    runtime.clock.advance(60)
    script += [said(calls=[("search_chat", {"keywords": ["独角兽"]})]), said("记得")]
    service.chat(uid, "c1", "还记得我说的吗")
    sent = client.sent[2].messages
    # Block 6: what comes between the system prompt and this turn (the list grows on with the tool round).
    shown = sent[1 : next(i for i, m in enumerate(sent) if str(m["content"]).startswith("【本轮信息】"))]
    assert sum(len(m["content"]) for m in shown) <= runtime.args.prompt.history_chars
    assert not any("独角兽" in m["content"] for m in shown)
    assert "对方：独角兽" in client.sent[3].messages[-1]["content"]


def test_a_long_episode_is_quoted_around_its_hit():
    lines = [
        history.Line("contact", f"第{i}句" + "嗯" * 20, f"2026-01-01T12:{i:02d}:00.000+00:00")
        for i in range(30)
    ]
    long = history.Episode("e", lines[0].at, lines[-1].at, lines, online=True)
    quoted = prompt.excerpt(long, timezone.utc, ["第15句"], 120)
    assert quoted.splitlines()[1] == "……" and "第15句" in quoted and len(quoted) <= 120
    assert prompt.excerpt(long, timezone.utc, [], 10_000) == prompt.episode_text(long, timezone.utc)


def test_a_message_sent_during_a_reply_waits_for_it(clone):
    runtime, _, _ = clone
    started, release = threading.Event(), threading.Event()

    def answer(request):
        if not started.is_set():
            started.set()
            release.wait(5)
            return said("第一轮")
        return said("第二轮")

    runtime._given["reply"] = FakeClient(answer)
    uid, service = user(runtime, "P1"), ChatService(runtime)
    first = threading.Thread(target=service.chat, args=(uid, "c1", "第一条"))
    first.start()
    started.wait(5)
    second = threading.Thread(target=service.chat, args=(uid, "c1", "第二条"))
    second.start()
    second.join(0.3)
    release.set()
    first.join(5)
    second.join(5)
    with runtime.store.connect(write=False) as db:
        order = [r["content"] for r in db.execute("SELECT content FROM messages ORDER BY sequence_no")]
    assert order == ["第一条", "第一轮", "第二条", "第二轮"]
