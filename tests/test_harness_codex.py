"""The codex backend against a real `codex app-server`, whose model is a local fake of the Responses API."""

import json
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests.fake_responses import FakeResponses, answer, call, model_input, stall, tool_names
from tests.harness_data import KEYS, write_run
from tests.test_harness_interaction import Connected, event, go, run_row
from weclone.core.inference.usage import UsageLimitReached
from weclone.harness import characters, knowledge
from weclone.harness.channels import registry
from weclone.harness.chat import ChatService
from weclone.harness.clock import SimulatedClock
from weclone.harness.codex import CodexReplier
from weclone.harness.interaction.runs import Interaction
from weclone.harness.runtime import Harness
from weclone.prompts import harness as text
from weclone.server.errors import ApiError
from weclone.utils.config_models import HarnessArgs

pytestmark = pytest.mark.skipif(shutil.which("codex") is None, reason="needs the codex CLI")
ZONE = ZoneInfo("Asia/Shanghai")


def codex_settings(**changes):
    """Settings whose model service is Codex, as the settings page writes them."""
    codex = {"command": "codex", "model": "gpt-6.2-sol", "effort": "low", "sandbox": "read-only"}
    return {"agent_distill_args": {"llm_provider": "codex_exec"}, "codex_exec_args": {**codex, **changes}}


@pytest.fixture
def clone(tmp_path, storage, monkeypatch):
    """A clone replying through codex, logged in to a provider that is the fake; `built` gets each prompt the
    backend is asked with."""
    storage(extra=codex_settings())
    fake = FakeResponses()
    home = Path(os.environ["CODEX_HOME"])
    (home / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "sk-test"}))
    (home / "config.toml").write_text(
        f'model_provider = "fake"\n[model_providers.fake]\nname = "fake"\nbase_url = "{fake.url}"\n'
        'wire_api = "responses"\n'
    )
    runtime = Harness(
        HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"),
        clock=SimulatedClock(datetime(2026, 1, 10, 20, tzinfo=ZONE)),
    )
    registry_path = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry_path)
    knowledge.import_run(runtime.store, run, "c1", ZONE, runtime.now_iso(), registry_path, new_name="小明")
    built = []
    generate = CodexReplier.generate

    def record(self, key, prompt, *args, **kwargs):
        built.append(prompt)
        return generate(self, key, prompt, *args, **kwargs)

    monkeypatch.setattr(CodexReplier, "generate", record)
    yield runtime, fake, built
    runtime.close()
    fake.close()


def replier(runtime):
    kind, backend = runtime.reply_backend()
    assert kind == "codex"
    return backend


def web_user(runtime):
    with runtime.store.connect() as db:
        return characters.create_user(db, runtime.now_iso(), nickname="测试", contact_key=KEYS["P1"])["id"]


def last_run(runtime):
    with runtime.store.connect(write=False) as db:
        return dict(
            db.execute("SELECT * FROM reply_runs ORDER BY created_at DESC, rowid DESC LIMIT 1").fetchone()
        )


def test_the_model_sees_blocks_1_to_6_as_the_api_backend_builds_them(clone):
    runtime, fake, built = clone
    service, user = ChatService(runtime), web_user(runtime)
    fake.script += [call("recall", keywords=["爬山"]), answer("去啊\n几点")]
    first = service.chat(user, "c1", "周末爬山不")
    assert first["status"] == "done" and [m["content"] for m in first["messages"]] == ["去啊", "几点"]
    run = last_run(runtime)
    assert (
        json.loads(run["usage"])["cached_tokens"] == 80
        and json.loads(run["tool_calls"])[0]["name"] == "recall"
    )

    fake.script.append(answer("好"))
    service.chat(user, "c1", "八点？")
    # The last reply's block 7 and tool calls were taken back; what was said then is in block 6 now.
    prompt = built[-1]
    assert prompt.history[-2:] == [
        {"role": "user", "content": "（2026-01-10 20:00）\n周末爬山不"},
        {"role": "assistant", "content": "去啊\n几点"},
    ]
    assert model_input(fake.requests[-1]) == [
        ("message", "developer", prompt.system),
        *[("message", m["role"], m["content"]) for m in prompt.history],
        ("message", "user", prompt.turn),
    ]
    # The api backend sends the same blocks.
    assert prompt.messages == [
        {"role": "system", "content": prompt.system},
        *prompt.history,
        {"role": "user", "content": prompt.turn},
    ]
    assert len({r["prompt_cache_key"] for r in fake.requests}) == 1
    assert tool_names(fake.requests[-1]) == [
        "message_user.request_user_input",
        *[f"functions.{tool['function']['name']}" for tool in text.TOOLS],
    ]

    # Rules changed: blocks 1-5 are not the thread's start any more, so a new thread holds them.
    with runtime.store.connect() as db:
        characters.update_character(db, "c1", {"owner_rules": "借钱就说要考虑"}, runtime.now_iso())
    fake.script.append(answer("嗯"))
    service.chat(user, "c1", "那说定了")
    assert fake.requests[-1]["prompt_cache_key"] != fake.requests[0]["prompt_cache_key"]
    assert model_input(fake.requests[-1])[0] == ("message", "developer", built[-1].system)
    assert len(replier(runtime).threads) == 1


def test_a_model_chosen_in_the_settings_is_used_from_the_next_reply(clone, storage):
    runtime, fake, _ = clone
    service, user = ChatService(runtime), web_user(runtime)
    fake.script += [answer("在"), answer("嗯"), answer("好")]
    service.chat(user, "c1", "在吗")
    server = replier(runtime).server
    storage(extra=codex_settings(effort="high"))
    service.chat(user, "c1", "吃了吗")
    storage(extra=codex_settings(effort="high", model="gpt-6.2-astra"))
    service.chat(user, "c1", "出来玩")
    asked = [(request["model"], request["reasoning"]["effort"]) for request in fake.requests]
    assert asked == [("gpt-6.2-sol", "low"), ("gpt-6.2-sol", "high"), ("gpt-6.2-astra", "high")]
    # Only another model opens another thread, on the same app-server.
    keys = [request["prompt_cache_key"] for request in fake.requests]
    assert keys[0] == keys[1] != keys[2]
    assert replier(runtime).server is server and len(replier(runtime).threads) == 1


def test_the_night_is_tidied_on_codex_too(clone):
    runtime, *_ = clone
    client = runtime.dream_client()
    assert (client.provider, client.model, client.effort) == ("codex_exec", "gpt-6.2-sol", "low")
    assert runtime.dream_client() is client
    # A client that met the usage limit sends nothing more: the next night gets another.
    client.limit = UsageLimitReached("limit")
    assert runtime.dream_client() is not client


def test_calls_past_the_limit_are_not_run_and_a_handoff_ends_the_reply(clone):
    runtime, fake, _ = clone
    service, user = ChatService(runtime), web_user(runtime)
    fake.script += [
        call("recall", keywords=["论文"]),
        call("search_chat", keywords=["论文"]),
        call("recall", keywords=["毕业"]),
        answer("记不清了"),
    ]
    reply = service.chat(user, "c1", "你论文写完没")
    assert [m["content"] for m in reply["messages"]] == ["记不清了"]
    assert [c["name"] for c in json.loads(last_run(runtime)["tool_calls"])] == ["recall", "search_chat"]
    assert model_input(fake.requests[3])[-1] == ("function_call_output", None, text.NO_MORE_TOOLS)

    fake.script += [call("hand_to_owner", reason="对方说出车祸了"), answer("不该发出去")]
    handed = service.chat(user, "c1", "我出车祸了")
    assert handed["status"] == "pending_approval" and handed["handoff_reason"] == "对方说出车祸了"
    assert handed["messages"] == []


def test_a_new_message_stops_the_turn_and_the_reply_is_made_again(clone):
    runtime, fake, _ = clone
    with runtime.store.connect() as db:
        channel, _ = registry.create(db, "c1", "我的 QQ", runtime.now_iso())
        user = characters.create_user(
            db, runtime.now_iso(), nickname="阿明", external_id="QQ:10001", contact_key=KEYS["P1"]
        )
        characters.update_state(db, user["id"], "c1", {"reply_mode": "auto"}, runtime.now_iso())
    interaction = Interaction(runtime, hub=Connected())
    interaction.hello(channel["id"], "QQ", True)
    first = interaction.receive(channel["id"], event("在吗", "m1"))["run_id"]
    runtime.clock.set(datetime.fromisoformat(run_row(runtime, first)["start_after"]))
    fake.script.append(stall(30, "旧的回复"))
    worker = threading.Thread(target=interaction.generate, args=(first,))
    worker.start()
    assert fake.arrived.wait(30)
    second = interaction.receive(channel["id"], event("周末有空吗", "m2"))["run_id"]
    worker.join(20)
    assert not worker.is_alive()
    stopped = run_row(runtime, first)
    assert stopped["status"] == "cancelled" and stopped["cancel_reason"] == "new_message"

    fake.script.append(answer("在呢"))
    assert go(runtime, interaction, second)["status"] == "scheduled"
    shown = model_input(fake.requests[-1])
    turns = [t for kind, role, t in shown if role == "user" and "【本轮信息】" in t]
    assert len(turns) == 1 and "在吗" in turns[0] and "周末有空吗" in turns[0]


def test_an_app_server_that_exits_fails_the_turn_and_the_next_reply_starts_over(clone):
    runtime, fake, _ = clone
    service, user = ChatService(runtime), web_user(runtime)
    fake.script.append(stall(30))
    failed = []

    def chat():
        with pytest.raises(ApiError) as raised:
            service.chat(user, "c1", "在吗")
        failed.append(raised.value.code)

    worker = threading.Thread(target=chat)
    worker.start()
    assert fake.arrived.wait(30)
    replier(runtime).server.process.kill()
    worker.join(20)
    run = last_run(runtime)
    assert failed == ["reply_failed"] and (run["status"], run["error_code"]) == (
        "failed",
        "generation_failed",
    )

    fake.script.append(answer("在"))
    assert service.chat(user, "c1", "在吗？")["status"] == "done"
    assert fake.requests[-1]["prompt_cache_key"] != fake.requests[0]["prompt_cache_key"]
