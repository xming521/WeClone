import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from loguru import logger

from tests.fake_llm import FakeClient
from tests.harness_data import KEYS, write_run
from tests.test_harness_chat import conversation, said, user
from weclone.harness import knowledge, plugins
from weclone.harness.chat import ChatService
from weclone.harness.clock import SimulatedClock
from weclone.harness.plugins import Life, Note, PluginError, Plugins, PluginTool, ToolPlugin
from weclone.harness.runtime import Harness
from weclone.prompts import harness as text
from weclone.utils.config_models import HarnessArgs

ZONE = ZoneInfo("Asia/Shanghai")
SECRET = Note("晚上和对方吃饭", level="sensitive", contacts=(KEYS["P1"],), hidden="晚上有事")


class FakeLife(Life):
    version = "2"

    def rules(self, lines):
        return {**lines, "doing": "被问到在做什么，按本轮信息里写的回答。"}

    def notes(self, now):
        return [Note(f"你在开组会，到 {now:%H}:30", level="normal"), SECRET]

    def tools(self):
        def schedule(conversation, params):
            return [Note(f"{params.get('day', '今天')} 15:00 组会"), SECRET]

        return [PluginTool("my_schedule", "查某天的安排", {"type": "object", "properties": {}}, schedule)]


class FakeWeb(ToolPlugin):
    replay = False
    sends_out = True

    def tools(self):
        return [PluginTool("web_search", "查网页", {"type": "object", "properties": {}}, lambda c, p: [])]


class Unreachable(ToolPlugin):
    def missing(self):
        return "能连上的搜索服务"


class OtherLife(Life):
    pass


@pytest.fixture
def make(tmp_path, storage, monkeypatch):
    """A clone with the test run imported and the given plugins on; returns it, the model's script and the model."""
    storage()
    for name, kind in {
        "life": FakeLife,
        "web": FakeWeb,
        "down": Unreachable,
        "other_life": OtherLife,
    }.items():
        monkeypatch.setitem(plugins.BUILTIN, name, kind)
    made = []

    def build(**on):
        script: list = []
        client = FakeClient(lambda request: script.pop(0))
        runtime = Harness(
            HarnessArgs(data_dir=str(tmp_path / f"harness{len(made)}"), timezone="Asia/Shanghai", plugins=on),
            clock=SimulatedClock(datetime(2026, 1, 10, 20, tzinfo=ZONE)),
            reply_client=client,
        )
        registry = tmp_path / "contacts.json"
        run = write_run(tmp_path / f"run{len(made)}", registry)
        knowledge.import_run(runtime.store, run, "c1", ZONE, runtime.now_iso(), registry, new_name="小明")
        made.append(runtime)
        return runtime, script, client

    return build


def compose(runtime, contact="P1", tier=None):
    built, *_ = ChatService(runtime).compose(conversation(runtime, user(runtime, contact, tier)))
    return built


def test_a_plugin_changes_only_its_rule_lines_its_block_7_lines_and_the_tools(make):
    core, *_ = make()
    life, *_ = make(life={})
    alone, with_life = compose(core), compose(life)
    assert alone.system.startswith(
        "".join(text.RULES.values()).format(name="小明", platform=text.DEFAULT_PLATFORM)
    )
    assert ChatService(core).tools(conversation(core, user(core, "P1")), alone).specs == text.TOOLS

    rules = {**text.RULES, "doing": "被问到在做什么，按本轮信息里写的回答。"}
    assert with_life.system == alone.system.replace(
        text.RULES["doing"], rules["doing"]
    ) and with_life.system.startswith(
        "".join(rules.values()).format(name="小明", platform=text.DEFAULT_PLATFORM)
    )
    assert with_life.history == alone.history
    added = ["你在开组会，到 20:30", "晚上和对方吃饭"]
    turn = with_life.turn.split("\n")
    assert turn[3:5] == added and "\n".join(turn[:3] + turn[5:]) == alone.turn
    assert {k: v for k, v in with_life.blocks.items() if k not in "17"} == {
        k: v for k, v in alone.blocks.items() if k not in "17"
    }


@pytest.mark.parametrize(
    "contact, tier, expected",
    [
        ("P1", None, ["你在开组会，到 20:30", "晚上和对方吃饭"]),
        ("P2", None, ["你在开组会，到 20:30", "晚上有事"]),
        (None, None, ["晚上有事"]),
    ],
)
def test_block_7_lines_pass_the_visibility_function_for_the_one_talked_to(make, contact, tier, expected):
    runtime, *_ = make(life={})
    found = runtime.plugins.lines(
        conversation(runtime, user(runtime, contact, tier)), datetime(2026, 1, 10, 20)
    )
    assert found == expected


def test_a_plugins_tool_runs_for_this_contact_and_the_run_records_the_plugins(make):
    runtime, script, client = make(life={})
    script += [said(calls=[("my_schedule", {"day": "周六"})]), said("周六下午开会")]
    ChatService(runtime).chat(user(runtime, "P2"), "c1", "周六有空吗")
    sent = client.sent
    assert [tool["function"]["name"] for tool in sent[0].tools][-1] == "my_schedule"
    assert sent[1].messages[-1]["content"] == "周六 15:00 组会\n晚上有事"
    with runtime.store.connect(write=False) as db:
        run = dict(db.execute("SELECT * FROM reply_runs").fetchone())
    assert (
        json.loads(run["plugins"]) == {"life": "2"}
        and json.loads(run["tool_calls"])[0]["name"] == "my_schedule"
    )


def test_loading_skips_what_cannot_run_and_refuses_what_cannot_be_combined(make, monkeypatch):
    warned = []
    sink = logger.add(lambda message: warned.append(message.record["message"]), level="WARNING")
    try:
        loaded = Plugins.load({"life": {}, "web": {}, "down": {}, "nowhere": {}})
    finally:
        logger.remove(sink)
    assert loaded.versions == {"life": "2", "web": "1"} and list(loaded.tools) == [
        "my_schedule",
        "web_search",
    ]
    assert len(warned) == 2 and any("down" in w for w in warned) and any("nowhere" in w for w in warned)
    # A replay cannot go back to the web of the past.
    assert list(Plugins.load({"life": {}, "web": {}}, replay=True).tools) == ["my_schedule"]
    with pytest.raises(PluginError, match="只能开一个"):
        Plugins.load({"life": {}, "other_life": {}})

    class Clash(ToolPlugin):
        def tools(self):
            return [PluginTool("recall", "", {}, lambda c, p: [])]

    monkeypatch.setitem(plugins.BUILTIN, "clash", Clash)
    with pytest.raises(PluginError, match="重名"):
        Plugins.load({"clash": {}})
