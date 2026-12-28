import json
import random
from datetime import date, datetime
from functools import partial
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from click.testing import CliRunner

from tests.harness_data import KEYS, write_run
from tests.test_harness_chat import said
from weclone.cli import replay as replay_commands
from weclone.core.inference.llm_client import LLMRequest
from weclone.data import sources
from weclone.harness import characters, tasks
from weclone.harness.db import HarnessStore
from weclone.harness.replay import metrics, runner, sets
from weclone.harness.replay.store import MemoryStore
from weclone.harness.reply import Reply
from weclone.harness.tools import Tools
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs

ZONE = ZoneInfo("Asia/Shanghai")
CUTOFF = "2025-07-01T00:00:00"

# (local time, the owner sent it, text), by chat folder.
CHATS = {
    "wxid_p1": [
        ("2025-06-30 20:00:00", 0, "截止前的消息"),
        ("2025-06-30 20:02:00", 1, "截止前的回复"),
        ("2025-07-01 20:00:00", 0, "在吗"),
        ("2025-07-01 20:01:00", 0, "周末有空吗"),
        ("2025-07-01 20:05:00", 1, "有啊"),
        ("2025-07-01 20:05:30", 1, "去哪"),
        ("2025-07-01 20:10:00", 0, "去爬山"),
        ("2025-07-01 20:12:00", 1, "好嘞出发"),
        ("2025-07-02 21:00:00", 0, "明天几点"),
        ("2025-07-02 21:30:00", 1, "八点吧"),
    ],
    "wxid_p2": [
        ("2025-07-01 22:00:00", 0, "工作找到了吗"),
        ("2025-07-01 22:03:00", 1, "还没呢"),
        # The owner opens and the contact's answer is left unanswered: no point.
        ("2025-07-02 09:00:00", 1, "早"),
        ("2025-07-02 09:05:00", 0, "早啊"),
    ],
}


def write_source(source_id: str, chats: dict) -> None:
    root = sources.SOURCES_DIR / source_id
    for folder, rows in chats.items():
        (root / folder).mkdir(parents=True)
        records = [
            {
                "id": i,
                "MsgSvrID": f"{folder}-{i}",
                "type_name": "文本",
                "is_sender": sender,
                "talker": "me" if sender else folder,
                "room_name": "",
                "msg": text,
                "src": "",
                "CreateTime": at,
                "is_forward": False,
            }
            for i, (at, sender, text) in enumerate(rows)
        ]
        pd.DataFrame(records).to_csv(root / folder / f"{folder}_1_{len(rows)}.csv", index=False)
    info = {"type": "csv", "imported_at": "", "chats": len(chats), "first_at": None, "last_at": None}
    (root / sources.SOURCE_FILE).write_text(json.dumps({**info, "skipped": 0}))


@pytest.fixture
def replay_set(tmp_path, storage):
    """A run built up to 2025-07-01 from the test run, its chats' source, and the set built from them, labelled."""
    storage()
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    path = run / "people" / "manifest.json"
    secure_storage.write_json(path, {**secure_storage.read_json(path), "cutoff": CUTOFF, "sources": ["s1"]})
    write_source("s1", CHATS)
    built = sets.build(run, ZONE)
    built["labels"] = {p["id"]: {"needs_owner_info": i % 2 == 0} for i, p in enumerate(built["points"])}
    sets.draw_comparison(built)
    set_path = tmp_path / "set.json"
    sets.save(set_path, built)
    return set_path, registry


def text_of(replay_set: dict, point: dict, side: str) -> list[str]:
    return [replay_set["messages"][i]["text"] for i in point[side]]


def test_points_are_the_contacts_answered_utterances_after_the_cutoff(replay_set):
    set_path, _ = replay_set
    built = sets.load(set_path)
    assert built["cutoff_at"] == "2025-06-30T16:00:00.000+00:00"
    assert all(m["at"] >= built["cutoff_at"] for m in built["messages"])
    asks = [(p["contact"], text_of(built, p, "ask"), text_of(built, p, "reply")) for p in built["points"]]
    # A burst is one message; the owner's opening and the answer left unanswered are no point.
    assert asks == [
        (KEYS["P1"], ["在吗\n周末有空吗"], ["有啊\n去哪"]),
        (KEYS["P1"], ["去爬山"], ["好嘞出发"]),
        (KEYS["P2"], ["工作找到了吗"], ["还没呢"]),
        (KEYS["P1"], ["明天几点"], ["八点吧"]),
    ]
    assert built["labelled"] == [p["id"] for p in built["points"]]
    assert sets.continuous(built["points"], date(2025, 7, 1), ZONE, size=2) == [
        p["id"] for p in built["points"][:3]
    ]


def test_comparison_quotas_are_equal_and_weights_restore_each_contacts_mix():
    assert sets.quotas({"a": 10, "b": 2, "c": 5}, 12, random.Random(0)) == {"a": 5, "b": 2, "c": 5}
    shares = sets.quotas({"a": 10, "b": 2, "c": 5}, 11, random.Random(0))
    assert sum(shares.values()) == 11 and shares["b"] == 2 and sorted([shares["a"], shares["c"]]) == [4, 5]
    points = [{"id": f"p{i}", "contact": "a"} for i in range(10)]
    labelled = {
        "seed": 0,
        "points": points,
        "labelled": [p["id"] for p in points],
        "labels": {p["id"]: {"needs_owner_info": i < 2} for i, p in enumerate(points)},
    }
    chosen = sets.draw_comparison(labelled, size=4)
    needs = [c for c in chosen if labelled["labels"][c["id"]]["needs_owner_info"]]
    assert len(chosen) == 4 and len(needs) == 2
    # Two in ten need the owner's information: the weighted share is that again.
    assert sum(c["weight"] for c in needs) / sum(c["weight"] for c in chosen) == pytest.approx(0.2)


def test_the_cutoff_suggested_leaves_the_share_asked_for(replay_set):
    day, counts = sets.suggest_cutoff(sources.list_sources(), ZONE, share=0.5)
    # Six utterances of the contacts; the latest day whose start leaves at least three of them after it.
    assert day == date(2025, 7, 1) and counts["contact_utterances"] == 6 and counts["held_out"] == 5
    assert counts["points"] == 4 and counts["contacts_with_points"] == 2


def answering(log):
    """A model that answers every request with a reply of its own, numbered; the first calls recall once."""

    def answer(request):
        log.append(request)
        if len(log) == 1:
            return said(calls=[("recall", {"keywords": ["爬山"]})])
        return said(f"分身回答{len(log)}")

    return answer


def replay(tmp_path, set_path, registry, client, name, **options):
    from tests.fake_llm import FakeClient

    return runner.Replay(
        set_path,
        points=options.pop("points", "all"),
        character={"name": "小明"},
        args=HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"),
        output=tmp_path / name,
        reply_client=FakeClient(client),
        cache_path=tmp_path / "cache.sqlite",
        registry_path=registry,
        **options,
    )


def test_the_history_after_a_point_holds_the_owners_reply_and_nothing_later(tmp_path, replay_set):
    set_path, registry = replay_set
    log = []
    done = replay(tmp_path, set_path, registry, answering(log), "first")
    done.run()
    records = secure_storage.read_json(tmp_path / "first" / runner.POINTS)
    built = sets.load(set_path)
    assert [r["point"] for r in records] == [p["id"] for p in built["points"]]
    first, second = records[0], records[1]
    assert first["messages"] == ["分身回答2"] and first["status"] == "done"
    assert first["tools"][0]["name"] == "recall" and first["rounds"][0]["role"] == "assistant"
    items = first["tools"][0]["items"]
    assert items and all(
        item["key"] and item["text"] in json.dumps(first["rounds"], ensure_ascii=False) for item in items
    )
    prompt = json.dumps(second["prompt"], ensure_ascii=False)
    # The owner's real answer, not the clone's, and nothing said after the point.
    assert "去哪" in prompt and "分身回答" not in prompt
    assert "截止前的消息" not in json.dumps(first["prompt"], ensure_ascii=False)
    for later in ("好嘞出发", "明天几点", "工作找到了吗"):
        assert later not in json.dumps(second["prompt"], ensure_ascii=False)
    # No business database was made, and nothing was sent anywhere.
    assert not HarnessStore(tmp_path / "harness").path.exists()

    # Changing what comes after the second point changes nothing of the first two.
    changed = sets.load(set_path)
    last = built["points"][1]["ask"][-1]
    for message in changed["messages"][last + 1 :]:
        message["text"] += "（改过）"
    changed["points"] = sets.points(changed["messages"])
    sets.save(tmp_path / "changed.json", changed)
    again = replay(tmp_path, tmp_path / "changed.json", registry, answering([]), "changed")
    again.run()
    rerun = secure_storage.read_json(tmp_path / "changed" / runner.POINTS)
    assert [r["prompt"] for r in rerun[:2]] == [first["prompt"], second["prompt"]]


def test_a_cached_rerun_records_the_same_bytes_without_asking_the_model(tmp_path, replay_set):
    set_path, registry = replay_set
    replay(tmp_path, set_path, registry, answering([]), "first").run()

    def unused(request):
        raise AssertionError("asked the model again")

    rerun = replay(tmp_path, set_path, registry, unused, "second")
    rerun.run()
    assert rerun.reply_client.misses == 0 and rerun.reply_client.hits > 0
    first = secure_storage.read_bytes(tmp_path / "first" / runner.POINTS)
    assert secure_storage.read_bytes(tmp_path / "second" / runner.POINTS) == first
    manifest = secure_storage.read_json(tmp_path / "second" / runner.MANIFEST)
    assert manifest["points_done"] == 4 and manifest["finished_at"]


def test_a_request_sent_again_at_a_point_is_a_new_answer_not_the_cached_one():
    client = runner.CachedClient(None, None, "t")
    request = LLMRequest(messages=[{"role": "user", "content": "你好"}])
    first, again = client.key(request), client.key(request)
    client.begin()
    assert first != again and client.key(request) == first


def test_the_same_model_of_another_service_is_asked_again():
    request = LLMRequest(messages=[{"role": "user", "content": "你好"}])
    keys = {
        runner.CachedClient(SimpleNamespace(model="m", base_url=url), None, "t").key(request)
        for url in ("https://a.example/v1", "https://b.example/v1")
    }
    assert len(keys) == 2


@pytest.mark.parametrize("mode", ["plaintext", "encrypted"])
def test_build_set_prints_the_file_replay_run_takes(tmp_path, storage, monkeypatch, mode):
    storage(mode)
    secure_storage.ensure_initialized("replay-test")
    secure_storage.unlock("replay-test")
    built = {"format": sets.FORMAT, "points": [], "labelled": [], "continuous": []}
    monkeypatch.setattr(sets, "build", lambda *_: built)
    (tmp_path / "run").mkdir()
    command = ["build-set", str(tmp_path / "run"), "--output", str(tmp_path / "set.json")]
    printed = CliRunner().invoke(replay_commands, command).output.splitlines()[0].removeprefix("回放集：")
    assert (tmp_path / printed).is_file() and sets.load(tmp_path / printed) == built


def test_the_answer_at_a_point_is_undone_and_an_operation_is_kept():
    store = MemoryStore()
    with store.connect() as db:
        db.execute("INSERT INTO users (id, created_at, updated_at) VALUES ('u', 'x', 'x')")
    with store.undone() as db:
        db.execute("INSERT INTO users (id, created_at, updated_at) VALUES ('v', 'x', 'x')")
        with store.connect() as inner:
            inner.execute("UPDATE users SET nickname='n' WHERE id='u'")
    with pytest.raises(RuntimeError), store.connect() as db:
        db.execute("UPDATE users SET nickname='m' WHERE id='u'")
        raise RuntimeError
    with store.connect(write=False) as db:
        assert [dict(r) for r in db.execute("SELECT id, nickname FROM users")] == [
            {"id": "u", "nickname": None}
        ]


def test_the_nightly_tidy_up_runs_between_the_messages_in_time_order(tmp_path, replay_set, monkeypatch):
    set_path, registry = replay_set
    events = []
    tidy, write = tasks.BodyClock.dream_pair, runner.Replay.write

    def dream_pair(self, user_id):
        events.append(("tidy", self.harness.now()))
        return tidy(self, user_id)

    def logged(self, message):
        events.append(("message", self.harness.now()))
        return write(self, message)

    monkeypatch.setattr(tasks.BodyClock, "dream_pair", dream_pair)
    monkeypatch.setattr(runner.Replay, "write", logged)
    done = replay(tmp_path, set_path, registry, answering([]), "out")
    done.run()
    times = [at for _, at in events]
    assert times == sorted(times)
    night = [at for kind, at in events if kind == "tidy"]
    assert any(
        datetime(2025, 7, 1, 22, 3, tzinfo=ZONE) < at < datetime(2025, 7, 2, 9, tzinfo=ZONE) for at in night
    )
    with done.store.connect(write=False) as db:
        state = characters.state(db, done.users[KEYS["P2"]], runner.CHARACTER_ID, done.harness.now_iso())
    assert state["last_dream_at"] is not None


def test_the_clone_of_the_business_database_is_read_without_touching_it(tmp_path, replay_set):
    set_path, registry = replay_set
    store = HarnessStore(tmp_path / "harness")
    with store.connect() as db:
        made = characters.create_character(db, "小明", "2026-01-01T00:00:00Z")
        characters.update_character(db, made["id"], {"owner_rules": "别聊工作"}, "2026-01-01T00:00:00Z")
    before = secure_storage.read_bytes(store.path)
    found = runner.deployed_characters(HarnessArgs(data_dir=str(tmp_path / "harness")))
    assert [(c["name"], c["owner_rules"]) for c in found] == [("小明", "别聊工作")]
    done = replay(tmp_path, set_path, registry, answering([]), "out")
    done.character = found[0]
    done.run()
    assert secure_storage.read_bytes(store.path) == before
    manifest = secure_storage.read_json(tmp_path / "out" / runner.MANIFEST)
    assert manifest["character"]["owner_rules"] == "别聊工作"


def test_a_set_and_a_library_of_different_cutoffs_are_refused(tmp_path, replay_set):
    set_path, registry = replay_set
    changed = sets.load(set_path)
    changed["cutoff"] = "2025-07-02T00:00:00"
    sets.save(set_path, changed)
    with pytest.raises(runner.ReplayError, match="截止日"):
        replay(tmp_path, set_path, registry, answering([]), "out")


def test_the_report_compares_the_clone_with_the_owner(tmp_path, replay_set):
    set_path, registry = replay_set
    replay(tmp_path, set_path, registry, answering([]), "out").run()
    found = metrics.report(tmp_path / "out")
    assert (
        found["points"] == 4
        and found["style"]["on"] == "comparison"
        and found["length"]["on"] == "continuous"
    )
    assert found["style"]["replies"] == 4 and found["style"]["question_share"]["owner"] == 0
    assert found["length"]["chars"]["owner"] > 0 and found["tools"]["needs_info"]["points"] == 2
    assert found["outcomes"]["failed"] == 0


def test_the_skeleton_keeps_only_style_and_the_classifier_test_reads_it():
    assert metrics.skeleton(["哈哈哈哈好的呀", "明天见！[微笑]"]) == [
        "哈",
        "□",
        "呀",
        "⏎",
        "□",
        "！",
        "[微笑]",
    ]
    same = [["□", "！"]] * 30
    groups = [f"c{i % 3}" for i in range(30)]
    assert metrics.c2st(same, same, groups) == 0.5
    assert metrics.c2st([["□", "！"]] * 30, [["□", "。"]] * 30, groups) == 1.0
    assert metrics.chrf("明天去爬山", "明天去爬山") == pytest.approx(100)


class FakeCodex:
    """The codex backend's part of a reply, with no Codex: the first reply calls recall once."""

    def __init__(self, log):
        self.log = log
        self.service = SimpleNamespace(model="fake-codex", effort="low")

    def generate(self, key, built, tools, *, max_rounds, cancelled=None):
        self.log.append(built)
        reply = Reply(text=f"分身回答{len(self.log)}", model="fake-codex")
        if len(self.log) == 1:
            arguments = json.dumps({"keywords": ["爬山"]}, ensure_ascii=False)
            call = {"id": "c1", "type": "function", "function": {"name": "recall", "arguments": arguments}}
            reply.rounds = [
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": tools.run("recall", arguments)},
            ]
        return reply

    def close(self):
        pass


def test_codex_replies_are_kept_whole_while_their_tool_calls_return_the_same(
    tmp_path, replay_set, monkeypatch
):
    set_path, registry = replay_set
    args = HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai")
    options = {"character": {"name": "小明"}, "args": args, "registry_path": registry, "points": "all"}
    options["cache_path"] = tmp_path / "cache.sqlite"
    first = []
    runner.Replay(set_path, output=tmp_path / "first", codex=FakeCodex(first), **options).run()
    records = secure_storage.read_json(tmp_path / "first" / runner.POINTS)
    assert records[0]["tools"][0]["name"] == "recall" and records[0]["messages"] == ["分身回答1"]

    again = runner.Replay(set_path, output=tmp_path / "second", codex=FakeCodex([None]), **options)
    again.run()
    assert again.codex.misses == 0 and again.codex.hits == len(first)
    second = secure_storage.read_bytes(tmp_path / "second" / runner.POINTS)
    assert second == secure_storage.read_bytes(tmp_path / "first" / runner.POINTS)

    # What recall finds changed: the reply that called it is asked again, the others are kept.
    run = Tools.run
    monkeypatch.setattr(Tools, "run", lambda self, name, arguments: run(self, name, arguments) + "（变了）")
    asked = []
    changed = runner.Replay(set_path, output=tmp_path / "third", codex=FakeCodex(asked), **options)
    changed.run()
    assert changed.codex.misses == 1 and len(asked) == 1


def test_a_replay_from_the_command_line_uses_the_model_service_of_the_settings(
    tmp_path, replay_set, storage, monkeypatch
):
    set_path, registry = replay_set
    codex = {"command": "codex", "effort": "low", "sandbox": "read-only"}
    settings = {
        "harness_args": {"data_dir": str(tmp_path / "harness"), "timezone": "Asia/Shanghai"},
        "agent_distill_args": {"llm_provider": "codex_exec"},
        "codex_exec_args": codex,
    }
    storage(extra=settings)

    class Codex(FakeCodex):
        def __init__(self, service):
            super().__init__([])
            self.service = service

    monkeypatch.setattr(runner, "CodexReplier", Codex)
    monkeypatch.setattr(runner, "Replay", partial(runner.Replay, registry_path=registry))
    command = ["run", str(set_path), "--points", "all", "--name", "小明", "--output", str(tmp_path / "out")]
    unnamed = CliRunner().invoke(replay_commands, command)
    assert unnamed.exit_code == 1 and "codex_exec_args.model" in unnamed.output

    codex["model"] = "fake-codex"
    storage(extra=settings)
    done = CliRunner().invoke(replay_commands, command)
    assert done.exit_code == 0 and "4 个点，模型请求 4 次" in done.output
    manifest = secure_storage.read_json(tmp_path / "out" / runner.MANIFEST)
    assert manifest["reply_model"] == {"backend": "codex", "model": "fake-codex", "effort": "low"}
