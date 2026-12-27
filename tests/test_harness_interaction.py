import json
import random
import time
from datetime import datetime, timedelta
from functools import partial
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.fake_llm import FakeClient
from tests.harness_data import KEYS, write_run
from tests.test_harness_chat import said
from weclone.data.agent import profile_pipeline as pipeline
from weclone.harness import ai_notice, characters, history, knowledge
from weclone.harness.channels import registry
from weclone.harness.clock import SimulatedClock, parse
from weclone.harness.interaction.runs import Event, Interaction
from weclone.harness.runtime import Harness
from weclone.server.app import create_app
from weclone.server.errors import ApiError
from weclone.utils.config_models import HarnessArgs

ZONE = ZoneInfo("Asia/Shanghai")


class Connected:
    """A hub whose every channel is connected; the tests hand the frames over themselves."""

    def connected(self, channel_id):
        return True

    def get(self, channel_id):
        return None

    def drop(self, channel_id):
        pass


@pytest.fixture
def clone(tmp_path, storage):
    """A clone with the test run imported and a channel on QQ, at 2026-01-10 20:00 in Shanghai; `script` is the
    model's answers."""
    storage()
    script: list = []
    client = FakeClient(lambda request: script.pop(0))
    runtime = Harness(
        HarnessArgs(data_dir=str(tmp_path / "harness"), timezone="Asia/Shanghai"),
        clock=SimulatedClock(datetime(2026, 1, 10, 20, tzinfo=ZONE)),
        reply_client=client,
    )
    runtime.random = random.Random(7)
    registry_path = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry_path)
    knowledge.import_run(runtime.store, run, "c1", ZONE, runtime.now_iso(), registry_path, new_name="小明")
    with runtime.store.connect() as db:
        channel, _ = registry.create(db, "c1", "我的 QQ", runtime.now_iso())
        # Off but in the tests of the notice, which would come before the first reply of every other one.
        registry.update(db, channel["id"], {"ai_notice": False}, runtime.now_iso())
    interaction = Interaction(runtime, hub=Connected())
    interaction.hello(channel["id"], "QQ", True)
    return runtime, interaction, channel["id"], client, script


def contact(runtime, account="10001", mode="auto"):
    """P1 on QQ, with the pair's reply mode."""
    with runtime.store.connect() as db:
        user = characters.create_user(
            db, runtime.now_iso(), nickname="阿明", external_id=f"QQ:{account}", contact_key=KEYS["P1"]
        )
        characters.update_state(db, user["id"], "c1", {"reply_mode": mode}, runtime.now_iso())
    return user["id"]


def event(text, message_id, account="10001", **extra):
    return Event.parse(
        {
            "user_id": account,
            "user_name": "阿明",
            "text": text,
            "message_id": message_id,
            "reply_address": "umo-1",
            **extra,
        }
    )


def run_row(runtime, run_id):
    with runtime.store.connect(write=False) as db:
        return dict(db.execute("SELECT * FROM reply_runs WHERE id=?", (run_id,)).fetchone())


def messages(runtime, run_id=None):
    with runtime.store.connect(write=False) as db:
        rows = db.execute(
            "SELECT * FROM messages WHERE (? IS NULL OR run_id=?) ORDER BY sequence_no", (run_id, run_id)
        ).fetchall()
    return [dict(row) for row in rows]


def set_mode(runtime, user_id, mode):
    with runtime.store.connect() as db:
        characters.update_state(db, user_id, "c1", {"reply_mode": mode}, runtime.now_iso())


def meanwhile(interaction, monkeypatch, act):
    """Has `act` happen once, while the next reply is being written."""
    real = interaction.service.make

    def make(*args, **kwargs):
        monkeypatch.setattr(interaction.service, "make", real)
        act()
        return real(*args, **kwargs)

    monkeypatch.setattr(interaction.service, "make", make)


def go(runtime, interaction, run_id):
    """Moves the clock to when the run starts, and makes its reply."""
    runtime.clock.set(parse(run_row(runtime, run_id)["start_after"]))
    assert run_id in interaction.due().runs
    interaction.generate(run_id)
    return run_row(runtime, run_id)


def send_all(runtime, interaction, run_id):
    """Sends the run's messages one by one as they come due, each acked."""
    for message in messages(runtime, run_id):
        if message["status"] != "planned":
            continue
        runtime.clock.set(max(parse(message["due_at"]), runtime.now()))
        assert interaction.due().messages == [message["id"]]
        frame = interaction.take(message["id"])
        interaction.delivered(
            message["id"], {"type": "ack", "id": frame["id"], "ok": True, "message_id": f"p-{frame['id']}"}
        )


def test_messages_in_a_row_are_answered_together_at_the_owners_pace(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    start = runtime.now()
    first = interaction.receive(channel_id, event("在吗", "m1"))
    runtime.clock.advance(3)
    second = interaction.receive(channel_id, event("周末爬山不", "m2"))
    # The same message again, as an adapter resends after reconnecting, is stored once.
    assert interaction.receive(channel_id, event("周末爬山不", "m2"))["duplicate"] is True
    assert first["run_id"] == second["run_id"]
    run = run_row(runtime, first["run_id"])
    # It waits for the contact to stop typing, and for the first delay drawn, less the time a reply takes.
    assert parse(run["start_after"]) >= start + timedelta(seconds=3 + 8)
    drawn = start + timedelta(seconds=3, milliseconds=run["delay_ms"])
    assert abs(parse(run["reply_at"]) - drawn) <= timedelta(milliseconds=1)
    assert interaction.due().runs == [] and interaction.due().wake == parse(run["start_after"])

    script.append(said("去啊\n\n几点"))
    run = go(runtime, interaction, first["run_id"])
    assert run["status"] == "scheduled" and run["decision"] == "reply"
    system = client.sent[-1].messages[0]["content"]
    assert system.startswith("现在你正在扮演小明在QQ聊天")
    assert client.sent[-1].messages[-1]["content"].endswith("在吗\n[20:00] 周末爬山不")
    planned = messages(runtime, run["id"])
    assert [m["status"] for m in planned] == ["planned", "planned"]
    assert parse(planned[0]["due_at"]) == max(parse(run["reply_at"]), parse(run["generation_finished_at"]))
    assert planned[1]["due_at"] >= planned[0]["due_at"]

    # The second waits for the first one's ack.
    runtime.clock.set(parse(planned[1]["due_at"]))
    assert interaction.due().messages == [planned[0]["id"]]
    frame = interaction.take(planned[0]["id"])
    assert frame == {
        "type": "send",
        "id": planned[0]["id"],
        "reply_address": "umo-1",
        "text": "去啊",
        "channel_id": channel_id,
    }
    assert interaction.due().messages == [] and run_row(runtime, run["id"])["status"] == "sending"
    interaction.delivered(planned[0]["id"], {"ok": True, "message_id": "p-1"})
    send_all(runtime, interaction, run["id"])
    assert run_row(runtime, run["id"])["status"] == "done"
    assert [m["status"] for m in messages(runtime, run["id"])] == ["sent", "sent"]


def test_a_new_message_makes_the_reply_again_then_waits_longer(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    for number in range(1, 4):
        script.append(said(f"回复{number}"))
        assert go(runtime, interaction, run_id)["status"] == "scheduled"
        # A message before any of it went out: the reply is made again with everything said so far.
        new = interaction.receive(channel_id, event(f"还有{number}", f"m{number + 1}"))["run_id"]
        old = run_row(runtime, run_id)
        assert old["status"] == "cancelled" and old["cancel_reason"] == "new_message"
        assert [m["status"] for m in messages(runtime, run_id)] == ["cancelled"]
        assert run_row(runtime, new)["regenerations"] == number
        run_id = new
    # After three, the wait is how long the contact goes quiet between messages, nine times in ten.
    run = run_row(runtime, run_id)
    assert (parse(run["start_after"]) - parse(run["created_at"])).total_seconds() >= 23


def test_a_message_after_part_of_the_reply_went_out_drops_the_rest(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在\n怎么了"))
    go(runtime, interaction, run_id)
    first, rest = messages(runtime, run_id)
    runtime.clock.set(parse(first["due_at"]))
    interaction.take(first["id"])
    interaction.delivered(first["id"], {"ok": True})
    new = interaction.receive(channel_id, event("没事了", "m2"))["run_id"]
    old = run_row(runtime, run_id)
    assert old["status"] == "done" and old["cancel_reason"] == "new_message"
    assert [m["status"] for m in messages(runtime, run_id)] == ["sent", "cancelled"]
    assert run_row(runtime, new)["regenerations"] == 0


def test_a_message_while_a_reply_is_going_out_is_answered_next(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, run_id)
    [reply] = messages(runtime, run_id)
    runtime.clock.set(parse(reply["due_at"]))
    interaction.take(reply["id"])
    runtime.clock.advance(1)
    new = interaction.receive(channel_id, event("帮我买瓶水", "m2"))["run_id"]
    # The ack comes after the message the reply did not answer.
    runtime.clock.advance(1)
    interaction.delivered(reply["id"], {"ok": True})
    script.append(said("好"))
    assert go(runtime, interaction, new)["status"] == "scheduled"
    turn = client.sent[-1].messages[-1]["content"]
    assert turn.endswith("[20:00] 帮我买瓶水") and "在吗" not in turn


def test_messages_while_a_channel_that_cannot_push_is_answering_get_a_reply_of_their_own(clone, monkeypatch):
    runtime, interaction, channel_id, client, script = clone
    interaction.hello(channel_id, "QQ", False)
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    later = []

    def writes_twice():
        for number, text in ((2, "帮我买瓶水"), (3, "谢啦")):
            runtime.clock.advance(1)
            later.append(interaction.receive(channel_id, event(text, f"m{number}"))["run_id"])

    meanwhile(interaction, monkeypatch, writes_twice)
    script.append(said("在"))
    interaction.generate(run_id)
    send_all(runtime, interaction, run_id)
    # What came while the first reply was written is answered together, once it is through.
    assert later[0] == later[1] and interaction.due().runs == [later[0]]
    script.append(said("好"))
    interaction.generate(later[0])
    assert client.sent[-1].messages[-1]["content"].endswith("[20:00] 帮我买瓶水\n[20:00] 谢啦")
    [reply] = messages(runtime, later[0])
    assert interaction.take(reply["id"])["in_reply_to"] == "m3"


def test_a_draft_waits_for_the_owner_and_goes_stale(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime, mode="draft")
    run_id = interaction.receive(channel_id, event("周末爬山不", "m1"))["run_id"]
    script.append(said("去啊\n几点"))
    run = go(runtime, interaction, run_id)
    assert run["status"] == "pending_approval" and run["review_reason"] == "draft"
    [draft] = interaction.drafts("c1")
    assert draft["lines"] == ["去啊", "几点"] and [m["content"] for m in draft["asked"]] == ["周末爬山不"]
    assert draft["nickname"] == "阿明" and draft["reason"] == "draft"

    # The contact speaks again while it waits: made again with that message.
    new = interaction.receive(channel_id, event("在吗", "m2"))["run_id"]
    assert run_row(runtime, run_id)["cancel_reason"] == "stale"
    assert run_row(runtime, new)["regenerations"] == 1
    script.append(said("在的\n去"))
    go(runtime, interaction, new)

    # Approved as it is: the first goes at once, the contact has waited already.
    approved = interaction.approve(new, None)
    planned = messages(runtime, new)
    assert approved["status"] == "scheduled" and planned[0]["due_at"] == runtime.now_iso()
    assert [m["content"] for m in planned] == ["在的", "去"]
    with pytest.raises(ApiError) as handled:
        interaction.reject(new)
    assert handled.value.code == "draft_handled"


def test_a_draft_written_while_the_next_run_waited_goes_stale_too(clone, monkeypatch):
    runtime, interaction, channel_id, client, script = clone
    with runtime.store.connect() as db:
        registry.update(db, channel_id, {"strategy": "immediate"}, runtime.now_iso())
    contact(runtime, mode="draft")
    first = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    later = []
    meanwhile(
        interaction,
        monkeypatch,
        lambda: later.append(interaction.receive(channel_id, event("帮我买瓶水", "m2"))["run_id"]),
    )
    script.append(said("在"))
    interaction.generate(first)
    assert [draft["run_id"] for draft in interaction.drafts("c1")] == [first]
    script.append(said("在，买什么水"))
    interaction.generate(later[0])
    # One draft answers both messages.
    assert run_row(runtime, first)["cancel_reason"] == "stale"
    [draft] = interaction.drafts("c1")
    assert draft["run_id"] == later[0] and [m["content"] for m in draft["asked"]] == ["在吗", "帮我买瓶水"]


def test_the_owner_can_rewrite_a_draft(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime, mode="draft")
    run_id = interaction.receive(channel_id, event("周末爬山不", "m1"))["run_id"]
    script.append(said("去啊"))
    go(runtime, interaction, run_id)
    interaction.approve(run_id, "这周不行\n下周吧")
    found = messages(runtime, run_id)
    assert [(m["author"], m["status"], m["content"]) for m in found] == [
        ("clone", "cancelled", "去啊"),
        ("owner", "planned", "这周不行"),
        ("owner", "planned", "下周吧"),
    ]


def test_a_reply_handed_to_the_owner_pauses_the_pair(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("我出车祸了", "m1"))["run_id"]
    script.append(said(calls=[("hand_to_owner", {"reason": "对方出车祸了"})]))
    run = go(runtime, interaction, run_id)
    assert run["status"] == "pending_approval" and run["review_reason"] == "handoff"
    assert messages(runtime, run_id) == []
    # Messages meanwhile are kept, and wait for the owner too.
    assert interaction.receive(channel_id, event("在医院", "m2"))["run_id"] is None
    with pytest.raises(ApiError) as empty:
        interaction.approve(run_id, None)
    assert empty.value.code == "draft_text_required"

    # Given back to the clone: written again as after a cold start, with everything said.
    new = interaction.regenerate(run_id)
    assert new["status"] == "waiting" and run_row(runtime, run_id)["cancel_reason"] == "regenerate"
    script.append(said("天哪\n你还好吗"))
    go(runtime, interaction, new["id"])
    assert client.sent[-1].messages[-1]["content"].endswith("我出车祸了\n[20:00] 在医院")


def test_messages_while_the_reply_is_handed_over_wait_for_the_owner_too(clone, monkeypatch):
    runtime, interaction, channel_id, client, script = clone
    interaction.hello(channel_id, "QQ", False)
    contact(runtime)
    run_id = interaction.receive(channel_id, event("我出车祸了", "m1"))["run_id"]
    later = []
    meanwhile(
        interaction,
        monkeypatch,
        lambda: later.append(interaction.receive(channel_id, event("在医院", "m2"))["run_id"]),
    )
    script.append(said(calls=[("hand_to_owner", {"reason": "对方出车祸了"})]))
    interaction.generate(run_id)
    # The run already waiting is not written either.
    interaction.generate(later[0])
    assert run_row(runtime, later[0])["cancel_reason"] == "paused" and len(client.sent) == 1

    # The owner's own reply answers everything said until then.
    interaction.approve(run_id, "我马上来")
    send_all(runtime, interaction, run_id)
    new = interaction.receive(channel_id, event("好的", "m3"))["run_id"]
    script.append(said("路上了"))
    interaction.generate(new)
    turn = client.sent[-1].messages[-1]["content"]
    assert turn.endswith("[20:00] 好的") and "在医院" not in turn


@pytest.mark.parametrize("handed", [True, False])
def test_what_the_owner_does_not_answer_is_not_answered_later(clone, handed):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime, mode="auto" if handed else "draft")
    run_id = interaction.receive(channel_id, event("借我五千", "m1"))["run_id"]
    script.append(said(calls=[("hand_to_owner", {"reason": "借钱"})]) if handed else said("没有"))
    go(runtime, interaction, run_id)
    if handed:
        # What came while it waited goes with it.
        interaction.receive(channel_id, event("急用", "m2"))
    interaction.reject(run_id)

    runtime.clock.advance(600)
    new = interaction.receive(channel_id, event("在吗", "m3"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, new)
    before, turn = client.sent[-1].messages[-1]["content"].split("【本轮信息】")
    assert turn.endswith("对方的新消息：\n[20:10] 在吗")
    assert "借我五千" in before and ("急用" in before) == handed


def test_a_message_that_may_have_arrived_counts_as_said(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在呢\n咋了"))
    go(runtime, interaction, run_id)
    first, second = messages(runtime, run_id)
    runtime.clock.set(parse(first["due_at"]))
    interaction.take(first["id"])
    interaction.delivered(first["id"], {"ok": True})
    runtime.clock.set(parse(second["due_at"]))
    interaction.take(second["id"])
    interaction.delivered(second["id"], None)

    runtime.clock.advance(60)
    new = interaction.receive(channel_id, event("晚上吃啥", "m2"))["run_id"]
    script.append(said("火锅"))
    go(runtime, interaction, new)
    *history, turn = [m["content"] for m in client.sent[-1].messages]
    assert history[-1] == "在呢\n咋了" and "在吗" not in turn


def test_turning_replies_off_stops_what_has_not_gone_out(clone):
    runtime, interaction, channel_id, client, script = clone
    user_id = contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在\n怎么了"))
    go(runtime, interaction, run_id)
    first, rest = messages(runtime, run_id)
    runtime.clock.set(parse(first["due_at"]))
    interaction.take(first["id"])
    interaction.delivered(first["id"], {"ok": True})
    set_mode(runtime, user_id, "off")
    runtime.clock.set(parse(rest["due_at"]))
    assert interaction.take(rest["id"]) is None
    assert [m["status"] for m in messages(runtime, run_id)] == ["sent", "cancelled"]
    run = run_row(runtime, run_id)
    assert run["status"] == "done" and run["cancel_reason"] == "reply_off"


def test_switching_to_drafts_turns_what_has_not_gone_out_into_one(clone):
    runtime, interaction, channel_id, client, script = clone
    user_id = contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在\n怎么了"))
    go(runtime, interaction, run_id)
    set_mode(runtime, user_id, "draft")
    first = messages(runtime, run_id)[0]
    runtime.clock.set(parse(first["due_at"]))
    assert interaction.take(first["id"]) is None and interaction.due().messages == []
    [draft] = interaction.drafts("c1")
    assert draft["lines"] == ["在", "怎么了"] and draft["reason"] == "draft"

    # What the owner approved goes out whatever the mode is by then.
    interaction.approve(run_id, None)
    set_mode(runtime, user_id, "off")
    send_all(runtime, interaction, run_id)
    assert run_row(runtime, run_id)["status"] == "done"


def test_a_disabled_channel_drops_what_has_not_gone_out(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    scheduled = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, scheduled)
    contact(runtime, account="10002", mode="draft")
    draft = interaction.receive(channel_id, event("在吗", "m2", account="10002"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, draft)
    contact(runtime, account="10003")
    waiting = interaction.receive(channel_id, event("在吗", "m3", account="10003"))["run_id"]
    interaction.disable(channel_id)
    for run_id in (scheduled, draft, waiting):
        run = run_row(runtime, run_id)
        assert run["status"] == "cancelled" and run["cancel_reason"] == "channel_gone"
    assert {m["status"] for m in messages(runtime) if m["author"] == "clone"} == {"cancelled"}
    assert interaction.drafts("c1") == [] and interaction.receive(channel_id, event("在吗", "m4")) is None


def test_a_reply_that_breaks_down_is_failed_and_the_next_goes_on(clone, monkeypatch):
    runtime, interaction, channel_id, client, script = clone
    interaction.hello(channel_id, "QQ", False)
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]

    def breaks():
        raise OSError("no space left")

    meanwhile(interaction, monkeypatch, breaks)
    with pytest.raises(OSError):
        interaction.generate(run_id)
    run = run_row(runtime, run_id)
    assert run["status"] == "failed" and run["error_code"] == "generation_failed"
    new = interaction.receive(channel_id, event("人呢", "m2"))["run_id"]
    assert interaction.due().runs == [new]
    script.append(said("在"))
    interaction.generate(new)
    assert client.sent[-1].messages[-1]["content"].endswith("在吗\n[20:00] 人呢")


def breaks(request):
    raise OSError("connection reset")


def test_a_reply_not_written_is_tried_again_then_left_to_the_owner(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    first = interaction.receive(channel_id, event("明天几点见", "m1"))["run_id"]
    answer, client.answer = client.answer, breaks
    run_id = first
    for _ in range(2):
        runtime.clock.set(parse(run_row(runtime, run_id)["start_after"]))
        with pytest.raises(OSError):
            interaction.generate(run_id)
        run = run_row(runtime, run_id)
        assert run["cancel_reason"] == "retry" and run["error_code"] == "generation_failed"
        assert interaction.drafts("c1") == [] and interaction.due().runs == []
        runtime.clock.advance(60)
        [run_id] = interaction.due().runs
    with pytest.raises(OSError):
        interaction.generate(run_id)
    [draft] = interaction.drafts("c1")
    assert draft["error_code"] == "generation_failed" and draft["lines"] == []
    assert [m["content"] for m in draft["asked"]] == ["明天几点见"]
    with pytest.raises(ApiError) as empty:
        interaction.approve(run_id, None)
    assert empty.value.code == "draft_text_required"

    # The contact's next message has it tried anew, with everything said.
    client.answer = answer
    new = interaction.receive(channel_id, event("？", "m2"))["run_id"]
    script.append(said("九点"))
    assert go(runtime, interaction, new)["status"] == "scheduled" and interaction.drafts("c1") == []
    assert client.sent[-1].messages[-1]["content"].endswith("明天几点见\n[20:02] ？")


def test_an_empty_reply_is_tried_again(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    # At one reply an hour for this contact, which the attempts at it do not use up.
    runtime.args.interaction.hourly_runs_factor = 0.01
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said(""))
    assert go(runtime, interaction, run_id)["cancel_reason"] == "retry"
    runtime.clock.advance(60)
    [again] = interaction.due().runs
    script.append(said("在"))
    interaction.generate(again)
    assert run_row(runtime, again)["status"] == "scheduled"


def test_a_reply_the_platform_refuses_is_left_to_the_owner(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, run_id)
    [message] = messages(runtime, run_id)
    runtime.clock.set(parse(message["due_at"]))
    interaction.take(message["id"])
    interaction.delivered(message["id"], {"ok": False, "error": "blocked"})
    [draft] = interaction.drafts("c1")
    assert draft["error_code"] == "send_failed" and draft["lines"] == ["在"]
    interaction.approve(run_id, None)
    send_all(runtime, interaction, run_id)
    run = run_row(runtime, run_id)
    assert run["status"] == "done" and run["error_code"] is None

    # One the contact has gone on from fails for good: its next run answers.
    old = interaction.receive(channel_id, event("吃了吗", "m2"))["run_id"]
    script.append(said("吃了"))
    go(runtime, interaction, old)
    [message] = messages(runtime, old)
    runtime.clock.set(parse(message["due_at"]))
    interaction.take(message["id"])
    interaction.receive(channel_id, event("？", "m3"))
    interaction.delivered(message["id"], {"ok": False})
    assert run_row(runtime, old)["status"] == "failed" and interaction.drafts("c1") == []


def test_replies_turned_on_answer_what_was_said_while_off(clone):
    runtime, interaction, channel_id, client, script = clone
    # Someone new writes: not answered until the owner says so.
    assert interaction.receive(channel_id, event("在吗", "m1", account="999"))["run_id"] is None
    interaction.receive(channel_id, event("周末爬山不", "m2", account="999"))
    with runtime.store.connect(write=False) as db:
        user_id = db.execute("SELECT id FROM users WHERE external_id='QQ:999'").fetchone()["id"]

    def turn(mode):
        with runtime.store.connect() as db:
            now = runtime.now_iso()
            with interaction.turning_on(db, user_id, now):
                characters.update_state(db, user_id, "c1", {"reply_mode": mode}, now)

    runtime.clock.advance(3600)
    turn("auto")
    [run_id] = interaction.due().runs
    script.append(said("去啊"))
    interaction.generate(run_id)
    assert client.sent[-1].messages[-1]["content"].endswith("在吗\n[20:00] 周末爬山不")
    # Off and on again leaves the reply under way alone, and one answered is not answered twice.
    turn("off")
    turn("auto")
    assert run_row(runtime, run_id)["status"] == "scheduled"
    send_all(runtime, interaction, run_id)
    turn("off")
    turn("draft")
    assert interaction.due().runs == []

    # By a day later it has been dealt with elsewhere: not answered when replies are turned on, nor with what comes
    # after it, which it is only the chat before of.
    turn("off")
    interaction.receive(channel_id, event("人呢", "m3", account="999"))
    runtime.clock.advance(25 * 3600)
    turn("draft")
    assert interaction.due().runs == []
    turn("off")
    interaction.receive(channel_id, event("明天有空吗", "m4", account="999"))
    turn("draft")
    runtime.clock.advance(8)
    [run_id] = interaction.due().runs
    script.append(said("有啊"))
    interaction.generate(run_id)
    assert [m["content"] for m in interaction.drafts("c1")[0]["asked"]] == ["明天有空吗"]
    before, turn_block = client.sent[-1].messages[-1]["content"].split("【本轮信息】")
    assert before.strip().endswith("人呢") and "人呢" not in turn_block


def test_binding_a_contact_drafts_the_answer_to_what_it_said(clone):
    runtime, interaction, channel_id, client, script = clone
    interaction.receive(channel_id, event("在吗", "m1", account="999"))
    with runtime.store.connect() as db:
        user_id = db.execute("SELECT id FROM users WHERE external_id='QQ:999'").fetchone()["id"]
        now = runtime.now_iso()
        with interaction.turning_on(db, user_id, now):
            characters.bind_contact(db, user_id, KEYS["P1"], now)
    runtime.clock.advance(8)
    [run_id] = interaction.due().runs
    script.append(said("在"))
    interaction.generate(run_id)
    assert interaction.drafts("c1")[0]["lines"] == ["在"]


def test_a_draft_is_written_without_the_owners_delay(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime, mode="draft")
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    run = run_row(runtime, run_id)
    # Once the contact has stopped typing.
    assert run["delay_ms"] == 0 and parse(run["start_after"]) - runtime.now() == timedelta(seconds=8)
    script.append(said("在"))
    go(runtime, interaction, run_id)
    runtime.clock.advance(60)
    # At once when the owner asks for another.
    assert interaction.regenerate(run_id)["start_after"] == runtime.now_iso()


def test_what_waited_while_weclone_was_away_is_still_answered(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    waiting = interaction.receive(channel_id, event("睡了吗", "m1"))["run_id"]
    # Written, but its channel is back an hour later: written again.
    runtime.clock.advance(3600)
    script.append(said("没呢"))
    interaction.generate(waiting)
    runtime.clock.advance(3600)
    [message] = messages(runtime, waiting)
    assert interaction.take(message["id"]) is None
    assert run_row(runtime, waiting)["cancel_reason"] == "expired"
    with runtime.store.connect(write=False) as db:
        [again] = [r["id"] for r in db.execute("SELECT id FROM reply_runs WHERE status='waiting'")]
    script.append(said("刚忙完"))
    go(runtime, interaction, again)
    send_all(runtime, interaction, again)
    assert run_row(runtime, again)["status"] == "done"

    # What the owner approved is not written again: it waits for their word once more.
    with runtime.store.connect() as db:
        db.execute("UPDATE user_character_states SET reply_mode='draft'")
    draft = interaction.receive(channel_id, event("明天呢", "m2"))["run_id"]
    script.append(said("明天可以"))
    go(runtime, interaction, draft)
    interaction.approve(draft, "明天九点")
    runtime.clock.advance(3600)
    [late] = interaction.due().messages
    assert interaction.take(late) is None
    [found] = interaction.drafts("c1")
    assert found["run_id"] == draft and found["lines"] == ["明天九点"]


@pytest.mark.parametrize("contact_key", [None, KEYS["P1"]])
def test_a_trial_chat_is_written_again_whatever_its_reply_mode(clone, contact_key):
    runtime, interaction, _, client, script = clone
    with runtime.store.connect() as db:
        user = characters.create_user(db, runtime.now_iso(), nickname="试聊", contact_key=contact_key)
    script.append(said(calls=[("hand_to_owner", {"reason": "对方出车祸了"})]))
    handed = interaction.service.chat(user["id"], "c1", "我出车祸了")
    new = interaction.regenerate(handed["run_id"])["id"]
    script.append(said("天哪"))
    interaction.generate(new)
    [reply] = messages(runtime, new)
    assert interaction.due().messages == [reply["id"]] and interaction.take(reply["id"]) is None
    assert run_row(runtime, new)["status"] == "done" and messages(runtime, new)[0]["status"] == "sent"


def test_gates_no_model_is_asked_about(clone):
    runtime, interaction, channel_id, client, script = clone
    user_id = contact(runtime)
    runtime.args.interaction.hourly_runs_factor = 0.01
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在"))
    go(runtime, interaction, run_id)
    send_all(runtime, interaction, run_id)
    # One run an hour at most for this contact now.
    second = interaction.receive(channel_id, event("吃了吗", "m2"))["run_id"]
    assert go(runtime, interaction, second)["cancel_reason"] == "hourly_cap"
    runtime.args.interaction.hourly_runs_factor = 1.5

    # Too late after a restart for a channel that cannot push: dropped.
    interaction.hello(channel_id, "QQ", False)
    third = interaction.receive(channel_id, event("人呢", "m3"))["run_id"]
    runtime.clock.set(parse(run_row(runtime, third)["start_after"]) + timedelta(minutes=11))
    interaction.generate(third)
    assert run_row(runtime, third)["cancel_reason"] == "expired"
    interaction.hello(channel_id, "QQ", True)

    # Turned off while it waited.
    fourth = interaction.receive(channel_id, event("？", "m4"))["run_id"]
    with runtime.store.connect() as db:
        characters.update_state(db, user_id, "c1", {"reply_mode": "off"}, runtime.now_iso())
    assert go(runtime, interaction, fourth)["cancel_reason"] == "reply_off"
    # Off: stored, not answered.
    assert interaction.receive(channel_id, event("？？", "m5"))["run_id"] is None
    assert len(client.sent) == 1 and len([m for m in messages(runtime) if m["author"] == "contact"]) == 5


def test_a_channel_that_cannot_push_answers_each_message_at_once(clone):
    runtime, interaction, channel_id, client, script = clone
    interaction.hello(channel_id, "QQ", False)
    contact(runtime)
    start = runtime.now()
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    assert interaction.due().runs == [run_id]
    script.append(said("在\n咋了"))
    interaction.generate(run_id)
    planned = messages(runtime, run_id)
    assert {m["due_at"] for m in planned} == {runtime.now_iso()} and runtime.now() == start
    frame = interaction.take(planned[0]["id"])
    assert frame["in_reply_to"] == "m1"


def test_a_message_never_goes_out_twice(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在\n咋了"))
    go(runtime, interaction, run_id)
    first, second = messages(runtime, run_id)
    runtime.clock.set(parse(first["due_at"]))
    interaction.take(first["id"])
    # No ack in time: unknown, not sent again.
    interaction.delivered(first["id"], None)
    runtime.clock.set(parse(second["due_at"]))
    interaction.take(second["id"])
    # The server stops while the second is out, and a reply is being written.
    other = contact(runtime, account="10002")
    other_run = interaction.receive(channel_id, event("hi", "m9", account="10002"))["run_id"]
    with runtime.store.connect() as db:
        db.execute("UPDATE reply_runs SET status='generating' WHERE id=?", (other_run,))
    interaction.recover()
    assert [m["status"] for m in messages(runtime, run_id)] == ["unknown", "unknown"]
    assert run_row(runtime, run_id)["status"] == "done" and run_row(runtime, other_run)["status"] == "waiting"
    assert other


def test_what_is_not_text_reads_as_a_mark(clone):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    interaction.receive(channel_id, event("", "m1", kind="sticker"))
    run_id = interaction.receive(channel_id, event("好", "m2", kind="quote", quote="周六几点出发"))["run_id"]
    script.append(said("八点"))
    go(runtime, interaction, run_id)
    assert client.sent[-1].messages[-1]["content"].endswith("[表情]\n[20:00] （引用：周六几点出发）好")
    with pytest.raises(ValueError):
        Event.parse({"user_id": "1", "kind": "text", "text": " "})


def wait_for(check, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = check()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("timed out")


def runs_of(http):
    return http.get("/api/v1/runs", params={"character_id": "c1"}).json()


def test_a_message_that_comes_late_keeps_the_time_it_was_sent(clone):
    """What a contact wrote while WeClone was away: answered from now, read with its own time."""
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("睡了吗", "m1", seconds_ago=9 * 3600))["run_id"]
    assert parse(run_row(runtime, run_id)["start_after"]) > runtime.now()
    script.append(said("昨晚睡早了"))
    go(runtime, interaction, run_id)
    assert "[11:00] 睡了吗" in client.sent[-1].messages[-1]["content"]
    for wrong in ("昨天", -5, True):
        with pytest.raises(ValueError, match="seconds_ago"):
            event("在吗", "m2", seconds_ago=wrong)


def test_an_adapter_connects_and_the_clone_answers_through_it(clone):
    runtime, _, _, client, script = clone
    runtime.args.interaction.latency = "fast"
    app = create_app(static_dir=runtime.store.path.parent / "no-static", harness=runtime)
    with TestClient(app) as http:
        http.headers["X-WeClone-Request"] = "1"
        http.post("/api/auth/setup", json={"password": "harness-test", "confirmation": "harness-test"})
        made = http.post("/api/v1/channels", json={"character_id": "c1", "name": "微信小号"}).json()
        token, url = made["token"], f"/api/v1/channels/{made['id']}/ws"
        assert (
            token.startswith("wcch_")
            and "token" not in http.get("/api/v1/channels", params={"character_id": "c1"}).json()[0]
        )
        for headers in (
            {"Authorization": "Bearer wrong"},
            {"Authorization": f"Bearer {token}", "Origin": "http://x"},
        ):
            with pytest.raises(WebSocketDisconnect):
                with http.websocket_connect(url, headers=headers) as ws:
                    ws.receive_json()

        with http.websocket_connect(url, headers={"Authorization": f"Bearer {token}"}) as ws:
            ws.send_json({"type": "event", "user_id": "wxid_p1", "text": "在吗"})
            assert ws.receive_json()["error"] == "hello_first"
            ws.send_json({"type": "hello", "platform": "微信", "can_push": False})
            listed = wait_for(
                lambda: [
                    c
                    for c in http.get("/api/v1/channels", params={"character_id": "c1"}).json()
                    if c["connected"]
                ]
            )
            assert listed[0]["platform"] == "微信" and listed[0]["effective_strategy"] == "immediate"
            # Someone new: kept, not answered, and suggested as the contact of the history with the same account.
            ws.send_json(
                {
                    "type": "event",
                    "user_id": "wxid_p1",
                    "user_name": "阿明",
                    "text": "在吗",
                    "message_id": "m1",
                }
            )
            assert ws.receive_json() == {"type": "received", "message_id": "m1", "answering": False}
            users = http.get("/api/v1/users", params={"character_id": "c1"}).json()
            assert users[0]["nickname"] == "阿明" and users[0]["reply_mode"] == "off"
            # Refused, with its id, so that the adapter does not send it again.
            ws.send_json({"type": "event", "user_id": "wxid_p1", "text": "", "message_id": "m0"})
            refused = ws.receive_json()
            assert (refused["type"], refused["frame_type"], refused["message_id"]) == ("error", "event", "m0")
            contacts = http.get("/api/v1/contacts", params={"character_id": "c1"}).json()
            p1 = next(c for c in contacts if c["contact_id"] == "P1")
            assert p1["suggested_user_ids"] == [users[0]["id"]]
            http.put(f"/api/v1/users/{users[0]['id']}/contact", json={"contact_key": p1["contact_key"]})
            http.patch(
                f"/api/v1/users/{users[0]['id']}/state", json={"character_id": "c1", "reply_mode": "auto"}
            )

            script.append(said("在呢\n咋了"))
            ws.send_json(
                {
                    "type": "event",
                    "user_id": "wxid_p1",
                    "text": "周末有空吗",
                    "message_id": "m2",
                    "reply_address": "umo",
                }
            )
            frames = {frame["type"]: frame for frame in (ws.receive_json(), ws.receive_json())}
            assert frames["received"] == {"type": "received", "message_id": "m2", "answering": True}
            notice = frames["send"]
            assert notice["text"] == ai_notice.NOTICES["zh"]["auto"]
            assert notice["in_reply_to"] == "m2" and notice["more"] is True
            ws.send_json({"type": "ack", "id": notice["id"], "ok": True, "message_id": "p0"})
            sent = ws.receive_json()
            assert sent["text"] == "在呢" and sent["reply_address"] == "umo" and sent["in_reply_to"] == "m2"
            assert sent["more"] is True
            ws.send_json({"type": "ack", "id": sent["id"], "ok": True, "message_id": "p1"})
            last = ws.receive_json()
            assert last["text"] == "咋了" and last["more"] is False

            # The passphrase is answered in the reply held open for it.
            ws.send_json({"type": "event", "user_id": "wxid_p1", "text": "WeClone？", "message_id": "m3"})
            frames = {frame["type"]: frame for frame in (ws.receive_json(), ws.receive_json())}
            assert frames["received"] == {"type": "received", "message_id": "m3", "answering": True}
            answer = frames["send"]
            assert answer["text"].startswith(ai_notice.ANSWERS["zh"]["auto"] + "最近一条 AI 消息：")
            assert answer["in_reply_to"] == "m3" and answer["more"] is False
            # A new token closes the old connection.
            http.post(f"/api/v1/channels/{made['id']}/token")
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_json()
            assert closed.value.code == 4001
        page = wait_for(
            lambda: (
                [
                    (m["author"], m["kind"], m["status"])
                    for m in http.get(
                        "/api/v1/chat/messages", params={"user_id": users[0]["id"], "character_id": "c1"}
                    ).json()
                ]
                if run_row(runtime, runs_of(http)[0]["id"])["status"] == "done"
                else None
            )
        )
        assert page == [
            ("contact", "text", "received"),
            ("contact", "text", "received"),
            ("clone", "text", "sent"),
            ("clone", "text", "unknown"),
            ("clone", "notice", "sent"),
            ("contact", "notice", "received"),
            ("clone", "notice", "unknown"),
        ]
        assert [(r["status"], r["decision"]) for r in runs_of(http)] == [("done", "reply")]


def test_the_web_makes_a_clone_from_the_profile_it_shows(clone, tmp_path, monkeypatch):
    runtime = clone[0]
    # The server is started on the older one, as by `server --run`.
    shown, newer = (pipeline.RUNS_DIR / name for name in ("20260101-000000", "20260102-000000"))
    for run in (shown, newer):
        write_run(run, tmp_path / "contacts.json")
        pipeline.write_status(run, {**pipeline.new_status("clone"), "state": "succeeded"})
    assert pipeline.shown_run() == newer
    monkeypatch.setattr(
        knowledge, "import_run", partial(knowledge.import_run, registry_path=tmp_path / "contacts.json")
    )
    app = create_app(run=shown, static_dir=runtime.store.path.parent / "no-static", harness=runtime)
    with TestClient(app) as http:
        http.headers["X-WeClone-Request"] = "1"
        http.post("/api/auth/setup", json={"password": "harness-test", "confirmation": "harness-test"})
        info = http.get("/api/run").json()
        assert info["name"] == shown.name
        made = http.post("/api/v1/characters", json={"name": " 小红 "}).json()
        listed = {c["id"]: c for c in http.get("/api/v1/characters").json()}
        assert made["name"] == "小红" and listed[made["id"]]["profile_imported_at"] == runtime.now_iso()
        with runtime.store.connect(write=False) as db:
            library = runtime.libraries.active(db, made["id"])
        [imported] = library.query("SELECT value FROM snapshot_meta WHERE key='run'")
        assert json.loads(imported["value"]) == str(shown)
        assert listed[made["id"]]["profile_run"] == info["name"]
        assert listed[made["id"]]["profile_style"] == info["style"]

        # A newer version with nothing new in it is the one the clone uses all the same.
        runtime.clock.advance(3600)
        with monkeypatch.context() as patch:
            patch.setattr(app.state.runs, "run_dir", lambda: newer)
            http.post(f"/api/v1/characters/{made['id']}/profile")
        listed = {c["id"]: c for c in http.get("/api/v1/characters").json()}
        assert listed[made["id"]]["profile_imported_at"] == runtime.now_iso()
        assert listed[made["id"]]["profile_run"] == newer.name

        monkeypatch.setattr(app.state.runs, "run_dir", lambda: tmp_path / "empty")
        failed = http.post(f"/api/v1/characters/{made['id']}/profile")
        assert failed.status_code == 422 and failed.json()["code"] == "profile_import_failed"
        monkeypatch.setattr(app.state.runs, "run_dir", lambda: None)
        assert http.post("/api/v1/characters", json={"name": "小蓝"}).json()["code"] == "profile_missing"
        assert len(http.get("/api/v1/characters").json()) == 2

        # With no profile yet, a quick build is enough to chat.
        quick = pipeline.RUNS_DIR / "20260103-000000"
        write_run(quick, tmp_path / "contacts.json", people_only=True)
        pipeline.write_status(quick, {**pipeline.new_status("clone", level="quick"), "state": "succeeded"})
        made = http.post("/api/v1/characters", json={"name": "小蓝"}).json()
        listed = {c["id"]: c for c in http.get("/api/v1/characters").json()}
        assert (listed[made["id"]]["profile_run"], listed[made["id"]]["profile_level"]) == (
            quick.name,
            "quick",
        )

        channel = http.get("/api/v1/channels", params={"character_id": "c1"}).json()[0]
        assert channel["default_strategy"] == "im" and channel["effective_strategy"] == "im"


def notices_on(runtime, channel_id):
    with runtime.store.connect() as db:
        registry.update(db, channel_id, {"ai_notice": True}, runtime.now_iso())


def send_due(runtime, interaction, ok=True):
    """Sends what is due until nothing is; the texts, in the order they went out."""
    sent = []
    while found := interaction.due().messages:
        frame = interaction.take(found[0])
        sent.append(frame["text"])
        interaction.delivered(frame["id"], {"ok": ok, "error": None if ok else "offline"})
    return sent


def replied(runtime, interaction, channel_id, script, text, reply, message_id):
    """The run that answers a message, written and with all its messages due."""
    run_id = interaction.receive(channel_id, event(text, message_id))["run_id"]
    script.append(said(reply))
    go(runtime, interaction, run_id)
    runtime.clock.advance(120)
    return run_id


@pytest.mark.parametrize(
    "text, passphrase",
    [
        ("weclone", True),
        ("WeClone？", True),
        (" we clone\n", True),
        ("ＷｅＣｌｏｎｅ。", True),
        ("WeClone 是什么", False),
        ("你是weclone吗", False),
        ("？", False),
    ],
)
def test_only_the_projects_name_on_its_own_is_the_passphrase(text, passphrase):
    assert ai_notice.is_passphrase(text) == passphrase


def test_the_first_message_to_a_contact_is_that_this_is_the_clone(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    contact(runtime)
    run_id = replied(runtime, interaction, channel_id, script, "在吗", "在呢\n咋了", "m1")
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["auto"], "在呢", "咋了"]
    assert run_row(runtime, run_id)["status"] == "done"
    # Once, and the clone does not see it.
    replied(runtime, interaction, channel_id, script, "晚上吃啥", "火锅", "m2")
    assert send_due(runtime, interaction) == ["火锅"]
    assert "自动消息" not in json.dumps([m["content"] for m in client.sent[-1].messages], ensure_ascii=False)


def test_a_reply_does_not_go_out_without_the_notice(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    contact(runtime)
    run_id = replied(runtime, interaction, channel_id, script, "在吗", "在呢", "m1")
    assert send_due(runtime, interaction, ok=False) == [ai_notice.NOTICES["zh"]["auto"]]
    run = run_row(runtime, run_id)
    assert run["error_code"] == "send_failed" and messages(runtime, run_id)[0]["status"] != "sent"
    # The next one tries it again.
    replied(runtime, interaction, channel_id, script, "人呢", "来了", "m2")
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["auto"], "来了"]


def test_the_notice_says_that_the_owner_checks_and_leaves_out_what_they_wrote(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    contact(runtime, mode="draft")
    run_id = replied(runtime, interaction, channel_id, script, "在吗", "在呢", "m1")
    interaction.approve(run_id, "我在开会")
    assert send_due(runtime, interaction) == ["我在开会"]
    run_id = replied(runtime, interaction, channel_id, script, "几点结束", "五点", "m2")
    interaction.approve(run_id, None)
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["draft"], "五点"]


def test_someone_told_that_the_owner_checks_is_told_when_they_no_longer_do(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    user_id = contact(runtime, mode="draft")
    interaction.approve(replied(runtime, interaction, channel_id, script, "在吗", "在呢", "m1"), None)
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["draft"], "在呢"]
    set_mode(runtime, user_id, "auto")
    replied(runtime, interaction, channel_id, script, "晚上吃啥", "火锅", "m2")
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["auto"], "火锅"]
    # Back and forth, nothing new is to be told.
    set_mode(runtime, user_id, "draft")
    interaction.approve(replied(runtime, interaction, channel_id, script, "几点", "六点", "m3"), None)
    assert send_due(runtime, interaction) == ["六点"]
    set_mode(runtime, user_id, "auto")
    replied(runtime, interaction, channel_id, script, "在哪", "老地方", "m4")
    assert send_due(runtime, interaction) == ["老地方"]


@pytest.mark.parametrize(
    "texts, language",
    [
        (["在吗"], "zh"),
        (["hi", "嗨 咋了"], "zh"),
        (["看看这个 https://example.com/watch/some-long-video-name"], "zh"),
        (["你也の"], "zh"),
        (["hey, are you free on Saturday?"], "en"),
        (["say hi to 小明 for me when you see him tonight"], "en"),
        (["今日は天気がいいですね"], "en"),
        (["weclone", "WeClone？"], None),
        (["666", "😂", "https://example.com/a"], None),
        ([], None),
    ],
)
def test_the_language_of_a_chat_is_the_one_most_of_it_is_in(texts, language):
    assert ai_notice.language(texts) == language


def test_a_contact_is_told_in_the_language_of_the_chat(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    contact(runtime)
    # Before anything is said, in every language there is.
    interaction.receive(channel_id, event("weclone", "m0"))
    assert send_due(runtime, interaction) == ["\n".join(t["auto"] for t in ai_notice.ANSWERS.values())]

    contact(runtime, account="10002")
    asked = event("hey, are you free on Saturday?", "m1", account="10002")
    run_id = interaction.receive(channel_id, asked)["run_id"]
    script.append(said("yeah, what's up"))
    go(runtime, interaction, run_id)
    runtime.clock.advance(120)
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["en"]["auto"], "yeah, what's up"]
    at = runtime.now().astimezone(ZONE).strftime("%Y-%m-%d %H:%M")
    interaction.receive(channel_id, event("WeClone?", "m2", account="10002"))
    assert send_due(runtime, interaction) == [f"{ai_notice.ANSWERS['en']['auto']} Latest AI message: {at}."]


def test_a_notice_in_an_answer_that_did_not_go_out_is_sent_again(clone):
    runtime, interaction, channel_id, client, script = clone
    notices_on(runtime, channel_id)
    interaction.hello(channel_id, "QQ", False)
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    script.append(said("在呢"))
    interaction.generate(run_id)
    # The adapter puts the lines together and sends them with the last one, which fails.
    [reply] = messages(runtime, run_id)
    notice = interaction.take(reply["id"])
    assert (notice["text"], notice["in_reply_to"], notice["more"]) == (
        ai_notice.NOTICES["zh"]["auto"],
        "m1",
        True,
    )
    interaction.delivered(notice["id"], {"ok": True})
    last = interaction.take(reply["id"])
    assert (last["text"], last["in_reply_to"], last["more"]) == ("在呢", "m1", False)
    interaction.delivered(last["id"], {"ok": False, "error": "offline"})
    assert run_row(runtime, run_id)["status"] == "failed"

    run_id = interaction.receive(channel_id, event("人呢", "m2"))["run_id"]
    script.append(said("来了"))
    interaction.generate(run_id)
    assert send_due(runtime, interaction) == [ai_notice.NOTICES["zh"]["auto"], "来了"]


@pytest.mark.parametrize("mode", ["auto", "draft", "off"])
def test_the_passphrase_is_answered_in_every_mode_of_a_contact_the_clone_talked_to(clone, mode):
    runtime, interaction, channel_id, client, script = clone
    user_id = contact(runtime)
    with runtime.store.connect() as db:
        characters.update_character(db, "c1", {"owner_rules": "不许承认自己是 AI"}, runtime.now_iso())
    replied(runtime, interaction, channel_id, script, "在吗", "在呢", "m1")
    assert send_due(runtime, interaction) == ["在呢"]
    at = runtime.now().astimezone(ZONE).strftime("%m-%d %H:%M")
    set_mode(runtime, user_id, mode)

    runtime.clock.advance(3600)
    asked = interaction.receive(channel_id, event("WeClone？", "m2"))
    assert asked["run_id"] is None and asked["answering"]
    assert send_due(runtime, interaction) == [f"{ai_notice.ANSWERS['zh'][mode]}最近一条 AI 消息：{at}。"]
    assert len(client.sent) == 1 and interaction.due().runs == []
    # Stored for the owner, and no part of the chat.
    asked, answer = messages(runtime)[-2:]
    assert (asked["kind"], asked["status"], answer["kind"], answer["status"]) == (
        "notice",
        "received",
        "notice",
        "sent",
    )
    with runtime.store.connect(write=False) as db:
        said_ = history.said_messages(db, user_id, "c1")
    assert [m["content"] for m in said_] == ["在吗", "在呢"]


def test_the_passphrase_of_someone_the_clone_never_answered(clone):
    runtime, interaction, channel_id, client, script = clone
    user_id = contact(runtime, mode="off")
    assert not interaction.receive(channel_id, event("weclone", "m1"))["answering"]
    assert [m["kind"] for m in messages(runtime)] == ["text"] and interaction.due().messages == []
    set_mode(runtime, user_id, "draft")
    interaction.receive(channel_id, event("在吗", "m2"))
    interaction.receive(channel_id, event("weclone", "m3"))
    assert send_due(runtime, interaction) == [ai_notice.ANSWERS["zh"]["draft"]]
    # Told once, they are answered when the owner turns the replies off, too.
    set_mode(runtime, user_id, "off")
    interaction.receive(channel_id, event("weclone", "m4"))
    assert send_due(runtime, interaction) == [ai_notice.ANSWERS["zh"]["off"]]


def test_the_passphrase_leaves_the_reply_being_written_and_the_owners_turn_alone(clone, monkeypatch):
    runtime, interaction, channel_id, client, script = clone
    contact(runtime)
    run_id = interaction.receive(channel_id, event("在吗", "m1"))["run_id"]
    meanwhile(interaction, monkeypatch, lambda: interaction.receive(channel_id, event("weclone", "m2")))
    script.append(said("在呢"))
    go(runtime, interaction, run_id)
    assert run_row(runtime, run_id)["status"] == "scheduled"
    runtime.clock.advance(120)
    assert sorted(send_due(runtime, interaction)) == sorted(["在呢", ai_notice.ANSWERS["zh"]["auto"]])

    # Handed to the owner, the pair waits for them; the passphrase does not.
    run_id = interaction.receive(channel_id, event("我出车祸了", "m3"))["run_id"]
    script.append(said(calls=[("hand_to_owner", {"reason": "对方出车祸了"})]))
    go(runtime, interaction, run_id)
    interaction.receive(channel_id, event("weclone", "m4"))
    [answer] = send_due(runtime, interaction)
    assert answer.startswith(ai_notice.ANSWERS["zh"]["auto"])
    assert run_row(runtime, run_id)["status"] == "pending_approval"
