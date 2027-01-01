import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from weclone.core.inference import llm_client
from weclone.core.inference.llm_client import LLMResponse
from weclone.core.inference.model_prices import Price, in_windows, lookup
from weclone.core.inference.usage import Meter, RequestsFailing, UsageLimitReached, read_usage
from weclone.data.agent import build_cost, build_levels, distill_profile
from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.agent.llm_cache import LLMCache

DEEPSEEK = "https://api.deepseek.com"


def test_a_named_service_gets_its_own_price_and_any_other_the_median():
    official = lookup(DEEPSEEK, "deepseek-flash")
    assert (official.source, official.vendor) == ("official", "deepseek") and official.off_peak
    # A relay, or the model id a router gives it, gets what the providers listing it charge in the middle.
    relayed = lookup("https://relay.example/v1", "DeepSeek-AI/DeepSeek-Flash")
    assert relayed.source == "market" and relayed.vendor is None and relayed.off_peak is None
    assert lookup(DEEPSEEK, "no-such-model-anywhere") is None and lookup(DEEPSEEK, "") is None


def test_off_peak_windows_run_in_utc_on_iso_weekdays():
    windows = lookup(DEEPSEEK, "deepseek-flash").off_peak["windows"]
    # Monday 11:00 and 15:00 in Beijing are peak, 13:00 and the evening are not, nor is a Saturday.
    assert not in_windows(windows, datetime(2026, 11, 9, 3, tzinfo=timezone.utc))
    assert not in_windows(windows, datetime(2026, 11, 9, 7, tzinfo=timezone.utc))
    assert in_windows(windows, datetime(2026, 11, 9, 5, tzinfo=timezone.utc))
    assert in_windows(windows, datetime(2026, 11, 9, 23, 30, tzinfo=timezone.utc))
    assert in_windows(windows, datetime(2026, 11, 14, 3, tzinfo=timezone.utc))
    # A span past midnight belongs to the day it starts on: Friday night runs into Saturday, not Monday into Tuesday.
    friday_night = [{"hours_utc": "22:00-06:00", "weekdays": [5]}]
    assert in_windows(friday_night, datetime(2026, 11, 13, 23, tzinfo=timezone.utc))
    assert in_windows(friday_night, datetime(2026, 11, 14, 2, tzinfo=timezone.utc))
    assert not in_windows(friday_night, datetime(2026, 11, 13, 2, tzinfo=timezone.utc))


def test_a_request_is_priced_by_cache_hits_input_and_output():
    price = Price(1e-6, 4e-6, 1e-7, "official", "deepseek", "2026-11-08", {"input": 5e-7, "windows": []})
    assert price.cost(1000, 600, 100) == pytest.approx(600e-7 + 400e-6 + 400e-6)
    assert price.cost(1000, 600, 100, off_peak=True) == pytest.approx(600e-7 + 400 * 5e-7 + 400e-6)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
            (10, 4, 5, 3),
        ),
        ({"prompt_tokens": 10, "completion_tokens": 5, "prompt_cache_hit_tokens": 6}, (10, 6, 5, 0)),
        (
            {"input_tokens": 9, "cached_input_tokens": 2, "output_tokens": 4, "reasoning_output_tokens": 1},
            (9, 2, 4, 1),
        ),
        ({"prompt_tokens": 3, "completion_tokens": 1, "prompt_tokens_details": None}, (3, 0, 1, 0)),
        ({"total_tokens": 4}, None),
        (None, None),
    ],
)
def test_usage_is_read_from_each_service_shape(raw, expected):
    assert read_usage(raw) == (tuple(expected) if expected else None)


def test_the_meter_prices_each_attempt_at_the_time_it_ends():
    meter = Meter()
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    meter.record(usage)
    assert meter.totals()["cost"] is None
    meter.price = lookup(DEEPSEEK, "deepseek-flash")
    meter.record(usage, at=datetime(2026, 11, 9, 3, tzinfo=timezone.utc))
    meter.record(usage, at=datetime(2026, 11, 14, 3, tzinfo=timezone.utc))
    meter.record(None)
    totals = meter.totals()
    peak = meter.price.cost(1000, 0, 100)
    assert totals["cost"] == pytest.approx(peak * 1.5)
    assert (totals["requests"], totals["unmetered"], totals["input_tokens"]) == (4, 1, 3000)


def chat(count, name="a"):
    """Samples of distinct text, all older than the chat's last two weeks but the last one."""
    return [
        {
            "id": str(index),
            "time": f"2026-01-{1 if index < count - 1 else 28:02d}T10:00:00",
            "messages": [{"role": "assistant", "content": f"{name}{index}" + "字" * 30}],
        }
        for index in range(count)
    ]


def settings(**extra):
    return SimpleNamespace(
        **{
            **vars(distill_profile.default_args()),
            "llm_provider": "api",
            "base_url": DEEPSEEK,
            "model_name": "deepseek-flash",
            "batch_size": 10,
            "launch_interval": 0.0,
            "config_path": None,
            **extra,
        }
    )


def test_requests_are_the_windows_of_samples_without_an_answer():
    args = settings()
    plan, pending = build_cost.count([chat(20), chat(3, "b")], args, "assistant")
    # Windows of at most eight samples, with each chat's last sample on its own as the only recent one: 19 + 1 and
    # 2 + 1 samples make 3 + 1 and 1 + 1 windows, for profile and event alike.
    assert plan["distill_profile"] == plan["distill_event"] == len(pending["state"]) == 6
    assert plan["later"] == round(12 * build_cost.LATER_REQUESTS) and plan["style"] == 0
    window = pending["state"][0]
    LLMCache().put_many(
        (distill_profile.sample_cache_key(sample, task="state", target_role="assistant"), "t", [], "m")
        for sample in window
    )
    plan, _ = build_cost.count([chat(20), chat(3, "b")], args, "assistant")
    assert plan["distill_profile"] == 5 and plan["distill_event"] == 6


def test_the_standard_level_reads_the_sessions_that_tell_the_most(monkeypatch):
    # The square roots of 100, 25 and 1 share 16 sessions about 10 : 5 : 1, and no contact gives more than it has.
    assert build_levels.shares([100, 25, 1], 16) == [10, 5, 1]
    assert build_levels.shares([3, 2], 200) == [3, 2]
    monkeypatch.setattr(build_levels, "STANDARD_SESSIONS", 3)
    chats = [chat(40), chat(4, "b")]
    for index, sessions in enumerate(chats):
        for session in sessions:
            session["id"] = f"{index}-{session['id']}"
    # Old, said by the contact, and recent: only the last one is worth reading.
    chats[0][0]["messages"][0]["content"] *= 9
    chats[0][38]["messages"] = [{"role": "user", "content": "字" * 900}]
    chats[0][37]["messages"][0]["content"] *= 9
    chosen = build_levels.standard_sessions(chats)
    assert len(chosen) == 3 and "0-37" in chosen and not chosen & {"0-0", "0-38"}
    assert any(sid.startswith("1-") for sid in chosen)

    standard, pending = build_cost.count(chats, settings(), "clone", True, "standard")
    full, _ = build_cost.count(chats, settings(), "clone", True)
    asked = {sample.item["id"] for window in pending["state"] for sample in window}
    assert asked == chosen and standard["later"] < full["later"]
    assert standard["style"] > 0 and full["style"] > 0


def probe_windows(seconds=4.0, output=200, reasoning=0, metered=True):
    return [
        {
            "task": "state",
            "chars": 2000,
            "metered": metered,
            "input_tokens": 1000,
            "cached_tokens": 500,
            "output_tokens": output + index * 20,
            "reasoning_tokens": reasoning,
            "seconds": seconds + index * 0.2,
        }
        for index in range(10)
    ]


@pytest.mark.parametrize(
    "start,seconds,expected",
    [
        (datetime(2026, 11, 9, 3, 59, 30, tzinfo=timezone.utc), 20, 0.0),
        (datetime(2026, 11, 9, 3, 59, 30, tzinfo=timezone.utc), 40, 0.25),
        (datetime(2026, 11, 9, 3, 55, tzinfo=timezone.utc), 360, 1 / 6),
    ],
)
def test_off_peak_share_only_counts_time_during_the_build(start, seconds, expected):
    price = build_cost.price_of(settings())
    assert build_cost.off_peak_share(price, start, seconds) == pytest.approx(expected)


def test_the_estimate_shows_only_what_is_known():
    args = settings()
    plan = {"distill_profile": 100, "distill_event": 2, "later": 22, "later_chars": 48000, "style": 0}
    before = build_cost.describe(plan, None, args)
    assert before["requests"] == 124 and before["probe_requests"] == 5 + 2
    assert before["probe"] is None and before["cost"] is None and before["seconds"] is None
    assert before["can_limit"] and not build_cost.can_limit(settings(extra_body={"max_tokens": 2000}))
    probe = {"at": "2026-11-09T00:00:00+00:00", "windows": probe_windows(reasoning=100)}
    # DeepSeek's weekday peak runs 01:00–04:00 UTC, a Saturday is off-peak all day.
    after = build_cost.describe(plan, probe, args, start=datetime(2026, 11, 9, 1, tzinfo=timezone.utc))
    assert after["probe"]["requests"] == 10 and after["seconds"]["low"] < after["seconds"]["high"]
    cost = after["cost"]
    assert 0 < cost["low"] < cost["high"] and cost["per_request"]["low"] < cost["per_request"]["high"]
    assert (
        cost["source"] == "official"
        and cost["vendor"] == "deepseek"
        and cost["off_peak_share"] == 0
        and cost["off_peak_saving"] == pytest.approx(0.5, abs=0.05)
    )
    weekend = build_cost.describe(plan, probe, args, start=datetime(2026, 11, 14, 1, tzinfo=timezone.utc))[
        "cost"
    ]
    assert weekend["off_peak_share"] == 1 and weekend["high"] == pytest.approx(cost["high"] / 2, rel=0.05)
    # Two hours from an hour before the peak ends: half of it off-peak.
    price = build_cost.price_of(args)
    assert build_cost.off_peak_share(price, datetime(2026, 11, 9, 3, tzinfo=timezone.utc), 7200) == 0.5
    # A model the table does not have keeps its tokens and time; a service without usage keeps its time.
    unpriced = build_cost.describe(plan, probe, settings(model_name="house-model"))
    assert unpriced["cost"] is None and unpriced["input_tokens"] > 0 and unpriced["seconds"]
    silent = build_cost.describe(plan, {"at": "x", "windows": probe_windows(metered=False)}, args)
    assert silent["unmetered"] and silent["input_tokens"] is None and silent["seconds"]
    # Codex has tokens and no money, and starts a request a second however many may run; only the wait for the last
    # answers of each step depends on how long a request takes.
    codex = build_cost.describe(
        plan, probe, settings(llm_provider="codex_exec", batch_size=40, launch_interval=1.0)
    )
    assert codex["cost"] is None and codex["input_tokens"] == after["input_tokens"]
    seconds = codex["probe"]["seconds"]
    waits = 2 * seconds + build_cost.LATER_STEPS * build_cost.LATER_SECONDS * seconds
    assert 124 < codex["seconds"]["low"] < 124 + waits < codex["seconds"]["high"]


class FakeClient:
    """Answers each window with an empty result per sample and DeepSeek-shaped usage, one request at a time."""

    max_workers = 1

    def __init__(self, fail=False, answers=None, retried=False):
        self.fail = fail
        # How many requests are answered before the usage limit, if there is one.
        self.answers = answers
        # Each answer came on the client's second attempt, as after an empty response.
        self.retried = retried
        self.stopped = None
        self.sent = []

    def generate(self, request):
        self.sent.append(request)
        if self.answers is not None and len(self.sent) > self.answers:
            self.stopped = UsageLimitReached("You've hit your usage limit.")
            return LLMResponse(ok=False, error=str(self.stopped))
        if self.fail:
            return LLMResponse(ok=False, error="AuthenticationError: bad key")
        task = request.metadata["task"].removesuffix("_distill")
        empty = [] if task == "state" else {"surface_events": []}
        # The prompt numbers the samples by their place in the window.
        places = range(1, len(request.metadata["sample_ids"]) + 1)
        results = [{"sample_id": str(place), f"{task}_memories": empty} for place in places]
        usage = {"prompt_tokens": 1200, "completion_tokens": 300, "prompt_cache_hit_tokens": 800}
        return LLMResponse(
            ok=True,
            text=json.dumps({"results": results}),
            parsed_json={"results": results},
            model="deepseek-flash",
            elapsed_s=3.0,
            metadata={"usage": usage} | ({"attempt_usages": [usage, usage]} if self.retried else {}),
        )

    def close(self):
        pass


@pytest.fixture
def configured(storage, tmp_path, monkeypatch):
    config = storage(
        extra={
            "agent_distill_args": {"llm_provider": "api"},
            "make_dataset_args": {
                "platform": "chat",
                "base_url": DEEPSEEK,
                "llm_api_key": "k",
                "model_name": "deepseek-flash",
            },
        }
    )
    monkeypatch.setattr(build_cost, "chats_of_sources", lambda: [chat(30), chat(12, "b")])
    return config


def test_a_probe_measures_real_windows_and_caches_their_answers(configured, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *args, **kwargs: client)
    before = build_cost.estimate(configured, "assistant")["full"]
    assert before["probe"] is None
    probed = build_cost.probe(configured, "assistant")["full"]
    assert len(client.sent) == 2 * build_cost.PROBE_WINDOWS
    assert probed["probe"]["input_tokens"] == 1200 and probed["cost"]["source"] == "official"
    # The probed windows are answered now, and the estimate keeps the probe for these settings only.
    after = build_cost.estimate(configured, "assistant")["full"]
    assert after["requests"] == before["requests"] - 2 * build_cost.PROBE_WINDOWS
    assert after["probe"] == probed["probe"]
    stored = json.loads(build_cost.probes_path().read_text())
    assert len(stored) == 1 and "AuthenticationError" not in json.dumps(stored)
    config = json.loads(configured.read_text())
    # Larger windows send more per request, so they need a trial of their own, as another model does.
    config["agent_distill_args"]["max_content_chars"] = 800
    configured.write_text(json.dumps(config))
    assert build_cost.estimate(configured, "assistant")["full"]["probe"] is None
    del config["agent_distill_args"]["max_content_chars"]
    config["make_dataset_args"]["model_name"] = "deepseek-v4-pro"
    configured.write_text(json.dumps(config))
    assert build_cost.estimate(configured, "assistant")["full"]["probe"] is None


def test_the_later_stages_scale_by_what_an_update_sends_or_else_by_everything(configured, monkeypatch):
    monkeypatch.setattr(build_cost, "LATER_REQUESTS", 1.0)
    monkeypatch.setattr(build_cost, "LATER_SCRATCH", (1.0, 1.0))

    def later(**kwargs):
        return build_cost.estimate(configured, "assistant", **kwargs)["full"]["plan"]["later"]

    args = build_cost.llm_settings(configured)
    _, pending = build_cost.count(build_cost.chats_of_sources(), args, "assistant")
    everything = sum(len(windows) for windows in pending.values())
    LLMCache().put_many(
        (distill_profile.sample_cache_key(sample, task="state", target_role="assistant"), "t", [], "m")
        for sample in pending["state"][0]
    )
    _, pending = build_cost.count(build_cost.chats_of_sources(), args, "assistant")
    left = sum(len(windows) for windows in pending.values())
    assert left < everything
    # With no profile shown, the build organizes everything from scratch.
    assert later() == everything
    monkeypatch.setattr(pipeline, "shown_run", lambda: Path("shown"))
    assert later() == left and later(reorganize=True) == everything


def test_a_probe_that_gets_no_answer_says_why(configured, monkeypatch):
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *args, **kwargs: FakeClient(fail=True))
    with pytest.raises(RuntimeError, match="bad key"):
        build_cost.probe(configured, "assistant")
    assert not build_cost.probes_path().exists()


def test_a_probe_counts_every_attempt_the_client_sent(configured, monkeypatch):
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *args, **kwargs: FakeClient(retried=True))
    assert build_cost.probe(configured, "assistant")["full"]["probe"]["input_tokens"] == 2 * 1200


def test_a_probe_that_meets_the_usage_limit_keeps_the_answers_it_got(configured, monkeypatch):
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *args, **kwargs: FakeClient(answers=3))
    before = build_cost.estimate(configured, "assistant")["full"]["requests"]
    with pytest.raises(UsageLimitReached, match="usage limit"):
        build_cost.probe(configured, "assistant")
    assert build_cost.estimate(configured, "assistant")["full"]["requests"] == before - 3


def test_a_stage_that_met_the_usage_limit_ends_the_build(tmp_path, monkeypatch, storage):
    storage()
    meter = Meter()
    monkeypatch.setattr(pipeline, "METER", meter)
    meter.limit = "left over from an earlier build"
    build = pipeline.Build(tmp_path, "clone")
    assert meter.limit is None
    # A stage that goes on without the answers, as the summaries do, still ends the build.
    with pytest.raises(UsageLimitReached, match="3:05 PM"), build.running():
        with build.stage("snapshot"):
            pass
        with build.stage("distill_profile"):
            meter.limit = "You've hit your usage limit. Try again at 3:05 PM."
        with build.stage("distill_event"):
            pass
    status = pipeline.read_status(tmp_path)
    assert status["state"] == "failed" and status["error"]["key"] == "distill_profile"
    assert status["error"]["type"] == "UsageLimitReached" and "3:05 PM" in status["error"]["message"]
    assert status["stages"][2]["state"] == "pending"
    # A stage that fails over the missing answers reports the limit, not its own error.
    meter.limit = None
    build = pipeline.Build(tmp_path, "clone")
    with pytest.raises(UsageLimitReached) as raised, build.running(), build.stage("organize"):
        meter.limit = "You've hit your usage limit."
        raise RuntimeError("3 LLM tasks failed")
    assert isinstance(raised.value.__cause__, RuntimeError)


def test_a_build_whose_requests_keep_failing_stops_with_their_status(tmp_path, monkeypatch, storage):
    storage()
    meter = Meter()
    monkeypatch.setattr(pipeline, "METER", meter)
    build = pipeline.Build(tmp_path, "assistant", workers=2)
    with pytest.raises(RequestsFailing), build.running(), build.stage("distill_profile"):
        for _ in range(2):
            meter.ended(("APIStatusError: Error code: 402 - Insufficient Balance", 402))
        # The stage fails over the missing answers, and the build says why they are missing.
        raise RuntimeError("用户画像抽取的 2 次请求全部失败")
    status = pipeline.read_status(tmp_path)
    assert status["error"]["type"] == "RequestsFailing" and status["error"]["status"] == 402
    assert "Insufficient Balance" in status["error"]["message"]
    # The next build starts without the failures of this one.
    pipeline.Build(tmp_path, "assistant", workers=2)
    assert meter.stopped() is None


def test_the_status_keeps_what_each_stage_used(tmp_path, monkeypatch, storage):
    storage()
    meter = Meter()
    monkeypatch.setattr(pipeline, "METER", meter)
    meter.price = lookup(DEEPSEEK, "deepseek-flash")
    meter.record({"prompt_tokens": 1, "completion_tokens": 1})  # before the build
    build = pipeline.Build(tmp_path, "assistant")
    with build.stage("distill_profile"):
        build.progress(0, 4)
        meter.record({"prompt_tokens": 1000, "completion_tokens": 100})
        meter.record(None)
        build.progress(4, 4)
    status = pipeline.read_status(tmp_path)
    stage = next(stage for stage in status["stages"] if stage["key"] == "distill_profile")
    assert (stage["done"], stage["total"], stage["unit"]) == (4, 4, "requests")
    assert stage["usage"]["requests"] == status["usage"]["requests"] == 2
    assert stage["usage"]["unmetered"] == 1 and stage["usage"]["cost"] > 0
    assert status["stages"][0]["usage"] is None


@pytest.mark.parametrize("level", ["standard", "full"])
def test_clone_trial_shares_style_batches_and_keeps_style_prices_separate(configured, monkeypatch, level):
    from weclone.prompts.clone_style import PROMPT

    class PricedClient(FakeClient):
        def generate(self, request):
            if request.metadata["task"] != "clone_style":
                return super().generate(request)
            self.sent.append(request)
            chats = json.loads(request.messages[0]["content"].removeprefix(PROMPT))
            answers = {who[1:]: {} for chat in chats for who, _ in chat if who.startswith("B")}
            return LLMResponse(
                ok=True,
                parsed_json={"results": answers},
                elapsed_s=10,
                metadata={"usage": {"prompt_tokens": 10000, "completion_tokens": 20000}},
                model="deepseek-flash",
            )

    client = PricedClient()
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *a, **k: client)
    monkeypatch.setattr(build_cost, "chats_of_sources", lambda: [chat(120)])
    assert build_cost.estimate(configured, "clone")["full"]["probe_requests"] == 15
    # An earlier trial without style cannot price either level.
    build_cost.probe(configured, "assistant")
    before = build_cost.estimate(configured, "clone")
    assert before["full"]["probe"] is None and before["standard"]["probe"] is None
    client.sent.clear()
    trial = build_cost.probe(configured, "clone", level=level)
    priced = trial[level]
    assert len(client.sent) == 15 and priced["probe"]["requests"] == 15
    assert sum(r.metadata["task"] == "clone_style" for r in client.sent) == 5
    assert before[level]["plan"]["style"] == 15
    # Both selections include all 120 sessions. A full build reuses a standard trial's answers.
    assert trial["standard"]["plan"]["style"] == trial["full"]["plan"]["style"] == 10
    assistant = build_cost.estimate(configured, "assistant")["full"]
    assert priced["output_tokens"] - assistant["output_tokens"] == 10 * 20000
    assert priced["style_unit_cost"] > 0 and priced["cost"]["low"] > assistant["cost"]["high"]
    work = build_cost.clone.pending_batches([chat(120)], level)
    assert len(work) == 10
    assert sum(len(batch) for batch in work) == 80
    # The remaining style batches can be priced even when every memory already has an answer.
    args = build_cost.llm_settings(configured)
    plan = {"distill_profile": 0, "distill_event": 0, "later": 0, "later_chars": 0, "style": 10}
    style = build_cost.describe(plan, {"at": "x", "style": build_cost.saved_probe(args)["style"]}, args)
    assert style["output_tokens"] == 200000 and style["cost"]["low"] > 0


@pytest.mark.parametrize(
    "level, samples, days, population", [("standard", 200, 365, 638), ("full", 0, 0, 640)]
)
def test_style_preview_uses_the_snapshot_selection_and_does_not_register_contacts(
    configured, tmp_path, level, samples, days, population
):
    from weclone.data.agent import chat_snapshot
    from weclone.data.agent.distill_style import clone, run
    from weclone.utils import secure_storage

    registry = tmp_path / "contacts.json"
    people = tmp_path / "people"
    people.mkdir()
    contacts = {}
    for who in ("b", "a"):
        sessions = [[dict(item["messages"][0], time=item["time"])] for item in chat(320, who)]
        sessions[0][0]["time"] = "2020-01-01T10:00:00"
        contacts[who] = (who, sessions, 0)
    ids = chat_snapshot.contact_ids(contacts, registry, preview=True)
    assert not registry.exists() and ids == {"a": "P1", "b": "P2"}
    chats = [
        chat_snapshot.session_items(k, sessions, who, ids[k]) for k, (who, sessions, _) in contacts.items()
    ]
    preview = clone.pending_batches(chats, level)
    assert chat_snapshot.contact_ids(contacts, registry) == ids
    for items in chats:
        secure_storage.write_json(people / (items[0]["chat_with_id"] + ".json"), items)
    args = run.parse_args(
        ["--input-dir", str(people), "--clone", "--llm-samples", str(samples), "--window-days", str(days)]
    )
    inputs = run.prepare_inputs(args)
    actual = clone.plan(inputs["records"], inputs["grouping"], args.llm_samples)
    assert actual.sampling["population"] == population
    assert actual.sampling["selected"] == (samples or population)
    assert preview == actual.pending
    # A changed ordering on disk or a cached answer must not force another paid request.
    LLMCache().put_many([(preview[0][0].key, "clone_style", [{}], "test")])
    assert (
        clone.pending_batches(chats[::-1], level)
        == clone.plan(inputs["records"], inputs["grouping"], args.llm_samples).pending
    )

    if level == "standard":
        LLMCache().put_many((p.key, "clone_style", [{}], "test") for p in actual.parts)
        assert not clone.pending_batches(chats, "standard")
        remaining = clone.pending_batches(chats, "full")
        assert sum(map(len, remaining)) == 640 - 200


def test_quick_build_has_no_model_requests(configured):
    plan, pending = build_cost.count([chat(20)], settings(), "clone", level="quick")
    assert not pending and not any(plan.values())
    assert build_cost.probe(configured, "clone", level="quick") == {}


def test_a_limit_stops_the_stage_and_resets_for_the_next_run(tmp_path, monkeypatch, storage):
    from weclone.core.inference.usage import CostLimitReached

    storage()
    meter = Meter()
    monkeypatch.setattr(pipeline, "METER", meter)
    meter.price = lookup(DEEPSEEK, "deepseek-flash")
    build = pipeline.Build(tmp_path, "clone", workers=2, cost_limit_usd=0.000001)
    with pytest.raises(CostLimitReached), build.running(), build.stage("style"):
        meter.reserve({"messages": []})
    status = pipeline.read_status(tmp_path)
    assert status["cost_limit_usd"] == 0.000001
    assert status["error"]["type"] == "CostLimitReached" and status["error"]["key"] == "style"
    assert status["usage"]["requests"] == 0
    assert meter.stopped() is None and meter.reserve({}) == 0
