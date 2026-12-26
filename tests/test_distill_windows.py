import json
import threading

import pytest

from tests.fake_llm import FakeClient
from weclone.core.inference.llm_client import LLMResponse
from weclone.data.agent import distill_event, distill_profile
from weclone.data.agent.distill_profile import FileStats
from weclone.data.agent.distill_windows import (
    ChatSample,
    content_chars,
    group_samples,
    render_sample,
    sample_cache_key,
    split_window_response,
    window_prompt,
)
from weclone.data.agent.llm_cache import LLMCache
from weclone.prompts.distill_memory import build_window_extract_prompt


def sample(sid, size=20, recent=False):
    item = {
        "id": sid,
        "time": "2025-01-20" if recent else "2025-01-01",
        "messages": [{"role": "assistant", "content": "字" * size}],
    }
    return ChatSample(int(sid), str(sid), item, recent)


def result(sid, task):
    common = {"tags": ["职业发展"], "importance": 2, "confidence": 4}
    if task == "state":
        value = [{"type": "stable_fact", "content": f"画像 {sid}", **common}]
    else:
        value = {
            "surface_events": [{"surface_event": f"事件 {sid}", "event_types": ["daily_event"], **common}]
        }
    return {"sample_id": sid, f"{task}_memories": value}


def response(ids, task):
    """An answer to the window of these samples, naming each by its place in the window, as the prompt numbers it."""
    rows = [{**result(sid, task), "sample_id": str(place)} for place, sid in enumerate(ids, 1)]
    return LLMResponse(ok=True, parsed_json={"results": rows[::-1]}, metadata={"usage": {"input_tokens": 100}})


def test_window_limits_recency_and_oversized_singletons():
    samples = [sample(0, 250), sample(1, 150), sample(2, 1), sample(3, 401)]
    samples += [sample(i, 1, recent=True) for i in range(4, 14)]
    groups = group_samples(samples, max_samples=8, max_content_chars=400)
    assert [[s.sample_id for s in g] for g in groups] == [
        ["0", "1"],
        ["2"],
        [str(i) for i in range(4, 12)],
        ["12", "13"],
        ["3"],
    ]
    assert groups[-1][0].item["messages"][0]["content"] == "字" * 401


def test_plain_format_counts_only_normalized_chat_content():
    item = {
        "time": "2025-01-01",
        "messages": [
            {"role": "system", "content": "ignored" * 100},
            {"role": "user", "content": " 甲\r\n乙 "},
            {"role": "assistant", "content": " 丙 "},
        ],
    }
    assert content_chars(item) == 4
    assert render_sample(item, sample_id="12", target_role="user") == "#12\n<我>:甲\n乙\n<对方>:丙"


@pytest.mark.parametrize("recent", [False, True])
def test_window_prompt_fills_placeholders(recent):
    state = build_window_extract_prompt("state", include_current_state=recent)
    event = build_window_extract_prompt("event")
    for prompt in (state, event):
        assert prompt.count("{{") == 1 and prompt.endswith("{{CHAT_SAMPLES}}")
    assert ("current_state" in state) == recent


@pytest.mark.parametrize("task", ["state", "event"])
def test_samples_are_numbered_by_place_and_answers_name_them_back(task):
    samples = [sample(5), sample(7)]
    prompt = window_prompt(samples, task=task, target_role="assistant")
    assert "#1\n" in prompt and "#2\n" in prompt and "#5" not in prompt and "#7" not in prompt
    # Named as written, by its header line, or as a number.
    for names in (["1", "2"], ["#1", 2]):
        r = response(["5", "7"], task)
        for row, name in zip(r.parsed_json["results"][::-1], names):
            row["sample_id"] = name
        parsed = split_window_response(r, samples, task)
        assert set(parsed) == {"5", "7"}
    [memory] = parsed["5"]["memories" if task == "state" else "surface_events"]
    assert memory["content" if task == "state" else "surface_event"].endswith(" 5")


@pytest.mark.parametrize(
    "defect", ["duplicate", "duplicate header", "missing", "unknown", "tags", "type", "recent", "truncated"]
)
def test_invalid_state_windows_are_rejected(defect):
    samples = [sample(1), sample(2)]
    r = response(["1", "2"], "state")
    rows = r.parsed_json["results"]
    if defect == "duplicate":
        rows[1]["sample_id"] = rows[0]["sample_id"]
    elif defect == "duplicate header":
        rows[1]["sample_id"] = "#" + rows[0]["sample_id"]
    elif defect == "missing":
        rows.pop()
    elif defect == "unknown":
        rows[0]["sample_id"] = "999"
    elif defect == "tags":
        del rows[0]["state_memories"][0]["tags"]
    elif defect == "type":
        rows[0]["state_memories"][0]["type"] = []
    elif defect == "recent":
        rows[0]["state_memories"][0]["type"] = "current_state"
    else:
        r.finish_reason = "length"
    with pytest.raises(ValueError):
        split_window_response(r, samples, "state")


def chats(count, size=20):
    """Samples with different text, so none shares another's cached answer."""
    items = [sample(i, size).item for i in range(count)]
    for i, item in enumerate(items):
        item["messages"][0]["content"] = f"{i}" + "字" * (size - len(str(i)))
    return items


def file_options(tmp_path, client, **changes):
    options = {
        "output_dir": tmp_path / "output",
        "target_role": "assistant",
        "provider": "codex_exec",
        "model": "configured-model",
        "effort": "low",
        "client": client,
        "cache": LLMCache(tmp_path / "cache.sqlite"),
        "max_tokens": None,
        "batch_size": 2,
        "limit_records": None,
        "dry_run": False,
        "indent": 2,
    }
    return {**options, **changes}


@pytest.mark.parametrize("task,module", [("state", distill_profile), ("event", distill_event)])
def test_process_writeback_retry_resume_and_input_preservation(tmp_path, task, module):
    source = tmp_path / "input.json"
    items = chats(9, 100)
    source.write_text(json.dumps(items))
    original = source.read_bytes()
    failed_once = False

    def answer(request):
        nonlocal failed_once
        assert request.max_tokens is None
        assert request.model == "configured-model"
        ids = request.metadata["sample_ids"]
        r = response(ids, task)
        if ids[0] == "0" and not failed_once:
            failed_once = True
            r.parsed_json["results"][1]["sample_id"] = r.parsed_json["results"][0]["sample_id"]
        return r

    client = FakeClient(answer)
    options = file_options(tmp_path, client)
    assert module.process_file(source, **options) == FileStats(cached=0, pending=9, windows=3, failed=0, calls=4)
    # The window whose answer was refused goes again before the windows not sent yet.
    assert [request.metadata["sample_ids"][0] for request in client.sent] == ["0", "0", "4", "8"]
    assert client.sent[1] is client.sent[0]
    output = distill_profile.output_path_for(options["output_dir"], source, module.TASK)
    saved = json.loads(output.read_text())
    for item in saved:
        expected = result(str(item["id"]), task)[f"{task}_memories"]
        assert item[f"{task}_memories"] == expected
    assert source.read_bytes() == original

    # A rerun, here into another output directory, reads every answer from the cache.
    client.sent.clear()
    rerun = file_options(tmp_path, client, output_dir=tmp_path / "rerun")
    assert module.process_file(source, **rerun) == FileStats(cached=9, pending=0, windows=0, failed=0, calls=0)
    assert not client.sent
    assert json.loads(distill_profile.output_path_for(rerun["output_dir"], source, module.TASK).read_text()) == saved

    # Only a sample whose text changed is asked again, under its new text.
    items[4]["messages"][0]["content"] = "改" * 100
    source.write_text(json.dumps(items))
    assert module.process_file(source, **rerun).pending == 1
    [request] = client.sent
    assert request.metadata["sample_ids"] == ["4"] and "改" * 100 in request.messages[0]["content"]


def test_cache_key_leaves_out_position_and_follows_rules_and_text():
    def key(item, *, recent=False, sid="0", task="state", role="assistant"):
        return sample_cache_key(ChatSample(0, sid, item, recent), task=task, target_role=role)

    item = sample(0).item
    assert key(item) == key(item, sid="17")
    assert key(item) != key(item, recent=True)
    assert key(item) != key(item, task="event")
    assert key(item) != key(item, role="user")
    assert key(item) != key({**item, "messages": [{"role": "assistant", "content": "别的"}]})
    # Neither task sees the chat time.
    assert key(item) == key({**item, "time": "2025-02-01"})
    assert key(item, task="event") == key({**item, "time": "2025-02-01"}, task="event")


def test_a_session_keeps_its_answer_when_its_place_in_a_window_changes(tmp_path):
    source = tmp_path / "input.json"
    items = chats(3)
    source.write_text(json.dumps(items))
    client = FakeClient(lambda request: response(request.metadata["sample_ids"], "state"))
    options = file_options(tmp_path, client, batch_size=30)
    assert distill_profile.process_file(source, **options).pending == 3
    output = distill_profile.output_path_for(options["output_dir"], source, "state")
    before = json.loads(output.read_text())
    # A new session read first moves the others to other places in their window; their answers stay cached.
    new = {**items[0], "id": "new", "messages": [{"role": "assistant", "content": "新会话" * 5}]}
    source.write_text(json.dumps([new, *items]))
    client.sent.clear()
    assert distill_profile.process_file(source, **options).pending == 1
    [request] = client.sent
    assert request.metadata["sample_ids"] == ["new"] and "#1\n" in request.messages[0]["content"]
    assert json.loads(output.read_text())[1:] == before


@pytest.mark.parametrize("task,module", [("state", distill_profile), ("event", distill_event)])
def test_failed_window_never_becomes_successful_empty_memories(tmp_path, task, module):
    source = tmp_path / "input.json"
    source.write_text(json.dumps(chats(2)))
    client = FakeClient(lambda request: LLMResponse(ok=True, parsed_json={"results": []}))
    options = file_options(tmp_path, client, model="fixture", batch_size=30)
    assert module.process_file(source, **options) == FileStats(
        cached=0, pending=2, windows=1, failed=2, calls=2, failed_windows=1
    )
    assert len(client.sent) == 2
    # No answer is cached for a failure, and the samples have no answer field that would look like an empty one.
    output = distill_profile.output_path_for(options["output_dir"], source, module.TASK)
    assert all(f"{task}_memories" not in item for item in json.loads(output.read_text()))
    assert module.process_file(source, **options).pending == 2
    assert len(client.sent) == 4


def run_options(tmp_path, chat_items, *, workers=1):
    config = tmp_path / "settings.jsonc"
    config.write_text(json.dumps({
        "codex_exec_args": {
            "model": "fixture", "effort": "low", "batch_size": workers,
            "timeout": 30, "command": "codex", "sandbox": "read-only",
        },
        "agent_distill_args": {"llm_provider": "codex_exec", "max_samples_per_window": 1},
    }))
    input_dir = tmp_path / "people"
    input_dir.mkdir()
    (input_dir / "chat.json").write_text(json.dumps(chat_items))
    return {"input_dir": input_dir, "output_dir": tmp_path / "distill", "config_path": config, "confirmed": True}


def test_failed_windows_are_left_out_and_a_rerun_asks_only_them(tmp_path, monkeypatch):
    from weclone.core.inference import llm_client

    broken = {"1"}

    def answer(request):
        ids = request.metadata["sample_ids"]
        return LLMResponse(ok=False, error="boom") if set(ids) & broken else response(ids, "state")

    client = FakeClient(answer)
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *a, **kw: client)
    run = run_options(tmp_path, chats(3))
    progress = []
    stats = distill_profile.main(**run, on_progress=lambda *counts: progress.append(counts))
    assert stats == FileStats(cached=0, pending=3, windows=3, failed=1, calls=4, failed_windows=1)
    assert [request.metadata["sample_ids"] for request in client.sent] == [["0"], ["1"], ["1"], ["2"]]
    assert progress == [(0, 3, 0), (1, 3, 0), (2, 3, 1), (3, 3, 1)]
    saved = json.loads((run["output_dir"] / "state_people" / "chat.json").read_text())
    assert ["state_memories" in item for item in saved] == [True, False, True]

    broken.clear()
    client.sent.clear()
    assert distill_profile.main(**run) == FileStats(cached=2, pending=1, windows=1, failed=0, calls=1)
    assert [request.metadata["sample_ids"] for request in client.sent] == [["1"]]


def test_a_run_whose_requests_all_failed_raises(tmp_path, monkeypatch):
    from weclone.core.inference import llm_client

    client = FakeClient(lambda request: LLMResponse(ok=False, error="boom"))
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *a, **kw: client)
    with pytest.raises(RuntimeError, match="2 次请求全部失败"):
        distill_profile.main(**run_options(tmp_path, chats(2)))


def test_a_slow_window_holds_up_only_its_own_slot(tmp_path, monkeypatch):
    from weclone.core.inference import llm_client

    release = threading.Event()

    def answer(request):
        ids = request.metadata["sample_ids"]
        if ids == ["0"]:
            assert release.wait(timeout=5)
        elif ids == ["3"]:
            # Sent only once the windows after the slow one are answered, while it is still out.
            release.set()
        return response(ids, "state")

    client = FakeClient(answer, max_workers=2)
    monkeypatch.setattr(llm_client, "build_llm_client", lambda *a, **kw: client)
    assert distill_profile.main(**run_options(tmp_path, chats(4), workers=2)).failed == 0
    assert release.is_set()


def test_window_config_preserves_model_concurrency_and_optional_token_limit(tmp_path):
    config = {
        "codex_exec_args": {
            "model": "configured-model",
            "effort": "low",
            "command": "codex",
            "sandbox": "read-only",
            "batch_size": 30,
            "timeout": 120,
            "max_tokens": 4096,
        },
        "agent_distill_args": {"llm_provider": "codex_exec"},
    }
    path = tmp_path / "settings.jsonc"
    path.write_text(json.dumps(config))
    args = distill_profile.default_args()
    args.config_path = path
    distill_profile.resolve_llm_args(args)
    assert (args.max_samples_per_window, args.max_content_chars) == (8, 400)
    assert (args.model, args.batch_size, args.max_tokens) == ("configured-model", 30, 4096)


@pytest.mark.parametrize("module", [distill_profile, distill_event])
def test_dry_run_counts_pending_and_previews_a_whole_window_without_writes(tmp_path, capsys, module):
    source = tmp_path / "input.json"
    source.write_text(json.dumps([sample(i, 100).item for i in range(5)]))
    client = FakeClient(None)
    options = file_options(tmp_path, client, model="fixture", batch_size=30, dry_run=True)
    assert module.process_file(source, **options) == FileStats(cached=0, pending=5, windows=2)
    preview = capsys.readouterr().out
    assert "#1\n" in preview and "#4\n" in preview and "#5\n" not in preview
    assert not client.sent
    assert not options["output_dir"].exists() and not (tmp_path / "cache.sqlite").exists()
