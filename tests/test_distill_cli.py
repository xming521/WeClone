import json
import threading
from pathlib import Path
from unittest.mock import Mock

import click
import pytest
from click.testing import CliRunner

from weclone.core.inference import llm_client
from weclone.core.inference.llm_client import LLMResponse
from weclone.data.agent import distill_event, distill_profile

from tests.fake_llm import FakeClient


def test_template_preserves_codex_distill_settings():
    config = distill_profile.load_codex_exec_config(Path("settings.template.jsonc"))
    required = {
        "model", "effort", "batch_size", "timeout", "command", "sandbox",
        "request_interval_seconds", "capacity_cooldown_seconds",
    }
    assert required <= config.keys()
    assert all(config[key] not in (None, "") for key in required)
    assert "max_tokens" not in config
    args = distill_profile.default_args()
    args.config_path = Path("settings.template.jsonc")
    resolved = distill_profile.resolve_llm_args(args)
    assert resolved.max_tokens is None


def test_api_provider_does_not_require_codex_exec_settings(tmp_path):
    config_path = tmp_path / "settings.jsonc"
    config_path.write_text(
        json.dumps(
            {
                "agent_distill_args": {
                    "llm_provider": "api",
                    "batch_size": 3,
                    "max_tokens": 2048,
                    "timeout": 45,
                }
            }
        ),
        encoding="utf-8",
    )
    args = distill_profile.default_args()
    args.config_path = config_path

    resolved = distill_profile.resolve_llm_args(args)

    assert resolved.llm_provider == "api"
    assert (resolved.batch_size, resolved.max_tokens, resolved.timeout) == (3, 2048, 45)
    assert resolved.model is None
    assert resolved.codex_command is None


@pytest.mark.parametrize(
    "module,answer,approved",
    [
        (distill_profile, "", False),
        (distill_profile, "\n", False),
        (distill_profile, "n\n", False),
        (distill_profile, "y\n", True),
        # Both tasks share run_task's confirmation, so the event task only checks that its own task is passed on.
        (distill_event, "y\n", True),
    ],
)
def test_distillation_requires_consent_before_writes_or_model_calls(
    tmp_path, monkeypatch, module, answer, approved,
):
    config_path = tmp_path / "settings.jsonc"
    config_path.write_text(json.dumps({
        "codex_exec_args": {
            "model": "fixture", "effort": "medium", "batch_size": 1,
            "timeout": 30, "command": "codex", "sandbox": "read-only",
        },
        "agent_distill_args": {"llm_provider": "codex_exec"},
    }), encoding="utf-8")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "chat.json").write_text("[]", encoding="utf-8")
    output_dir = tmp_path / "output"

    client = Mock()
    build_client = Mock(return_value=client)
    extract = Mock()
    monkeypatch.setattr(llm_client, "build_llm_client", build_client)
    monkeypatch.setattr(distill_profile, "extract", extract)

    @click.command()
    def distill():
        module.main(input_dir=input_dir, output_dir=output_dir, config_path=config_path)

    result = CliRunner().invoke(distill, input=answer)

    assert "聊天内容可能包含身份、联系方式和私密对话" in result.output
    assert "已经抽取过的聊天样本直接读取缓存结果" in result.output
    assert str(input_dir) in result.output
    if approved:
        assert result.exit_code == 0, result.output
        build_client.assert_called_once()
        extract.assert_called_once()
        assert extract.call_args.kwargs["task"] == module.TASK
        assert output_dir.exists()
    else:
        assert result.exit_code == 1, result.output
        build_client.assert_not_called()
        extract.assert_not_called()
        assert not output_dir.exists()


def distill_two_chats(tmp_path):
    config_path = tmp_path / "settings.jsonc"
    config_path.write_text(json.dumps({
        "codex_exec_args": {
            "model": "fixture", "effort": "medium", "batch_size": 2,
            "timeout": 30, "command": "codex", "sandbox": "read-only",
        },
        "agent_distill_args": {"llm_provider": "codex_exec"},
    }), encoding="utf-8")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    chat = [{"id": "0", "time": "2026-01-01T00:00:00", "messages": [{"role": "assistant", "content": "在吗"}]}]
    for name in ("a.json", "b.json"):
        (input_dir / name).write_text(json.dumps(chat), encoding="utf-8")
    return {"input_dir": input_dir, "output_dir": tmp_path / "output", "config_path": config_path, "confirmed": True}


def test_the_windows_of_all_chat_files_share_the_workers(tmp_path, monkeypatch):
    # Each file's only window waits for the other's, so windows sent one file after another never get through.
    barrier = threading.Barrier(2, timeout=5)

    def answer(request):
        barrier.wait()
        results = [{"sample_id": "0", "state_memories": []}]
        return LLMResponse(ok=True, parsed_json={"results": results})

    monkeypatch.setattr(llm_client, "build_llm_client", Mock(return_value=FakeClient(answer, max_workers=2)))
    progress = []
    total = distill_profile.main(**distill_two_chats(tmp_path), on_progress=lambda *counts: progress.append(counts))
    assert total == distill_profile.FileStats(pending=2, windows=2, calls=2)
    assert progress == [(0, 2, 0), (1, 2, 0), (2, 2, 0)]


def test_a_failed_write_closes_the_client(tmp_path, monkeypatch):
    client = FakeClient(
        lambda request: LLMResponse(ok=True, parsed_json={"results": [{"sample_id": "0", "state_memories": []}]})
    )
    client.close = Mock()
    monkeypatch.setattr(llm_client, "build_llm_client", Mock(return_value=client))
    monkeypatch.setattr(distill_profile, "atomic_save_any_json", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        distill_profile.main(**distill_two_chats(tmp_path))
    client.close.assert_called_once()
