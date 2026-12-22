import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pyjson5
import pytest
from click.testing import CliRunner

from weclone.cli import cli
from weclone.core.inference import audit
from weclone.utils import secure_storage as secure


@pytest.fixture
def config():
    config = pyjson5.loads((secure.ROOT / "settings.template.jsonc").read_text(encoding="utf-8"))
    config.pop("security_args")
    return config


@pytest.mark.parametrize("mode", ["encrypted", "plaintext"])
def test_webchat_demo_uses_local_adapter_for_the_session(tmp_path, monkeypatch, storage, config, mode):
    adapter = tmp_path / "lora"
    config["common_args"]["adapter_name_or_path"] = str(adapter)
    storage(mode, config)
    secure.ensure_initialized("chat-test")
    secure.write_text(adapter / "adapter_config.json", "{}")
    secure.lock()

    interface = Mock()
    monkeypatch.setitem(sys.modules, "llamafactory.webui.interface", interface)
    demo = Mock()
    loaded = []

    def create_demo():
        loaded.append(Path(sys.argv[sys.argv.index("--adapter_name_or_path") + 1]))
        return demo

    def launch(**options):
        (path,) = loaded
        assert (path / "adapter_config.json").read_text() == "{}"
        assert options["server_name"] == "127.0.0.1" and not options["share"]
        if mode == "encrypted":
            assert path != adapter and str(path) in options["blocked_paths"]
            assert options["auth"]("weclone", "chat-test")
            assert not options["auth"]("weclone", "wrong")
            assert Path(os.environ["GRADIO_TEMP_DIR"]).is_relative_to(path.parent.parent)
        else:
            assert path == adapter and "auth" not in options

    interface.create_web_demo.side_effect = create_demo
    demo.launch.side_effect = launch
    result = CliRunner().invoke(cli, ["webchat-demo"], input="chat-test\n")
    assert result.exit_code == 0, result.output
    demo.launch.assert_called_once()
    if mode == "encrypted":
        assert not loaded[0].exists()
        assert not (adapter / "adapter_config.json").exists()
        assert (adapter / "adapter_config.json.enc").is_file()


def test_test_model_keeps_session_and_reports_second_turn_failure(tmp_path, monkeypatch, storage, config):
    questions = tmp_path / "questions.json"
    config["test_model_args"]["test_data_path"] = str(questions)
    storage("encrypted", config)
    secure.ensure_initialized("chat-test")
    secure.write_json(questions, {"questions": [["first", "second"]]})
    secure.lock()
    monkeypatch.setattr(audit, "DEFAULT_AUDIT_LOG_DIR", tmp_path / "logs")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "WeClone"')
    turns = []

    def send(self, request, **kwargs):
        assert request.url.host == "127.0.0.1"
        if request.url.path == "/api/auth/login":
            return httpx.Response(200, headers={"set-cookie": "session=owner"}, request=request)
        assert request.headers["cookie"] == "session=owner"
        assert request.headers["X-WeClone-Request"] == "1"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local-model"}]}, request=request)
        body = json.loads(request.content)
        assert body["model"] == "local-model"
        turns.append([message["content"] for message in body["messages"][1:]])
        if len(turns) == 2:
            return httpx.Response(400, json={"error": {"message": "turn failed"}}, request=request)
        reply = {"choices": [{"message": {"role": "assistant", "content": "answer"}}]}
        return httpx.Response(200, json=reply, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    result = CliRunner().invoke(cli, ["test-model"], input="chat-test\n")
    assert turns == [["first"], ["first", "answer", "second"]], result.output
    assert result.exit_code == 1 and "BadRequestError" in result.output
    assert "turn failed" not in result.output
    assert not list(tmp_path.glob("test_result-my.txt*"))
