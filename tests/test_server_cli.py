import importlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tests.profile_data import write_run
from weclone.harness import config
from weclone.server import api_service, app, style_view
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs


@pytest.mark.parametrize("options,expected", [
    ([], {"host": "127.0.0.1", "port": 5175, "run": None, "inference": False, "demo": None}),
    (["--host", "0.0.0.0", "--port", "5180", "--run", "run", "--inference"],
     {"host": "0.0.0.0", "port": 5180, "run": Path("run"), "inference": True, "demo": None}),
    (["--demo"], {"host": "127.0.0.1", "port": 5175, "run": None, "inference": False, "demo": "zh"}),
    (["--demo", "en", "--port", "5180"],
     {"host": "127.0.0.1", "port": 5180, "run": None, "inference": False, "demo": "en"}),
])
def test_server_cli_routes_options_without_loading_model_config(monkeypatch, tmp_path, options, expected):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run").mkdir()
    module = importlib.import_module("weclone.cli")
    monkeypatch.delenv("API_PORT", raising=False)
    monkeypatch.setattr(module, "_check_project_root", lambda: None)
    load = Mock(side_effect=AssertionError("CLI must defer configuration loading to the inference factory"))
    monkeypatch.setattr(module, "load_config", load)
    monkeypatch.setattr(module, "_check_versions", load)
    serve = Mock()
    monkeypatch.setattr(app, "serve", serve)
    result = CliRunner().invoke(module.cli, ["server", *options])
    assert result.exit_code == 0, result.output
    serve.assert_called_once_with(**expected)
    load.assert_not_called()


def test_server_cli_rejects_demo_with_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run").mkdir()
    module = importlib.import_module("weclone.cli")
    monkeypatch.setattr(module, "_check_project_root", lambda: None)
    serve = Mock()
    monkeypatch.setattr(app, "serve", serve)
    result = CliRunner().invoke(module.cli, ["server", "--demo", "--run", "run"])
    assert result.exit_code == 2
    serve.assert_not_called()


def test_demo_home_copies_the_model_settings_with_plaintext_storage(tmp_path, monkeypatch):
    real = tmp_path / "settings.jsonc"
    text = (
        '{\n  // a comment\n  "security_args": {"storage_mode": "encrypted"},\n  "llm_api": {"model": "m"},\n'
        f'  "harness_args": {{"data_dir": "{tmp_path / "real-harness"}", "timezone": "UTC"}},\n}}\n'
    )
    real.write_text(text)
    monkeypatch.setenv("WECLONE_CONFIG_PATH", str(real))
    with app.demo_home("en") as env:
        home = Path(env[secure_storage.HOME_ENV])
        assert env[app.DEMO_ENV] == "en" and env["WECLONE_CONFIG_PATH"] == str(home / "settings.jsonc")
        copied = json.loads((home / "settings.jsonc").read_text())
        assert copied == {
            "security_args": {"storage_mode": "plaintext"},
            "llm_api": {"model": "m"},
            "harness_args": {"timezone": "UTC"},
        }
    assert not home.exists()
    assert real.read_text() == text


def test_demo_serves_from_a_process_of_its_own_in_the_demo_home(monkeypatch):
    started = []

    class Server:
        def __init__(self, command, *, env, cwd):
            started.append((command, env, Path(env[secure_storage.HOME_ENV]).is_dir()))
            assert cwd == secure_storage.ROOT

        def poll(self):
            self.returncode = 3
            return 3

    monkeypatch.setattr(app.subprocess, "Popen", Server)
    with pytest.raises(SystemExit) as ended:
        app.serve(port=5180, demo="zh")
    assert ended.value.code == 3
    (command, env, existed), = started
    assert command[-6:] == ["weclone.cli", "server", "--host", "127.0.0.1", "--port", "5180"]
    assert existed and env[app.DEMO_ENV] == "zh"
    assert not Path(env[secure_storage.HOME_ENV]).exists()


def test_first_run_creates_settings_from_template(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WECLONE_CONFIG_PATH", raising=False)
    (tmp_path / "settings.template.jsonc").write_text('{"version": "1.0.1"}', encoding="utf-8")
    module = importlib.import_module("weclone.cli")
    monkeypatch.setattr(module, "_check_project_root", lambda: None)
    monkeypatch.setattr(app, "serve", Mock())
    settings = tmp_path / "settings.jsonc"
    assert CliRunner().invoke(module.cli, ["server"]).exit_code == 0
    assert settings.read_text(encoding="utf-8") == '{"version": "1.0.1"}'
    settings.write_text("{}", encoding="utf-8")
    assert CliRunner().invoke(module.cli, ["server"]).exit_code == 0
    assert settings.read_text(encoding="utf-8") == "{}"


def test_named_settings_path_is_not_created(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WECLONE_CONFIG_PATH", str(tmp_path / "other.jsonc"))
    (tmp_path / "settings.template.jsonc").write_text("{}", encoding="utf-8")
    module = importlib.import_module("weclone.cli")
    monkeypatch.setattr(module, "_check_project_root", lambda: None)
    monkeypatch.setattr(app, "serve", Mock())
    assert CliRunner().invoke(module.cli, ["server"]).exit_code == 0
    assert not (tmp_path / "settings.jsonc").exists()
    assert not (tmp_path / "other.jsonc").exists()


@pytest.mark.parametrize("language", ["zh", "en"])
def test_the_demo_seeds_its_portrait_and_chats_once(tmp_path, storage, monkeypatch, language):
    storage()
    monkeypatch.setattr(secure_storage, "HOME", tmp_path)
    profile = json.loads((app.DEMO_DATA / app.DEMO_PROFILES[language]).read_text())
    app.seed_demo(language)
    app.seed_demo(language)
    with TestClient(app.create_app(static_dir=tmp_path / "no-static", demo_password=app.DEMO_PASSWORD)) as client:
        client.headers["X-WeClone-Request"] = "1"
        status = client.get("/api/auth/status").json()
        assert status["initialized"] and status["demo_password"] == app.DEMO_PASSWORD
        assert client.post("/api/auth/login", json={"password": app.DEMO_PASSWORD}).status_code == 200
        assert len(client.get("/api/profile").json()["facts"]) == len(profile["facts"])
        assert client.get("/api/profile/intro").json()["message_total"] == profile["_demo"]["message_total"]
        assert len(client.get("/api/runs").json()) == 1
        (source,) = client.get("/api/sources").json()
        assert source["type"] == "whatsapp" and source["chats"] == 2 and source["in_profile"] and source["demo"]
        # Changed like any other: only the password stays, shown on the sign-in page.
        (chat,) = (app.DEMO_DATA / "demo_upload").iterdir()
        upload = client.post("/api/data/uploads").json()["id"]
        sent = client.put(f"/api/data/uploads/{upload}/files", params={"path": chat.name}, content=chat.read_bytes())
        assert sent.json() == {"kept": 1}
        added = client.post(f"/api/data/uploads/{upload}/done", json={}).json()["source"]
        assert added["chats"] == 1 and not added["in_profile"] and not added["demo"]
        assert client.delete(f"/api/sources/{source['id']}").json() == {"ok": True}
        assert [item["id"] for item in client.get("/api/sources").json()] == [added["id"]]
        assert client.put("/api/auth/session-length", json={"seconds": 8 * 3600}).status_code == 200
        body = {"old_password": app.DEMO_PASSWORD, "password": "other-one", "confirmation": "other-one"}
        assert client.post("/api/auth/password", json=body).json()["code"] == "demo_password_fixed"


def write_profile(run):
    write_run(run, {"domains": [], "dimensions": [], "facts": [], "sources": {}})


def test_unified_routes_lifespan_auth_and_streaming(tmp_path, monkeypatch, storage):
    events = []

    @asynccontextmanager
    async def lifespan(_app):
        events.append("start")
        yield
        events.append("stop")

    inference = FastAPI(lifespan=lifespan)

    def auth(authorization: str | None = Header(default=None)):
        if authorization != "Bearer fixture":
            raise HTTPException(401)

    @inference.get("/v1/models", dependencies=[Depends(auth)])
    def models():
        return {"data": [{"id": "fixture"}]}

    @inference.post("/v1/chat/completions", dependencies=[Depends(auth)])
    def chat():
        return StreamingResponse(iter(['data: {"content":"ok"}\n\n', "data: [DONE]\n\n"]),
                                 media_type="text/event-stream")

    factory = Mock(return_value=inference)
    monkeypatch.setattr(api_service, "create_inference_app", factory)
    storage()
    run = tmp_path / "run"
    write_profile(run)
    static = tmp_path / "web"
    static.mkdir()
    (static / "index.html").write_text("<h1>WeClone</h1>")
    options = {"run": run, "static_dir": static}
    with TestClient(app.create_app(**options)) as client:
        client.headers["X-WeClone-Request"] = "1"
        password = {"password": "server-test", "confirmation": "server-test"}
        assert client.post("/api/auth/setup", json=password).status_code == 200
        assert client.get("/").text == "<h1>WeClone</h1>"
        assert client.get("/api/profile").json()["facts"] == []
        assert client.get("/v1/models").status_code == 404
        cookies = dict(client.cookies)
    factory.assert_not_called()
    with TestClient(app.create_app(**options, inference=True)) as client:
        client.headers["X-WeClone-Request"] = "1"
        client.cookies.update(cookies)
        assert events == ["start"]
        assert client.get("/").status_code == 200
        assert client.get("/api/profile").status_code == 200
        assert client.get("/v1/models").status_code == 401
        headers = {"Authorization": "Bearer fixture"}
        assert client.get("/v1/models", headers=headers).json()["data"][0]["id"] == "fixture"
        response = client.post("/v1/chat/completions", headers=headers)
        assert "text/event-stream" in response.headers["content-type"]
        assert response.text.endswith("data: [DONE]\n\n")
        paths = client.get("/openapi.json").json()["paths"]
        assert "/api/profile" in paths and "/v1/chat/completions" in paths
    assert events == ["start", "stop"]
    factory.assert_called_once()


def test_style_comes_from_the_served_run(tmp_path, monkeypatch, storage):
    storage()
    monkeypatch.setattr(style_view, "build_view", lambda run: {"run": str(run)})
    with_style, without_style = tmp_path / "with-style", tmp_path / "without-style"
    for run in (with_style, without_style):
        write_profile(run)
    (with_style / "style" / "person").mkdir(parents=True)
    (with_style / "style" / "manifest.json").write_text("{}")
    (with_style / "style" / "person" / "metrics.json").write_text("{}")
    password = {"password": "server-test", "confirmation": "server-test"}
    with TestClient(app.create_app(run=with_style, static_dir=tmp_path / "no-static")) as client:
        client.headers["X-WeClone-Request"] = "1"
        assert client.post("/api/auth/setup", json=password).status_code == 200
        assert client.get("/api/style").json() == {"run": str(with_style / "style")}
    with TestClient(app.create_app(run=without_style, static_dir=tmp_path / "no-static")) as client:
        client.headers["X-WeClone-Request"] = "1"
        assert client.post("/api/auth/login", json={"password": "server-test"}).status_code == 200
        assert client.get("/api/style").status_code == 404


def test_the_clones_data_goes_to_the_state_directory_unless_the_settings_say_where(tmp_path, storage):
    storage()
    assert config.data_dir(HarnessArgs()) == tmp_path / "state" / "harness"
    assert config.data_dir(HarnessArgs(data_dir="elsewhere")) == secure_storage.HOME / "elsewhere"
    assert config.data_dir(HarnessArgs(data_dir=str(tmp_path / "far"))) == tmp_path / "far"
