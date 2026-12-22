"""The private Codex home that both Codex clients run in: `codex exec` for batch calls, and the resident
`codex app-server` that the AI clone replies through.

The private home holds the user's login and the settings that choose the service, and nothing else. The user's
global AGENTS.md, MCP servers, plugins, hooks and notify stay out. Codex reads its model catalog from a trimmed copy
that leaves out the tools a caller never uses.
"""

import json
import os
import shutil
import subprocess
import tempfile
import tomllib
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Any

from weclone.utils.secure_storage import is_encrypted_mode, runtime_directory

from ._common import logger, project_root

CODEX_EXEC_RUN_DIR = Path(
    os.environ.get("CODEX_EXEC_RUN_DIR", project_root() / "logs" / "codex_exec")
).expanduser()
# The settings of the user's Codex config that a private Codex home keeps: the ones that decide which service the
# requests go to and which logins it accepts. The rest (MCP servers, plugins, hooks, notify, personality, service
# tier) adds context, tools or side effects to every call.
CODEX_CARRIED_SETTINGS = (
    "model_provider",
    "model_providers",
    "openai_base_url",
    "chatgpt_base_url",
    "forced_login_method",
    "forced_chatgpt_workspace_id",
)
# No usage reports, telemetry, feedback uploads, prompt history or update checks from the client's Codex runs.
CODEX_QUIET_SETTINGS = {
    "analytics.enabled": False,
    "feedback.enabled": False,
    "otel.exporter": "none",
    "otel.trace_exporter": "none",
    "otel.metrics_exporter": "none",
    "otel.log_user_prompt": False,
    "history.persistence": "none",
    "check_for_update_on_startup": False,
}
# Codex's own instructions (environment, permissions, collaboration modes, skills, project docs) and its built-in
# tools off: the model reads only what the caller sends.
CODEX_MINIMAL_SETTINGS = {
    "developer_instructions": "",
    "project_doc_max_bytes": 0,
    "skills.include_instructions": False,
    "include_apps_instructions": False,
    "include_collaboration_mode_instructions": False,
    "include_environment_context": False,
    "include_permissions_instructions": False,
    "agents.enabled": False,
    "orchestrator.mcp.enabled": False,
    "orchestrator.skills.enabled": False,
    # Standard routing: do not inherit the Fast (priority) tier from ~/.codex/config.toml.
    "service_tier": "default",
    **{
        f"features.{feature}": False
        for feature in (
            "memories",
            "multi_agent",
            "recommended_plugins",
            "plugins",
            "remote_plugin",
            "apps",
            "shell_tool",
            "unified_exec",
            "goals",
            "sleep_tool",
            "image_generation",
            "view_image",
            "computer_use",
            "browser_use",
            "browser_use_external",
            "in_app_browser",
            "skill_search",
            "tool_suggest",
            "code_mode",
            "hooks",
        )
    },
}


def toml_value(value: Any) -> str:
    """A TOML value on one line, as `codex -c` and an inline config line take it."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))} = {toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def override_args(settings: dict[str, Any]) -> list[str]:
    """The settings as `-c key=value` arguments."""
    return [arg for key, value in settings.items() for arg in ("-c", f"{key}={toml_value(value)}")]


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _replace_file(path: Path, data: bytes) -> None:
    """Writes the whole file at once, readable by its owner only, as Codex writes auth.json."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _remove_dead_homes(parent: Path) -> None:
    """Private Codex homes left by killed runs; each is named after the process that made it."""
    if os.name != "posix":  # on Windows os.kill(pid, 0) terminates the process
        return
    for home in parent.iterdir():
        pid = home.name.split("-", 1)[0]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(home, ignore_errors=True)
        except PermissionError:
            pass


class CodexHome:
    """One client's private Codex home, made before its first call and removed on `close`. In encrypted mode it
    is a runtime directory, since Codex writes what it is sent there. A login kept in the system keyring is filed
    under the home's path, so only the user's own home reads it: Codex then runs from there and `private` is None.
    """

    def __init__(self, command: str = "codex", *, timeout: float = 60, homes_dir: Path | None = None):
        self.command = command
        self.timeout = timeout
        self.source = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        self.homes_dir = homes_dir or CODEX_EXEC_RUN_DIR / "homes"
        self.env = dict(os.environ)
        # Where Codex keeps its state: the private home, or a directory of its own beside the user's home.
        self.state: Path | None = None
        self.private: Path | None = None
        self.catalog_args: list[str] = []
        self._lock = Lock()
        self._stack = ExitStack()
        self._auth_seen: bytes | None = None

    def prepare(self, *, tool_search: bool = True) -> None:
        """Once per client, before its first call: the home and the trimmed model catalog. Without `tool_search`
        the catalog also turns off the tool that finds deferred tools, so that the model sees every tool it may
        call up front."""
        with self._lock:
            if self.state is not None:
                return
            if is_encrypted_mode():
                state = self._stack.enter_context(runtime_directory("codex-home-"))
            else:
                self.homes_dir.mkdir(parents=True, exist_ok=True)
                _remove_dead_homes(self.homes_dir)
                state = Path(
                    self._stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix=f"{os.getpid()}-", dir=self.homes_dir, ignore_cleanup_errors=True
                        )
                    )
                )
            self.state = state
            try:
                config = tomllib.loads((self.source / "config.toml").read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                config = {}
            login = _read_bytes(self.source / "auth.json")
            if login is not None and config.get("cli_auth_credentials_store", "file") == "file":
                _replace_file(state / "auth.json", login)
                if (self.source / "models_cache.json").is_file():
                    shutil.copyfile(self.source / "models_cache.json", state / "models_cache.json")
                settings = {key: config[key] for key in CODEX_CARRIED_SETTINGS if key in config}
                settings |= CODEX_QUIET_SETTINGS
                (state / "config.toml").write_text(
                    "".join(f"{key} = {toml_value(value)}\n" for key, value in settings.items()),
                    encoding="utf-8",
                )
                self.private, self._auth_seen = state, login
                self.env["CODEX_HOME"] = str(state)
            self.catalog_args = self._trimmed_catalog(state / "model-catalog.json", tool_search)

    def settings(self) -> dict[str, Any]:
        """Where Codex writes its logs and state databases: in encrypted mode the runtime directory, even when it
        runs from the user's own home."""
        if not is_encrypted_mode():
            return {}
        assert self.state is not None
        return {"log_dir": str(self.state / "codex-log"), "sqlite_home": str(self.state / "codex-state")}

    def _trimmed_catalog(self, path: Path, tool_search: bool) -> list[str]:
        """The `-c` that has Codex read its model catalog from `path`: the catalog it uses, less the fields that put
        tools into every request (code-mode exec and wait, experimental tools, apply_patch), about 2.4k tokens a call
        that a caller never uses. An empty list, so calls keep those tools, when this Codex cannot show its catalog
        or does not take the trimmed one."""
        limit = min(self.timeout, 60)
        quiet = override_args(CODEX_QUIET_SETTINGS)
        try:
            shown = subprocess.run(
                [self.command, "debug", "models", *quiet],
                env=self.env,
                capture_output=True,
                text=True,
                check=True,
                timeout=limit,
            )
            catalog = json.loads(shown.stdout)
            for model in catalog["models"]:
                model.pop("tool_mode", None)
                model["experimental_supported_tools"] = []
                model["apply_patch_tool_type"] = None
                if not tool_search:
                    model["supports_search_tool"] = False
            path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
            args = ["-c", f"model_catalog_json={json.dumps(str(path))}"]
            subprocess.run(
                [self.command, "debug", "models", *quiet, *args],
                env=self.env,
                capture_output=True,
                check=True,
                timeout=limit,
            )
            return args
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            logger.warning(f"Codex model catalog not trimmed, calls keep its tools: {exc!r}")
            return []

    def sync_auth(self) -> None:
        """Codex refreshes the login in the home it runs from, and the refresh retires the old refresh token, so a
        refresh in either home is copied to the other: a newer login in the user's home replaces the private copy,
        a refresh in the private home goes back to the user's."""
        if self.private is None:
            return
        with self._lock:
            source, private = self.source / "auth.json", self.private / "auth.json"
            try:
                theirs, ours = _read_bytes(source), _read_bytes(private)
                if theirs is not None and theirs != self._auth_seen:
                    _replace_file(private, theirs)
                    self._auth_seen = theirs
                elif ours is not None and ours != self._auth_seen:
                    _replace_file(source, ours)
                    self._auth_seen = ours
            except OSError as exc:
                logger.warning(f"Codex login not synced between {source} and {private}: {exc!r}")

    def close(self) -> None:
        self.sync_auth()
        self._stack.close()
