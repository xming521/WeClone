"""harness_args from the settings file."""

import os
from pathlib import Path

import pyjson5

from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs


def settings_path() -> Path:
    return Path(os.environ.get("WECLONE_CONFIG_PATH", secure_storage.HOME / "settings.jsonc"))


def load(config_path: Path | None = None) -> HarnessArgs:
    path = Path(config_path or settings_path())
    settings = pyjson5.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return HarnessArgs(**(settings.get("harness_args") or {}))


def codex_command(config_path: Path | None = None) -> str:
    """The codex command of the settings, codex_exec_args.command."""
    path = Path(config_path or settings_path())
    settings = pyjson5.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return (settings.get("codex_exec_args") or {}).get("command") or "codex"


def data_dir(args: HarnessArgs) -> Path:
    path = Path(args.data_dir)
    return path if path.is_absolute() else secure_storage.HOME / path
