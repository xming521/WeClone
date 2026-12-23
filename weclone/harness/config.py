"""The harness's settings: harness_args, and the model service it shares with profile building."""

import os
from pathlib import Path
from types import SimpleNamespace

import pyjson5

from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessArgs


def settings_path() -> Path:
    return Path(os.environ.get("WECLONE_CONFIG_PATH", secure_storage.HOME / "settings.jsonc"))


def load(config_path: Path | None = None) -> HarnessArgs:
    path = Path(config_path or settings_path())
    settings = pyjson5.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return HarnessArgs(**(settings.get("harness_args") or {}))


def model_service(config_path: Path | None = None) -> SimpleNamespace:
    """The model service of the settings page, resolved as profile building does, with the API's endpoint, key and
    model in `api`. Two readings are equal while nothing about it changed. Raises when it is not set up."""
    from weclone.core.inference.llm_client import load_api_config
    from weclone.data.agent.distill_profile import default_args, resolve_llm_args

    args = default_args()
    args.config_path = Path(config_path or settings_path())
    service = resolve_llm_args(args)
    service.api = load_api_config(service.config_path) if service.llm_provider == "api" else None
    return service


def data_dir(args: HarnessArgs) -> Path:
    if not args.data_dir:
        return secure_storage.configure()["state_dir"] / "harness"
    path = Path(args.data_dir)
    return path if path.is_absolute() else secure_storage.HOME / path
