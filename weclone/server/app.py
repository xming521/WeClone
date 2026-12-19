"""Unified WeClone web and optional inference server."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pyjson5

from weclone.data import sources
from weclone.data.agent import chat_snapshot
from weclone.data.agent import profile_pipeline as pipeline
from weclone.server.profile_review import create_app as create_profile_app
from weclone.utils import secure_storage as secure
from weclone.utils.log import logger

DEMO_DATA = Path(__file__).resolve().parents[2] / "tests" / "tests_data"
DEMO_PROFILES = {"zh": "profile_hierarchy.demo.json", "en": "profile_hierarchy.demo.en.json"}
DEMO_PASSWORD = "demo"
# Set, with secure.HOME_ENV, for the processes of a demo home: the language of its data.
DEMO_ENV = "WECLONE_DEMO"


def create_app(
    *,
    run: Path | None = None,
    static_dir: Path | None = None,
    inference: bool = False,
    harness=None,
    demo_password: str | None = None,
):
    """Serve one build-profile run, by default the one last shown or else the newest. With `harness` (a
    weclone.harness.runtime.Harness), also the clone's routes under /api/v1."""
    inference_app = None
    if inference:
        from weclone.server.api_service import create_inference_app

        inference_app = create_inference_app()
    harness_router = None
    if harness is not None:
        from weclone.harness.api import create_router

        harness_router = create_router(harness)
    app = create_profile_app(
        run,
        static_dir,
        inference_router=inference_app.router if inference_app is not None else None,
        harness_router=harness_router,
        demo_password=demo_password,
    )
    if inference_app is not None:
        app.root_path = inference_app.root_path
    return app


@contextmanager
def demo_home(language: str) -> Iterator[dict[str, str]]:
    """The environment of processes whose owner data is a temporary directory, removed on exit: the demo's portrait
    and chats, seeded by the first server started there, and a copy of the model settings with plaintext storage.
    Builds, uploads and settings changes there leave the real data and settings as they are."""
    with tempfile.TemporaryDirectory(prefix="weclone-demo-") as directory:
        home = Path(directory)
        real = Path(os.environ.get("WECLONE_CONFIG_PATH") or secure.HOME / "settings.jsonc")
        copied = real if real.is_file() else secure.ROOT / "settings.template.jsonc"
        settings = pyjson5.loads(copied.read_text(encoding="utf-8"))
        settings["security_args"] = {"storage_mode": "plaintext"}
        # The clone's data too: a folder set in the real settings would be the real one.
        (settings.get("harness_args") or {}).pop("data_dir", None)
        (home / "settings.jsonc").write_text(
            json.dumps(settings, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        yield {
            **os.environ,
            secure.HOME_ENV: str(home),
            "WECLONE_CONFIG_PATH": str(home / "settings.jsonc"),
            DEMO_ENV: language,
        }


def demo_language() -> str | None:
    """The demo's language, in a process demo_home started."""
    return os.environ.get(DEMO_ENV) if os.environ.get(secure.HOME_ENV) else None


def seed_demo(language: str):
    """The demo's data, once per demo home: the password DEMO_PASSWORD, the test chats as a source and the synthetic
    portrait as a version built from them."""
    seeded = secure.HOME / ".demo-seeded"
    if seeded.exists():
        return
    secure.configure()
    secure.ensure_initialized(DEMO_PASSWORD)
    secure.lock()
    staging, folder = sources.new_staging(), None
    try:
        sources.stage_paths([DEMO_DATA / "demo_chats" / language], staging)
        folder = sources.prepare(staging, demo=True)
        source = sources.place(folder)
    finally:
        for left in (staging, folder):
            if left is not None:
                shutil.rmtree(left, ignore_errors=True)
    run = pipeline.new_run_dir()
    secure.write_json(
        run / pipeline.PROFILE_FILE,
        json.loads((DEMO_DATA / DEMO_PROFILES[language]).read_text(encoding="utf-8")),
    )
    secure.write_json(run / "people" / chat_snapshot.MANIFEST_NAME, {"sources": [source["id"]]})
    status = pipeline.new_status("assistant")
    status.update(state="succeeded", finished_at=status["started_at"])
    pipeline.write_status(run, status)
    seeded.touch()


def serve(*, host="127.0.0.1", port=5175, run=None, inference=False, harness=False, demo=None):
    """With `demo`, serves from a server process of its own in a demo home, which is removed when that ends.
    `harness` serves the clone too; in encrypted mode it asks for the password first, since the clone keeps working
    between the owner's visits."""
    if demo:
        with demo_home(demo) as env:
            command = [sys.executable, "-m", "weclone.cli", "server", "--host", host, "--port", str(port)]
            command += ["--inference"] if inference else []
            command += ["--harness"] if harness else []
            process = subprocess.Popen(command, env=env, cwd=secure.ROOT)
            # Ctrl+C reaches that server too, which then stops by itself; a SIGTERM is passed on.
            handler = signal.signal(signal.SIGTERM, lambda *_: process.terminate())
            try:
                while process.poll() is None:
                    try:
                        process.wait()
                    except KeyboardInterrupt:
                        pass
            finally:
                signal.signal(signal.SIGTERM, handler)
        if process.returncode:
            raise SystemExit(process.returncode)
        return
    import uvicorn

    language = demo_language()
    if language:
        seed_demo(language)
        logger.info(f"演示模式：数据和设置都在临时目录，退出后删除。登录密码：{DEMO_PASSWORD}")
    runtime = None
    if harness:
        from weclone.harness.runtime import Harness

        secure.ensure_unlocked()
        runtime = Harness()
    try:
        app = create_app(
            run=run, inference=inference, harness=runtime, demo_password=DEMO_PASSWORD if language else None
        )
        uvicorn.run(app, host=host, port=port)
    finally:
        if runtime is not None:
            runtime.close()
