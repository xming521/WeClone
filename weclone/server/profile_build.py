"""Building a profile from the web: the checks before a build, the build in a background process, its progress,
and the runs the server can switch between."""

import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from weclone.core.inference.usage import UsageLimitReached
from weclone.data.agent import build_cost
from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.agent.build_levels import Level
from weclone.server import style_view
from weclone.server.errors import ApiError
from weclone.utils import secure_storage as secure
from weclone.utils.log import REDACT_ENV

Purpose = Literal["assistant", "clone"]
CLI_SCRIPT = Path(__file__).resolve().parents[1] / "cli.py"
# How long a build that has written how it ended may take to exit.
EXIT_SECONDS = 5.0


def generated_at(run: Path) -> str | None:
    source = secure.resolve_path(run / pipeline.PROFILE_FILE)
    if not source.is_file():
        return None
    return datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()


def same(first: Path | None, second: Path | None) -> bool:
    return first is not None and second is not None and first.resolve() == second.resolve()


def config_path() -> Path:
    return Path(os.environ.get("WECLONE_CONFIG_PATH", secure.HOME / "settings.jsonc"))


class BuildProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    purpose: Purpose
    # Only a clone can do with less than a full build.
    level: Level = "full"
    # Divide the profile into domains afresh instead of updating the one shown.
    reorganize: bool = False

    @model_validator(mode="after")
    def full_for_assistants(self):
        if self.purpose == "assistant" and self.level != "full":
            raise ValueError("a build for assistants is full")
        return self


class BuildStart(BuildProbe):
    consent: bool
    cost_limit_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)


class RunChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)


class Builds:
    """Builds started here run in their own process group and outlive the server. Builds started on the command
    line show up too: both write the same status file under the same lock."""

    def __init__(self, runs, *, script: Path | None):
        self.runs = runs
        self.script = script
        self.process: subprocess.Popen | None = None
        self.cancelled: Path | None = None
        self.lock = threading.Lock()
        self.probing = threading.Lock()
        # A server started on a run keeps showing it over a build that ended before it started.
        if runs.chosen:
            run = pipeline.last_build()
            status = pipeline.read_status(run) if run is not None else None
            if status is not None and status["state"] != "running":
                runs.settings.save_setting("settled_build", str(run))

    def started_here(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def running(self) -> bool:
        return self.started_here() or pipeline.build_running()

    def busy(self) -> bool:
        """Whether a build runs, waiting for one that has written how it ended to exit."""
        deadline = time.monotonic() + EXIT_SECONDS
        while self.running():
            run = pipeline.last_build()
            status = pipeline.read_status(run) if run is not None else None
            if status is None or status["state"] == "running" or time.monotonic() >= deadline:
                return True
            time.sleep(0.05)
        return False

    def state(self, run: Path, status: dict) -> str:
        # The build running now, if any, is the latest one.
        if status["state"] != "running" or (self.running() and same(run, pipeline.last_build())):
            return status["state"]
        # The process ended without recording how, as when it was killed before its SIGTERM handler was in place.
        return "cancelled" if same(run, self.cancelled) else "interrupted"

    def latest(self) -> dict | None:
        run = pipeline.last_build()
        status = pipeline.read_status(run) if run is not None else None
        if status is None:
            return None
        shown = {key: value for key, value in status.items() if key not in ("pid", "pgid")}
        return {
            **shown,
            "state": self.state(run, status),
            "run": run.name,
            "current": same(run, self.runs.run_dir()) or same(run, self.runs.clone_run()),
            "log": str(run / pipeline.LOG_FILE),
        }

    def settle(self):
        """Opens the latest build once after it succeeds, unless it was built up to a cutoff for replay. The owner's
        conclusions go with it, as they are kept by fact rather than by run."""
        run = pipeline.last_build()
        if run is None or self.runs.settings.setting("settled_build") == str(run):
            return
        status = pipeline.read_status(run)
        if status is None or status["state"] != "succeeded":
            return
        self.runs.settings.save_setting("settled_build", str(run))
        if pipeline.of_all_chats(run):
            self.runs.switch(run)

    def check(self, purpose: str) -> dict:
        """Of a full build, so with what the speaking style needs, which the page leaves out for the other levels."""
        return pipeline.check(config_path(), purpose)

    def estimate(self, purpose: str, reorganize: bool) -> dict:
        try:
            return build_cost.estimate(config_path(), purpose, reorganize=reorganize)
        except (OSError, ValueError, KeyError) as exc:
            raise ApiError(422, "estimate_failed", f"估算失败：{exc}") from exc

    def probe(self, request: BuildProbe) -> dict:
        """Sends a few of the build's requests to measure what one uses. They count toward a build started meanwhile
        only if they finish first."""
        if self.busy():
            raise ApiError(409, "build_running", "已经有一次构建在运行")
        if not self.probing.acquire(blocking=False):
            raise ApiError(409, "probe_running", "正在试算")
        try:
            return build_cost.probe(
                config_path(), request.purpose, reorganize=request.reorganize, level=request.level
            )
        except RuntimeError as exc:
            # The service's own words, as the test of the connection shows them, but not in encrypted mode.
            detail = "" if secure.is_encrypted_mode() else str(exc)
            if isinstance(exc, UsageLimitReached):
                raise ApiError(
                    429, "usage_limit", f"模型服务的使用额度用完了：{detail}", reason=detail
                ) from exc
            raise ApiError(502, "probe_failed", f"试算失败：{detail}", reason=detail) from exc
        except (OSError, ValueError, KeyError) as exc:
            raise ApiError(422, "estimate_failed", f"估算失败：{exc}") from exc
        finally:
            self.probing.release()

    def start(self, request: BuildStart) -> dict | None:
        if not request.consent:
            raise ApiError(422, "consent_required", "请先确认把聊天内容发送给模型服务")
        with self.lock:
            if self.busy():
                raise ApiError(409, "build_running", "已经有一次构建在运行")
            found = pipeline.check(config_path(), request.purpose, level=request.level)
            if found["problems"]:
                raise ApiError(422, "build_check_failed", "运行前检查没有通过", problems=found["problems"])
            if request.cost_limit_usd is not None:
                try:
                    build_cost.validate_limit(
                        build_cost.llm_settings(config_path()), request.level, request.cost_limit_usd
                    )
                except ValueError as exc:
                    raise ApiError(422, "cost_limit_unavailable", str(exc)) from exc
            run = pipeline.new_run_dir()
            run.mkdir(parents=True)
            # Shown until the build process writes its own status.
            status = pipeline.new_status(request.purpose, level=request.level)
            status["cost_limit_usd"] = request.cost_limit_usd
            pipeline.write_status(run, status)
            pipeline.record_build(run)
            args = ["build-profile", "--purpose", request.purpose, "--level", request.level]
            args += ["--output-dir", str(run), "--yes"]
            args += ["--reorganize"] if request.reorganize else []
            if request.cost_limit_usd is not None:
                args += ["--cost-limit-usd", str(request.cost_limit_usd)]
            self.process = self.spawn(run, args)
            self.cancelled = None
        return self.latest()

    def spawn(self, run: Path, args: list[str]) -> subprocess.Popen:
        encrypted = secure.is_encrypted_mode()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if encrypted:
            env[REDACT_ENV] = "1"
        with open(run / pipeline.LOG_FILE, "ab") as log:
            options = {
                "cwd": secure.ROOT,
                "stdin": subprocess.DEVNULL,
                "stdout": log,
                "stderr": subprocess.STDOUT,
            }
            options["env"] = env
            if os.name == "nt":
                options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                options["start_new_session"] = True
            if encrypted:
                # The key of the session that asked for the build, which the request runs with.
                return secure.popen_python(self.script or CLI_SCRIPT, args, **options)
            command = [str(self.script)] if self.script else ["-m", "weclone.cli"]
            return subprocess.Popen([sys.executable, *command, *args], **options)

    def cancel(self):
        run = pipeline.last_build()
        status = pipeline.read_status(run) if run is not None else None
        if status is None or status["state"] != "running" or not self.running():
            raise ApiError(409, "build_not_running", "没有正在运行的构建")
        if os.name == "nt":
            raise ApiError(409, "build_cancel_unsupported", "Windows 上暂时不能从网页取消构建")
        pid, pgid = status.get("pid"), status.get("pgid")
        if pgid is None and self.started_here():
            # Started here in a new session, before the build wrote its own status.
            pid = pgid = self.process.pid
        if pgid is None:
            raise ApiError(409, "build_not_running", "没有正在运行的构建")
        try:
            # A build sharing the server's process group, as one started by the same script can, is stopped alone.
            if pgid == os.getpgrp():
                os.kill(pid, signal.SIGTERM)
            else:
                os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.cancelled = run

    def versions(self) -> list[dict]:
        current = self.runs.run_dir()
        found = []
        if pipeline.RUNS_DIR.is_dir():
            found = sorted(
                (
                    path
                    for path in pipeline.RUNS_DIR.iterdir()
                    if path.is_dir() and not path.name.startswith(".")
                ),
                reverse=True,
            )
        if current is not None and not any(same(current, run) for run in found):
            found.insert(0, current)
        listed = []
        for run in found:
            status = pipeline.read_status(run)
            complete = pipeline.run_complete(run)
            # Builds of earlier WeClone versions, and directories that are no build, such as ones copied by hand,
            # are left out.
            if status is None or status.get("format") != pipeline.PROFILE_FORMAT:
                continue
            listed.append(
                {
                    "name": run.name,
                    "purpose": status["purpose"],
                    "level": pipeline.level_of(status),
                    "state": self.state(run, status),
                    "complete": complete,
                    "current": same(run, current),
                    "started_at": status["started_at"],
                    "generated_at": generated_at(run),
                    "style": style_view.complete(run / pipeline.STYLE_DIR),
                }
            )
        return listed

    def choose(self, name: str):
        latest = pipeline.last_build()
        run = pipeline.RUNS_DIR / name
        if Path(name).name != name or name.startswith("."):
            raise ApiError(404, "run_not_found", "没有这个版本")
        if not run.is_dir():
            if latest is None or latest.name != name:
                raise ApiError(404, "run_not_found", "没有这个版本")
            run = latest
        self.runs.switch(run)

    def delete(self, name: str):
        run = pipeline.RUNS_DIR / name
        if Path(name).name != name or name.startswith(".") or not run.is_dir():
            raise ApiError(404, "run_not_found", "没有这个版本")
        with self.lock:
            if self.running() and same(run, pipeline.last_build()):
                raise ApiError(409, "run_building", "这个版本还在构建")
            self.runs.remove(run)


def install_build(app: FastAPI, runs, *, script: Path | None = None) -> Builds:
    """`script` replaces weclone/cli.py as the program a web build runs, for tests."""
    builds = Builds(runs, script=script)

    @app.get("/api/build/check")
    def build_check(purpose: Purpose = "assistant"):
        return builds.check(purpose)

    @app.get("/api/build/estimate")
    def build_estimate(purpose: Purpose = "assistant", reorganize: bool = False):
        return builds.estimate(purpose, reorganize)

    @app.post("/api/build/probe")
    def build_probe(request: BuildProbe):
        return builds.probe(request)

    @app.get("/api/build")
    def build_status():
        builds.settle()
        return builds.latest()

    @app.post("/api/build", status_code=202)
    def build_start(request: BuildStart):
        return builds.start(request)

    @app.delete("/api/build")
    def build_cancel():
        builds.cancel()
        return {"ok": True}

    @app.get("/api/runs")
    def run_list():
        builds.settle()
        return builds.versions()

    @app.put("/api/run")
    def run_choose(request: RunChoice):
        builds.choose(request.name)
        return {"name": request.name}

    @app.delete("/api/runs/{name}")
    def run_delete(name: str):
        builds.delete(name)
        return {"ok": True}

    return builds
