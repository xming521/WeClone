"""Build a profile from chat data, keeping each run's intermediate results separate.

One build runs at a time, under a lock that the command line and the web server share. Each build writes its stages
into a status file in its result directory, so the web shows the progress of a build whoever started it.
"""

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from time import monotonic, perf_counter

import click
import pyjson5
from filelock import FileLock, Timeout

from weclone.core.inference import usage
from weclone.core.inference.usage import METER, RequestsFailing
from weclone.data.agent.build_levels import LEVELS, Level, extracts_style, standard_sessions
from weclone.utils import secure_storage
from weclone.utils.log import logger

RUNS_DIR = secure_storage.HOME / "dataset/res_csv/agent/profile_runs"
LOCK_NAME = ".build.lock"
# Holds the result directory of the latest build, written when it starts.
LAST_BUILD_NAME = ".last_build"
STATUS_FILE = "build_status.json"
LOG_FILE = "build.log"
# A server writes these into the result directory before it starts the build there.
BUILD_FILES = {STATUS_FILE, LOG_FILE}
# The label of each stage, in order. stage_list says which of them a build has.
STAGES = {
    "snapshot": "准备聊天数据",
    "typing": "统计打字习惯",
    "distill_profile": "抽取画像记忆",
    "distill_event": "抽取事件记忆",
    "organize": "划分板块、分类和汇总记忆",
    "hierarchy": "把事实分成主题，生成画像层级",
    "summaries": "生成画像总结",
    "style": "抽取语言风格",
}
PROGRESS_SECONDS = 1.0
# The format of the profile a run holds, in its profile file and its status file. Runs of other formats are not read.
PROFILE_FORMAT = 3
PROFILE_FILE = Path("profile_hierarchy") / "profile_hierarchy.json"
# The web settings, beside the conclusions, where the server keeps which run it shows.
WEB_SETTINGS_FILE = "web.sqlite3"
# The owner's interaction rhythm, computed from the raw chats at the first step (interaction_rhythm).
RHYTHM_FILE = "interaction.json"
# Standard and full clones include typing habits in style. Quick and assistant runs store them separately.
STYLE_DIR = "style"
TYPING_DIR = "typing"


class BuildCancelled(BaseException):
    """Raised by the SIGTERM handler, so the stages unwind as they do on Ctrl+C."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _stage(label: str, **counts):
    """Logs the start and end of a stage. The counts, such as its step, stay in an encrypted log too."""
    started = perf_counter()
    logger.info("{label}：开始", label=label, counts=counts)
    try:
        yield
    except BaseException as exc:
        logger.error(
            "{label}：失败（{error}），耗时 {counts[seconds]} 秒",
            label=label,
            error=type(exc).__name__,
            counts={**counts, "seconds": round(perf_counter() - started, 1)},
        )
        raise
    else:
        logger.info(
            "{label}：完成，耗时 {counts[seconds]} 秒",
            label=label,
            counts={**counts, "seconds": round(perf_counter() - started, 1)},
        )


def build_lock() -> FileLock:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return FileLock(RUNS_DIR / LOCK_NAME)


def build_running() -> bool:
    lock = build_lock()
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def last_build() -> Path | None:
    try:
        return Path((RUNS_DIR / LAST_BUILD_NAME).read_text(encoding="utf-8").strip())
    except OSError:
        return None


def record_build(run_dir: Path) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / LAST_BUILD_NAME).write_text(str(run_dir.resolve()), encoding="utf-8")


def read_status(run_dir: Path) -> dict | None:
    try:
        return json.loads((run_dir / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_status(run_dir: Path, status: dict) -> None:
    """Plaintext in either storage mode: stages, counts and times, never chat content."""
    path = run_dir / STATUS_FILE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_complete(run: Path) -> bool:
    """Whether the run holds a profile of the current format. Read from the plaintext status file, so listing runs
    decrypts nothing."""
    status = read_status(run)
    return (
        status is not None
        and status.get("format") == PROFILE_FORMAT
        and secure_storage.file_exists(run / PROFILE_FILE)
    )


def of_all_chats(run: Path) -> bool:
    """Whether the run may be shown, and used, without being named: complete and of all the chats. A run built up to
    a cutoff is for replay, used only where it is named."""
    return run_complete(run) and not (read_status(run) or {}).get("cutoff")


def level_of(status: dict | None) -> Level | None:
    """The level of a run by its status. Builds before there were levels were all full."""
    return None if status is None else status.get("level", "full")


def quick_run() -> Path | None:
    """The newest quick build of all the chats: what a clone is made from while there is no profile."""
    for run in sorted(RUNS_DIR.glob("*/"), reverse=True):
        status = read_status(run)
        if (
            status is not None
            and level_of(status) == "quick"
            and status["state"] == "succeeded"
            and status["format"] == PROFILE_FORMAT
            and not status.get("cutoff")
        ):
            return run
    return None


def newest_run() -> Path | None:
    """The newest complete run of all the chats."""
    return next((run for run in sorted(RUNS_DIR.glob("*/"), reverse=True) if of_all_chats(run)), None)


def shown_run() -> Path | None:
    """The run the web shows: the one last opened there, or else the newest. The previous version of an update."""
    path = secure_storage.configure()["state_dir"] / WEB_SETTINGS_FILE
    saved = None
    if path.is_file():
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                row = db.execute("SELECT value FROM settings WHERE key='current_run'").fetchone()
            saved = Path(row[0]) if row else None
        except sqlite3.Error:
            saved = None
    return saved if saved is not None and of_all_chats(saved) else newest_run()


def stage_list(purpose: str, level: Level = "full") -> list[tuple[int, str, str]]:
    """The step, key and label of each stage of a build, the [n/N] of the command line."""
    if level == "quick":
        keys = ["snapshot", "typing"]
    else:
        # The whole speaking style has the typing habits in it.
        left_out = "typing" if extracts_style(purpose, level) else "style"
        keys = [key for key in STAGES if key != left_out]
    return [(step, key, STAGES[key]) for step, key in enumerate(keys, 1)]


def new_status(purpose: str, pid: int | None = None, pgid: int | None = None, level: Level = "full") -> dict:
    """A build that has started and has no stage running yet. `usage` is what its model calls used so far, in all
    and in each stage, with the cost in US dollars, or none when the model has no price. `estimate` is
    build_cost.describe() of the snapshot."""
    return {
        "format": PROFILE_FORMAT,
        "purpose": purpose,
        "level": level,
        "state": "running",
        "pid": pid,
        "pgid": pgid,
        "started_at": _now(),
        "finished_at": None,
        "chats": None,
        "usage": None,
        "estimate": None,
        "stages": [
            {
                "step": step,
                "key": key,
                "state": "pending",
                "started_at": None,
                "finished_at": None,
                # Requests done, in all, and failed for good, for the stages that count them.
                "done": None,
                "total": None,
                "failed": None,
                "unit": None,
                "usage": None,
            }
            for step, key, _ in stage_list(purpose, level)
        ],
        "error": None,
    }


class Build:
    """The status file of one build, rewritten at every change, and every second while the model calls of the build
    use more. `workers` is how many requests the build keeps out at once, which tells when they keep failing."""

    def __init__(
        self,
        run_dir: Path,
        purpose: str,
        workers: int | None = None,
        level: Level = "full",
        cost_limit_usd: float | None = None,
    ):
        self.run_dir = run_dir
        self.stages = stage_list(purpose, level)
        self.steps = len(self.stages)
        self.status = new_status(
            purpose, os.getpid(), os.getpgrp() if hasattr(os, "getpgrp") else None, level
        )
        self.current: dict | None = None
        self.lock = threading.RLock()
        self.started = self.stage_started = self.saved = METER.totals()
        METER.limit = None
        METER.watch(workers, cost_limit_usd)
        self.status["cost_limit_usd"] = cost_limit_usd
        self.saved_at = 0.0
        self.save()

    def save(self) -> None:
        with self.lock:
            self.saved = METER.totals()
            self.status["usage"] = usage.subtract(self.saved, self.started)
            if self.current is not None:
                self.current["usage"] = usage.subtract(self.saved, self.stage_started)
            write_status(self.run_dir, self.status)
            self.saved_at = monotonic()

    @contextmanager
    def stage(self, key: str):
        index, (step, _, label) = next((i, stage) for i, stage in enumerate(self.stages) if stage[1] == key)
        with self.lock:
            self.current = self.status["stages"][index]
            self.current.update(state="running", started_at=_now())
            self.stage_started = METER.totals()
            self.save()
        with _stage(f"[{step}/{self.steps}] {label}", step=step, steps=self.steps):
            # A stage that met the usage limit, or whose requests kept failing, ends the build, also when it goes on
            # without the answers or fails over them.
            try:
                yield
            except Exception as exc:
                stopped = METER.stopped()
                if stopped is not None and not isinstance(exc, type(stopped)):
                    raise stopped from exc
                raise
            stopped = METER.stopped()
            if stopped is not None:
                raise stopped
        with self.lock:
            self.current.update(state="succeeded", finished_at=_now())
            self.save()
            self.current = None

    def progress(self, done: int, total: int, failed: int = 0) -> None:
        """Requests done, in all, and failed for good, in the running stage."""
        with self.lock:
            if self.current is None:
                return
            self.current.update(done=done, total=total, failed=failed, unit="requests")
            if done in (0, total) or monotonic() - self.saved_at >= PROGRESS_SECONDS:
                self.save()

    def _tick(self, stop: threading.Event) -> None:
        while not stop.wait(PROGRESS_SECONDS):
            if METER.totals() != self.saved:
                self.save()

    @contextmanager
    def running(self):
        """Records how the build ends. SIGTERM, Ctrl+C and an aborted prompt end it as cancelled."""

        def cancel(signum, frame):
            raise BuildCancelled()

        previous = signal.signal(signal.SIGTERM, cancel)
        stop = threading.Event()
        threading.Thread(target=self._tick, args=(stop,), name="build-status", daemon=True).start()
        try:
            yield
        except (BuildCancelled, KeyboardInterrupt, click.Abort):
            self.finish("cancelled")
            raise
        except BaseException as exc:
            self.finish("failed", exc)
            raise
        else:
            self.finish("succeeded")
        finally:
            stop.set()
            METER.watch(None)
            signal.signal(signal.SIGTERM, previous)

    def finish(self, state: str, exc: BaseException | None = None) -> None:
        with self.lock:
            if self.current is not None:
                self.current.update(state=state, finished_at=_now())
            if exc is not None:
                step, key = (self.current["step"], self.current["key"]) if self.current else (None, None)
                self.status["error"] = {
                    "step": step,
                    "key": key,
                    "type": type(exc).__name__,
                    # Persistent logs keep only the exception class in encrypted mode, and so does this file.
                    "message": "" if secure_storage.is_encrypted_mode() else str(exc)[:1000],
                    # The HTTP status of the last failed request, when the requests kept failing.
                    "status": exc.status if isinstance(exc, RequestsFailing) else None,
                }
            self.status.update(state=state, finished_at=_now())
            self.save()


def _problem(code: str, message: str, **params) -> dict:
    return {"code": code, "params": params, "message": message}


def chat_problems() -> tuple[dict, list[dict]]:
    """How many chats the sources hold, counted from their source.json without reading them, and a problem when
    there are none."""
    from weclone.data import sources

    count = sum(source["chats"] for source in sources.list_sources())
    problems = [] if count else [_problem("chats_missing", "还没有添加聊天记录")]
    return {"count": count}, problems


def codex_problems(command: str) -> list[dict]:
    """Whether the Codex CLI is there and signed in."""
    if shutil.which(command) is None:
        return [_problem("codex_missing", f"找不到 Codex CLI：{command}", command=command)]
    try:
        logged_in = (
            subprocess.run(
                [command, "login", "status"], capture_output=True, timeout=30, check=False
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        logged_in = False
    if not logged_in:
        return [
            _problem("codex_logged_out", f"Codex CLI 没有登录，请先执行 {command} login", command=command)
        ]
    return []


def _backend_problems(config_path: Path, max_context_tokens: int | None) -> tuple[dict, list[dict]]:
    from weclone.data.agent import distill_profile, organize_memories

    args = distill_profile.default_args()
    args.config_path = config_path
    try:
        args = distill_profile.resolve_llm_args(args)
    except (OSError, ValueError) as exc:
        return {"provider": None, "model": None, "max_context_tokens": max_context_tokens}, [
            _problem("config_invalid", f"配置文件有误：{exc}", detail=str(exc))
        ]
    backend = {"provider": args.llm_provider, "model": args.model, "max_context_tokens": max_context_tokens}
    if args.llm_provider == "api":
        # The endpoint build_llm_client reads.
        config = pyjson5.loads(config_path.read_text(encoding="utf-8")).get("make_dataset_args") or {}
        backend["model"] = str(config.get("model_name") or "").strip() or None
        missing = [
            key for key in ("base_url", "llm_api_key", "model_name") if not str(config.get(key) or "").strip()
        ]
        problems = []
        if missing:
            problems.append(
                _problem(
                    "api_config_missing",
                    f"settings.jsonc 的 make_dataset_args 里没有填 {'、'.join(missing)}",
                    keys=missing,
                )
            )
        if max_context_tokens is None:
            args.max_context_tokens = None
            try:
                backend["max_context_tokens"] = organize_memories.resolve_context_window(args)
            except ValueError as exc:
                problems.append(_problem("config_invalid", f"配置文件有误：{exc}", detail=str(exc)))
        return backend, problems

    problems = codex_problems(args.codex_command)
    if problems:
        return backend, problems
    if max_context_tokens is None:
        args.max_context_tokens = None
        backend["max_context_tokens"] = organize_memories.resolve_context_window(args)
    return backend, []


def _style_problems(config_path: Path) -> list[dict]:
    from weclone.data.agent.distill_style import run as distill_style

    ltp_model = distill_style.parse_args(
        ["--input-dir", ".", "--output", ".", "--settings", str(config_path)]
    ).ltp_model
    commands = []
    if find_spec("ltp") is None:
        commands.append("uv pip install --group style --torch-backend cpu -e .")
    if not ltp_model.is_dir():
        folder = f'"{ltp_model}"' if " " in str(ltp_model) else ltp_model
        commands.append(f"hf download LTP/base --local-dir {folder}")
    if not commands:
        return []
    return [
        _problem(
            "style_deps_missing",
            f"标准和完整档需要抽取语言风格，请先执行 {'，再执行 '.join(commands)}",
            commands=commands,
        )
    ]


def check(
    config_path: Path, purpose: str, max_context_tokens: int | None = None, level: Level = "full"
) -> dict:
    """What would stop a build before its first model call, found without calling the model. A quick build makes no
    call, but the clone it is for answers with the same model service."""
    secure_storage.configure(config_path)
    chats, problems = chat_problems()
    backend, backend_problems = _backend_problems(config_path, max_context_tokens)
    # Marked for the web page, where unsaved changes to the model service make them out of date.
    problems += [{**problem, "backend": True} for problem in backend_problems]
    if extracts_style(purpose, level):
        problems += _style_problems(config_path)
    if build_running():
        problems.append(_problem("build_running", "已经有一次构建在运行"))
    return {"backend": backend, "chats": chats, "problems": problems}


def new_run_dir() -> Path:
    return RUNS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def run(
    *,
    purpose: str,
    output_dir: Path | None,
    config_path: Path,
    level: Level = "full",
    max_context_tokens: int | None = None,
    confirmed: bool = False,
    reorganize: bool = False,
    cutoff: datetime | None = None,
    cost_limit_usd: float | None = None,
) -> Path:
    """Returns the profile file, or the result directory of a quick build, which makes no profile. `reorganize`
    divides the domains anew and organizes every memory again, instead of updating the profile shown now, the
    previous version; without one the profile is organized from scratch anyway. `cutoff` builds the profile from the
    messages before it alone, for replay."""
    from weclone.data.agent import build_cost, distill_profile
    from weclone.data.agent.distill_style import clone
    from weclone.data.agent.distill_style import run as distill_style

    secure_storage.configure(config_path)
    # Taken before this build's run exists, which holds no profile yet anyway.
    # A build up to a cutoff must not see what came after it, so it neither updates the shown version nor writes the
    # summaries the owner keeps.
    previous = None if cutoff is not None else shown_run()
    from_scratch = reorganize or previous is None
    found = check(config_path, purpose, max_context_tokens, level)
    if found["problems"]:
        raise ValueError(
            "\n".join(["运行前检查没有通过："] + [f"- {item['message']}" for item in found["problems"]])
        )
    settings = build_cost.llm_settings(config_path)
    build_cost.validate_limit(settings, level, cost_limit_usd)
    shown_level = level_of(read_status(previous)) if previous is not None else None
    if shown_level is not None and LEVELS.index(level) < LEVELS.index(shown_level):
        raise ValueError(
            "当前画像的强度比这次选的高，按这次的强度重新构建会丢掉一部分画像。分身可以直接用当前画像：weclone-cli "
            "import-profile；要更新画像，请选不低于当前画像的强度。"
        )
    max_context_tokens = found["backend"]["max_context_tokens"]
    args = distill_profile.default_args()
    args.config_path = config_path
    args = distill_profile.resolve_llm_args(args)
    if output_dir is None:
        output_dir = new_run_dir()
    if output_dir.exists() and any(path.name not in BUILD_FILES for path in output_dir.iterdir()):
        raise ValueError(f"结果目录非空，请指定新的目录：{output_dir}")
    people_dir = output_dir / "people"
    distill_dir = output_dir / "distill"
    organization_dir = output_dir / "memory_organization"
    hierarchy_dir = output_dir / "profile_hierarchy"
    args.input_dir, args.output_dir = people_dir, distill_dir
    stages = [key for _, key, _ in stage_list(purpose, level)]
    style_argv = ["--input-dir", str(people_dir), "--settings", str(config_path)]
    if cutoff is not None:
        style_argv += ["--cutoff", cutoff.isoformat()]
    click.echo(f"本次结果目录：{output_dir}")
    if level != "quick":
        task = "用户画像、事件记忆和语言风格" if "style" in stages else "用户画像和事件记忆"
        click.echo(f"抽取内容：{task}")
        click.echo(f"输入 Token 上限：{max_context_tokens}")
        if not confirmed and not distill_profile.confirm_distillation(args, task=task, file_count=None):
            raise click.Abort()

    lock = build_lock()
    try:
        # A server polling the lock holds it for a moment.
        lock.acquire(timeout=5)
    except Timeout:
        raise RuntimeError("已经有一次构建在运行") from None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        record_build(output_dir)
        METER.price = build_cost.price_of(settings)
        build = Build(
            output_dir, purpose, workers=args.batch_size, level=level, cost_limit_usd=cost_limit_usd
        )
        build.status["cutoff"] = cutoff.isoformat() if cutoff is not None else None
        with build.running():
            with _stage("启动：加载抽取与整理模块"):
                from weclone.data.agent import distill_event, llm_profile_hierarchy, organize_memories

            with build.stage("snapshot"):
                from weclone.data.agent import chat_snapshot

                chat_snapshot.build_snapshot(people_dir, cutoff=cutoff, rhythm_path=output_dir / RHYTHM_FILE)

            source_files = list(distill_profile.iter_chat_files(people_dir))
            if not source_files:
                raise FileNotFoundError(f"没有生成聊天样本：{people_dir}")
            logger.info("聊天样本准备完成：{counts[chats]} 个聊天文件。", counts={"chats": len(source_files)})
            with build.lock:
                build.status["chats"] = len(source_files)
            if "typing" in stages:
                with build.stage("typing"):
                    distill_style.main([*style_argv, "--output", str(output_dir / TYPING_DIR), "--typing"])
            if level == "quick":
                return output_dir
            chats = build_cost.chats_of_snapshot(people_dir)
            sessions = standard_sessions(chats) if level == "standard" else None
            try:
                plan, _ = build_cost.count(chats, settings, purpose, from_scratch, level)
                estimate = build_cost.describe(plan, build_cost.saved_probe(settings), settings)
            except Exception as exc:
                # The estimate only informs, so a build goes on without it.
                logger.warning("构建前的估算失败：{error}", error=exc)
                estimate = None
            with build.lock:
                build.status["estimate"] = estimate

            with build.stage("distill_profile"):
                # Samples whose requests failed are left out, and the next build asks only for those. Raises when
                # every request failed.
                distill_profile.main(
                    input_dir=people_dir,
                    output_dir=distill_dir,
                    config_path=config_path,
                    confirmed=True,
                    on_progress=build.progress,
                    sessions=sessions,
                )
            with build.stage("distill_event"):
                distill_event.main(
                    input_dir=people_dir,
                    output_dir=distill_dir,
                    config_path=config_path,
                    confirmed=True,
                    on_progress=build.progress,
                    sessions=sessions,
                )

            with build.stage("organize"):
                organize_memories.main(
                    [
                        "--stage",
                        "all",
                        "--input-dir",
                        str(distill_dir),
                        "--output-dir",
                        str(organization_dir),
                        "--config-path",
                        str(config_path),
                        "--max-context-tokens",
                        str(max_context_tokens),
                        *(["--previous-run", str(previous)] if previous is not None else []),
                        *(["--from-scratch"] if reorganize else []),
                    ]
                )

            with build.stage("hierarchy"):
                llm_profile_hierarchy.main(
                    [
                        "--input-path",
                        str(organization_dir / "organized_memories.json"),
                        "--output-dir",
                        str(hierarchy_dir),
                        "--config-path",
                        str(config_path),
                        "--max-context-tokens",
                        str(max_context_tokens),
                        *(["--from-scratch"] if reorganize else []),
                    ]
                )
                result = secure_storage.resolve_path(hierarchy_dir / "profile_hierarchy.json")
                if not result.is_file():
                    raise FileNotFoundError(f"没有生成画像文件：{result}")

            # The profile is done by now, so domains left without a summary only get a note.
            with build.stage("summaries"):
                from weclone.server.profile_summary import build_summaries

                save_summaries, missing = (
                    (lambda: "", "") if cutoff is not None else build_summaries(output_dir)
                )
            if missing:
                click.echo(f"画像总结：{missing}")

            if "style" in stages:
                with build.stage("style"):
                    samples, days = clone.style_limits(level)
                    style_argv += ["--clone", "--llm-samples", str(samples), "--window-days", str(days)]
                    distill_style.main(
                        [*style_argv, "--output", str(output_dir / STYLE_DIR)],
                        on_progress=build.progress,
                    )

            # Only now: until the build has succeeded the version shown is the previous one, whose summaries these
            # replace.
            unsaved = save_summaries()
            if unsaved:
                click.echo(f"画像总结：{unsaved}")
    finally:
        lock.release()
    return result
