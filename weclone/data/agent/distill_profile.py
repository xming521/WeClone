"""Profile (state) and event memories from chat samples, several samples per model request.

Each sample's answer is kept in the LLM cache under its extraction rules and chat text, so a rerun extracts only
the samples that have no answer yet: those that failed, and those whose text is new or changed.
"""

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, NamedTuple

import click
import pyjson5

from weclone.core.inference.llm_client import generate_each
from weclone.data.agent.distill_windows import (
    ChatSample,
    Window,
    check_window,
    group_samples,
    make_window_request,
    sample_cache_key,
    window_prompt,
)
from weclone.data.agent.llm_cache import LLMCache
from weclone.utils import secure_storage
from weclone.utils.log import logger

DEFAULT_CONFIG_PATH = Path("settings.jsonc")
DEFAULT_TARGET_ROLE = "assistant"
DEFAULT_PROVIDER = "codex_exec"
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_TOKENS = None
DEFAULT_TIMEOUT = 120
STATE_WRITEBACK_FIELD = "state_memories"
# Each task writes its answers into copies of the chat files, in its own subdirectory and field.
TASK_OUTPUTS = {"state": ("state_people", STATE_WRITEBACK_FIELD), "event": ("event_people", "event_memories")}
TASK_LABELS = {"state": "用户画像", "event": "事件记忆"}
TASK = "state"

DEFAULT_LIMIT_FILES = None
DEFAULT_LIMIT_RECORDS = None
_print_lock = threading.Lock()


def default_args() -> SimpleNamespace:
    return SimpleNamespace(
        config_path=DEFAULT_CONFIG_PATH,
        target_role=DEFAULT_TARGET_ROLE,
        llm_provider=None,
        model=None,
        effort=None,
        reasoning_effort=None,
        extra_body=None,
        structured_output=None,
        batch_size=None,
        max_samples_per_window=8,
        max_content_chars=400,
        codex_command=None,
        codex_sandbox=None,
        max_tokens=None,
        timeout=None,
        limit_files=DEFAULT_LIMIT_FILES,
        limit_records=DEFAULT_LIMIT_RECORDS,
        dry_run=False,
        indent=2,
    )


def log(message: str) -> None:
    with _print_lock:
        print(message, flush=True)


def load_json(path: Path) -> Any:
    return secure_storage.read_json(path)


def load_codex_exec_config(config_path: Path) -> dict[str, Any]:
    config_data = pyjson5.loads(config_path.read_text(encoding="utf-8"))
    codex_config = config_data.get("codex_exec_args", {})
    if not isinstance(codex_config, dict):
        raise ValueError(f"codex_exec_args must be an object in {config_path}")
    return codex_config


def load_agent_distill_config(config_path: Path) -> dict[str, Any]:
    config_data = pyjson5.loads(config_path.read_text(encoding="utf-8"))
    distill_config = config_data.get("agent_distill_args", {})
    if distill_config is None:
        return {}
    if not isinstance(distill_config, dict):
        raise ValueError(f"agent_distill_args must be an object in {config_path}")
    return distill_config


def normalize_llm_provider(provider: Any) -> str:
    text = str(provider or DEFAULT_PROVIDER).strip().lower().replace("-", "_")
    if text in {"codex", "codex_exec"}:
        return "codex_exec"
    if text in {"api", "openai", "deepseek", "openrouter", "openai_compatible"}:
        return "api"
    raise ValueError(f"unknown agent_distill_args.llm_provider: {provider}")


def required_config_value(
    config: dict[str, Any],
    key: str,
    config_path: Path,
    *,
    section: str = "agent_distill_args",
) -> Any:
    value = config.get(key)
    if value is None or value == "":
        raise ValueError(f"{section}.{key} is required in {config_path}")
    return value


def required_config_str(
    config: dict[str, Any],
    key: str,
    config_path: Path,
    *,
    section: str = "agent_distill_args",
) -> str:
    text = str(required_config_value(config, key, config_path, section=section)).strip()
    if not text:
        raise ValueError(f"{section}.{key} is required in {config_path}")
    return text


def positive_config_int(
    config: dict[str, Any],
    key: str,
    default: int,
    *,
    section: str,
    config_path: Path,
) -> int:
    value = config.get(key, default)
    if type(value) is not int or value < 1:
        raise ValueError(f"{section}.{key} must be a positive integer in {config_path}")
    return value


def optional_positive_config_int(
    config: dict[str, Any],
    key: str,
    default: int | None,
    *,
    section: str,
    config_path: Path,
) -> int | None:
    value = config.get(key, default)
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{section}.{key} must be a positive integer or null in {config_path}")
    return value


def optional_config_str(config: dict[str, Any], key: str, *, section: str, config_path: Path) -> str | None:
    value = config.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{section}.{key} must be a string or null in {config_path}")
    return value.strip()


def optional_config_object(
    config: dict[str, Any], key: str, *, section: str, config_path: Path
) -> dict[str, Any] | None:
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{section}.{key} must be an object or null in {config_path}")
    return value


def resolve_llm_args(args: SimpleNamespace) -> SimpleNamespace:
    distill_config = load_agent_distill_config(args.config_path)
    args.llm_provider = normalize_llm_provider(args.llm_provider or distill_config.get("llm_provider"))
    for name in ("max_samples_per_window", "max_content_chars"):
        value = distill_config.get(name, getattr(args, name))
        if type(value) is not int or value < 1:
            raise ValueError(f"agent_distill_args.{name} must be a positive integer")
        setattr(args, name, value)

    # codex exec takes every request setting from codex_exec_args. The API backend reads its endpoint from
    # make_dataset_args and its concurrency, timeout, token limit and request extras from agent_distill_args.
    codex = args.llm_provider == "codex_exec"
    section = "codex_exec_args" if codex else "agent_distill_args"
    config = load_codex_exec_config(args.config_path) if codex else distill_config
    args.batch_size = positive_config_int(
        config, "batch_size", DEFAULT_BATCH_SIZE, section=section, config_path=args.config_path
    )
    args.max_tokens = optional_positive_config_int(
        config, "max_tokens", DEFAULT_MAX_TOKENS, section=section, config_path=args.config_path
    )
    args.timeout = positive_config_int(
        config, "timeout", DEFAULT_TIMEOUT, section=section, config_path=args.config_path
    )

    if not codex:
        from weclone.core.inference.llm_client import STRUCTURED_OUTPUTS

        args.model = None
        args.effort = None
        args.reasoning_effort = optional_config_str(
            config, "reasoning_effort", section=section, config_path=args.config_path
        )
        args.extra_body = optional_config_object(
            config, "extra_body", section=section, config_path=args.config_path
        )
        args.structured_output = optional_config_str(
            config, "structured_output", section=section, config_path=args.config_path
        )
        if args.structured_output not in (None, *STRUCTURED_OUTPUTS):
            raise ValueError(
                f"{section}.structured_output must be one of {', '.join(STRUCTURED_OUTPUTS)} in {args.config_path}"
            )
        args.codex_command = None
        args.codex_sandbox = None
        return args

    args.model = required_config_str(config, "model", args.config_path, section=section)
    args.effort = required_config_str(config, "effort", args.config_path, section=section)
    args.codex_command = required_config_str(config, "command", args.config_path, section=section)
    args.codex_sandbox = required_config_str(config, "sandbox", args.config_path, section=section)
    return args


def build_client(service: SimpleNamespace, **overrides: Any):
    """The model client of a service that `resolve_llm_args` resolved. `overrides` go to build_llm_client."""
    from weclone.core.inference.llm_client import build_llm_client

    options = {
        "config_path": service.config_path,
        "model": service.model,
        "max_workers": service.batch_size,
        "timeout": service.timeout,
        "effort": service.effort,
        "reasoning_effort": service.reasoning_effort,
        "extra_body": service.extra_body,
        "structured_output": service.structured_output,
        "command": service.codex_command,
        "sandbox": service.codex_sandbox,
    }
    return build_llm_client(service.llm_provider, **{**options, **overrides})


def atomic_save_any_json(path: Path, payload: Any, *, indent: int) -> None:
    secure_storage.write_json(path, payload, indent=indent, default=str)


def iter_chat_files(input_dir: Path) -> Iterable[Path]:
    for path in secure_storage.iter_files(input_dir):
        if "manifest" in path.name:
            continue
        yield secure_storage.logical_path(path)


def confirm_distillation(args: SimpleNamespace, *, task: str, file_count: int | None) -> bool:
    input_summary = f"{file_count} 个聊天文件" if file_count is not None else "聊天文件数将在数据准备后确定"
    click.echo(f"即将执行{task}蒸馏：输入 {args.input_dir}（{input_summary}），输出 {args.output_dir}。")
    click.echo(f"模型后端：{args.llm_provider}。输入目录中的聊天样本将交给该模型处理。")
    click.echo("聊天内容可能包含身份、联系方式和私密对话；模型服务可能记录或留存这些内容，存在隐私泄露风险。")
    click.echo("已经抽取过的聊天样本直接读取缓存结果，不会再次发送。")
    click.echo("请确认你有权处理这些聊天记录，并同意将聊天内容发送给该模型服务。")
    try:
        return click.confirm("继续执行？", default=False)
    except click.Abort:
        return False


def batched(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    size = max(1, int(batch_size or 1))
    for start in range(0, len(items), size):
        yield items[start : start + size]


def chat_items(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get("messages"), list)]


def parse_sample_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def current_state_time_window(items: list[dict[str, Any]]) -> tuple[datetime | None, datetime | None]:
    times = [parsed for item in items if (parsed := parse_sample_time(item.get("time"))) is not None]
    if not times:
        return None, None
    latest_time = max(times)
    return latest_time, latest_time - timedelta(days=14)


def allow_current_state(item: dict[str, Any], cutoff_time: datetime | None) -> bool:
    sample_time = parse_sample_time(item.get("time"))
    return cutoff_time is not None and sample_time is not None and sample_time >= cutoff_time


def output_path_for(output_dir: Path, source_path: Path, task: str) -> Path:
    return output_dir / TASK_OUTPUTS[task][0] / source_path.name


def sample_id_for(item: dict[str, Any], source_index: int) -> str:
    for key in ("id", "local_id"):
        value = item.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return str(source_index)


def written_answer(task: str, result: dict[str, Any]) -> Any:
    """What a validated sample result writes into the sample: its memories, or its non-empty event arrays."""
    if task == "state":
        return result["memories"]
    return {kind: events for kind, events in result.items() if events}


class SamplePlan(NamedTuple):
    samples: list[ChatSample]
    keys: dict[int, str]  # cache key by source index
    answers: dict[str, Any]  # cached answers by cache key
    windows: list[list[ChatSample]]  # the samples without an answer, as they are sent


def plan_samples(
    items: list[dict[str, Any]],
    current_state_since: datetime | None,
    *,
    task: str,
    target_role: str,
    cache: LLMCache,
    max_samples_per_window: int,
    max_content_chars: int,
) -> SamplePlan:
    """The samples of a chat file, the answers the cache has for them, and the requests the rest go out in."""
    samples = [
        ChatSample(index, sample_id_for(item, index), item, allow_current_state(item, current_state_since))
        for index, item in enumerate(items)
    ]
    keys = {
        sample.source_index: sample_cache_key(sample, task=task, target_role=target_role)
        for sample in samples
    }
    answers = cache.get_many(keys.values())
    pending = [sample for sample in samples if keys[sample.source_index] not in answers]
    windows = group_samples(pending, max_samples=max_samples_per_window, max_content_chars=max_content_chars)
    return SamplePlan(samples, keys, answers, windows)


class FileStats(NamedTuple):
    cached: int = 0  # samples answered from the cache
    pending: int = 0  # samples sent to the model
    windows: int = 0  # requests the pending samples were packed into
    failed: int = 0  # pending samples still without an answer after retries
    calls: int = 0  # model calls made, retries included
    failed_windows: int = 0  # requests of the failed samples


class ChatFile:
    """A chat file under extraction: its samples with the answers they have so far, and the windows of the rest."""

    def __init__(self, source_path: Path, output_path: Path, data: Any, total: int, plan: SamplePlan):
        self.source_path = source_path
        self.output_path = output_path
        self.data = data
        self.total = total
        self.keys = plan.keys
        self.windows = plan.windows
        self.pending = sum(len(window) for window in plan.windows)
        self.cached = len(plan.samples) - self.pending
        self.unsettled = len(plan.windows)
        self.failed = self.failed_windows = self.calls = 0

    def stats(self) -> FileStats:
        return FileStats(
            self.cached, self.pending, len(self.windows), self.failed, self.calls, self.failed_windows
        )


def plan_file(
    source_path: Path,
    *,
    task: str,
    output_dir: Path,
    target_role: str,
    cache: LLMCache,
    limit_records: int | None,
    max_samples_per_window: int,
    max_content_chars: int,
    sessions: set[str] | None = None,
) -> ChatFile | None:
    """A chat file with its cached answers filled in, or None when it has no chat records to read, of `sessions`
    alone when given."""
    field = TASK_OUTPUTS[task][1]
    source_data = load_json(source_path)
    all_items = chat_items(source_data)
    _, current_state_since = current_state_time_window(all_items)
    items = all_items[:limit_records] if limit_records is not None else all_items
    if not items:
        logger.warning(f"Skip {source_path}: no chat records found")
        return None
    if sessions is not None:
        items = [item for item in items if item.get("id") in sessions]
        if not items:
            return None
    plan = plan_samples(
        items,
        current_state_since,
        task=task,
        target_role=target_role,
        cache=cache,
        max_samples_per_window=max_samples_per_window,
        max_content_chars=max_content_chars,
    )
    for sample in plan.samples:
        if plan.keys[sample.source_index] in plan.answers:
            sample.item[field] = plan.answers[plan.keys[sample.source_index]]
    chat = ChatFile(
        source_path, output_path_for(output_dir, source_path, task), source_data, len(items), plan
    )
    since = current_state_since.isoformat() if task == "state" and current_state_since else ""
    log(
        f"{source_path.name}: total={chat.total} cached={chat.cached} pending={chat.pending} "
        f"windows={len(chat.windows)} "
        + (f"current_state_since={since} " if since else "")
        + f"output={chat.output_path}"
    )
    return chat


def preview(chat: ChatFile, *, task: str, target_role: str) -> None:
    """The first request of a chat file, for a dry run."""
    if not chat.windows:
        return
    window = chat.windows[0]
    logger.info(f"Dry run: {chat.source_path.name}, samples={[s.sample_id for s in window]}")
    if secure_storage.is_encrypted_mode():
        logger.info("Encrypted mode: dry-run prompt content is not printed")
    else:
        print(window_prompt(window, task=task, target_role=target_role))


def save_file(chat: ChatFile, *, indent: int) -> None:
    """Writes a chat file once all its windows are settled. A sample whose window failed has no answer field, so
    the stages after extraction leave it out and a later build asks it again."""
    atomic_save_any_json(chat.output_path, chat.data, indent=indent)
    logger.info(
        "{file}: extracted={counts[extracted]} failed={counts[failed]} calls={counts[calls]}",
        file=chat.source_path.name,
        counts={
            "total": chat.total,
            "cached": chat.cached,
            "pending": chat.pending,
            "windows": len(chat.windows),
            "extracted": chat.pending - chat.failed,
            "failed": chat.failed,
            "calls": chat.calls,
        },
    )


def extract(
    chats: list[ChatFile],
    *,
    task: str,
    client: Any,
    cache: LLMCache,
    target_role: str,
    provider: str,
    model: str | None,
    effort: str | None,
    max_tokens: int | None,
    batch_size: int,
    indent: int,
    on_window: Callable[[bool], None] | None = None,
) -> None:
    """Sends the windows of all the chat files, as many at once as the client allows. A window whose answer fails
    twice leaves its samples without one, and the others go on. on_window is told, for each window, whether it
    failed."""
    field = TASK_OUTPUTS[task][1]
    for chat in chats:
        if not chat.windows:
            save_file(chat, indent=indent)
    jobs = (
        (
            Window(task, window, chat),
            make_window_request(
                window,
                task=task,
                source_path=chat.source_path,
                target_role=target_role,
                provider=provider,
                model=model,
                effort=effort,
                max_tokens=max_tokens,
            ),
        )
        for chat in chats
        for window in chat.windows
    )
    answered, unsaved = [], 0
    try:
        for settled in generate_each(client, jobs, check_window):
            window, chat = settled.job.samples, settled.job.source
            chat.calls += len(settled.attempts)
            if settled.error:
                chat.failed += len(window)
                chat.failed_windows += 1
                logger.warning(
                    "LLM window failed for {file}: {error}",
                    file=chat.source_path.name,
                    error=settled.error,
                    counts={"samples": len(window), "attempts": len(settled.attempts)},
                )
            else:
                for sample in window:
                    answer = written_answer(task, settled.result[sample.sample_id])
                    sample.item[field] = answer
                    answered.append(
                        (
                            chat.keys[sample.source_index],
                            f"{task}_distill",
                            answer,
                            settled.attempts[-1].model,
                        )
                    )
                unsaved += 1
                # Each write of an encrypted cache rewrites all of it, so answers are kept a few at a time.
                if unsaved >= batch_size:
                    cache.put_many(answered)
                    answered, unsaved = [], 0
            chat.unsettled -= 1
            if not chat.unsettled:
                save_file(chat, indent=indent)
            if on_window is not None:
                on_window(bool(settled.error))
    finally:
        cache.put_many(answered)


def process_task_file(
    source_path: Path,
    *,
    task: str,
    output_dir: Path,
    target_role: str,
    provider: str,
    model: str | None,
    effort: str | None,
    client: Any,
    cache: LLMCache,
    max_tokens: int | None,
    batch_size: int,
    limit_records: int | None,
    dry_run: bool,
    indent: int,
    max_samples_per_window: int = 8,
    max_content_chars: int = 400,
) -> FileStats:
    """One chat file, as run_task extracts many."""
    chat = plan_file(
        source_path,
        task=task,
        output_dir=output_dir,
        target_role=target_role,
        cache=cache,
        limit_records=limit_records,
        max_samples_per_window=max_samples_per_window,
        max_content_chars=max_content_chars,
    )
    if chat is None:
        return FileStats()
    if dry_run:
        preview(chat, task=task, target_role=target_role)
        return chat.stats()
    extract(
        [chat],
        task=task,
        client=client,
        cache=cache,
        target_role=target_role,
        provider=provider,
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        batch_size=batch_size,
        indent=indent,
    )
    return chat.stats()


def process_file(source_path: Path, **options: Any) -> FileStats:
    return process_task_file(source_path, task=TASK, **options)


def run_task(
    task: str,
    *,
    input_dir: Path,
    output_dir: Path,
    config_path: Path | None = None,
    confirmed: bool = False,
    dry_run: bool = False,
    on_progress: Callable[[int, int, int], None] | None = None,
    sessions: set[str] | None = None,
) -> FileStats:
    """Reads every session, or those of `sessions` alone. on_progress is told how many of the requests are done, of
    how many, and how many of them failed, before the first and after each. Raises when every request failed; some
    failing leave their samples out."""
    args = default_args()
    args.input_dir, args.output_dir = input_dir, output_dir
    if config_path is not None:
        args.config_path = config_path
    args.dry_run = dry_run
    secure_storage.configure(args.config_path)
    args = resolve_llm_args(args)
    request_model = args.model if args.llm_provider == "codex_exec" else None
    request_effort = args.effort if args.llm_provider == "codex_exec" else None
    source_files = list(iter_chat_files(args.input_dir))
    if args.limit_files is not None:
        source_files = source_files[: args.limit_files]

    if not source_files:
        raise FileNotFoundError(f"No chat JSON files found in {args.input_dir}")
    label = TASK_LABELS[task]
    if not confirmed and not confirm_distillation(args, task=label, file_count=len(source_files)):
        raise SystemExit("已取消蒸馏；未写入结果或调用模型。")

    cache = LLMCache()
    logger.info(
        "输入目录: {input_dir}  文件数: {counts[files]}",
        input_dir=args.input_dir,
        counts={"files": len(source_files)},
    )
    log(f"输出目录: {args.output_dir}")
    log(f"结果缓存: {cache.path}")
    log(f"写回字段: {TASK_OUTPUTS[task][1]}")
    logger.info(
        "provider={provider} model={model} effort={effort} batch_size={counts[batch_size]} "
        "max_samples_per_window={counts[max_samples_per_window]} max_content_chars={counts[max_content_chars]} "
        "dry_run={dry_run}",
        provider=args.llm_provider,
        model=request_model,
        effort=request_effort or args.reasoning_effort,
        dry_run=args.dry_run,
        counts={
            "batch_size": args.batch_size,
            "max_samples_per_window": args.max_samples_per_window,
            "max_content_chars": args.max_content_chars,
        },
    )

    chats = []
    for source_path in source_files:
        chat = plan_file(
            source_path,
            task=task,
            output_dir=args.output_dir,
            target_role=args.target_role,
            cache=cache,
            limit_records=args.limit_records,
            max_samples_per_window=args.max_samples_per_window,
            max_content_chars=args.max_content_chars,
            sessions=sessions,
        )
        if chat is not None:
            chats.append(chat)
            if args.dry_run:
                preview(chat, task=task, target_role=args.target_role)
    total = sum(len(chat.windows) for chat in chats)

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        client = build_client(args)
        done = failed = 0

        def on_window(window_failed: bool) -> None:
            nonlocal done, failed
            done += 1
            failed += window_failed
            if on_progress is not None:
                on_progress(done, total, failed)

        if on_progress is not None:
            on_progress(0, total, 0)
        try:
            extract(
                chats,
                task=task,
                client=client,
                cache=cache,
                target_role=args.target_role,
                provider=args.llm_provider,
                model=request_model,
                effort=request_effort,
                max_tokens=args.max_tokens,
                batch_size=args.batch_size,
                indent=args.indent,
                on_window=on_window,
            )
        finally:
            client.close()

    stats = (
        FileStats(*(sum(values) for values in zip(*(chat.stats() for chat in chats))))
        if chats
        else FileStats()
    )
    logger.info(
        "完成: cached={counts[cached]} pending={counts[pending]} windows={counts[windows]} failed={counts[failed]} "
        "llm_calls={counts[llm_calls]} dry_run={dry_run}",
        dry_run=args.dry_run,
        counts={
            "cached": stats.cached,
            "pending": stats.pending,
            "windows": stats.windows,
            "failed": stats.failed,
            "failed_windows": stats.failed_windows,
            "llm_calls": stats.calls,
        },
    )
    if stats.failed_windows and stats.failed_windows == stats.windows:
        raise RuntimeError(
            f"{label}抽取的 {stats.windows} 次请求全部失败。重新运行 build-profile 会再试这些请求，已有的回答从缓存读取：{cache.path}"
        )
    if stats.failed:
        logger.warning(
            "{label}抽取有 {counts[failed_windows]} 次请求失败，其中 {counts[failed]} 段对话没有抽取结果，下次构建会再试",
            label=label,
            counts={"failed_windows": stats.failed_windows, "failed": stats.failed},
        )
    return stats


def main(
    *,
    input_dir: Path,
    output_dir: Path,
    config_path: Path | None = None,
    confirmed: bool = False,
    dry_run: bool = False,
    on_progress: Callable[[int, int, int], None] | None = None,
    sessions: set[str] | None = None,
) -> FileStats:
    return run_task(
        TASK,
        input_dir=input_dir,
        output_dir=output_dir,
        config_path=config_path,
        confirmed=confirmed,
        dry_run=dry_run,
        on_progress=on_progress,
        sessions=sessions,
    )
