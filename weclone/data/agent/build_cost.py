"""What a build will cost: its requests, counted from the chats without calling the model, and, once a probe of a
few real requests has measured what one request uses, its tokens, time and money.

A probe sends windows the build would send anyway, the same way, and caches their answers, so the build does not pay
for them again. Its result is kept per model service and request settings, next to the LLM cache."""

import json
import math
import random
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyjson5

from weclone.core.inference._common import CODEX_REQUEST_INTERVAL_SECONDS
from weclone.core.inference.model_prices import Price, lookup
from weclone.core.inference.usage import BUDGET_PARAMETERS, UsageLimitReached, read_usage
from weclone.data.agent import distill_profile
from weclone.data.agent.build_levels import Level, extracts_style, standard_sessions
from weclone.data.agent.distill_style import clone
from weclone.data.agent.distill_windows import (
    Window,
    check_window,
    group_samples,
    make_window_request,
    sample_cache_key,
    window_prompt,
)
from weclone.data.agent.llm_cache import LLMCache, cache_key
from weclone.utils.log import logger

TASKS = {"state": "distill_profile", "event": "distill_event"}
PROBE_WINDOWS = 5  # per task
PROBES_NAME = "usage_probes.json"
# Organize, hierarchy and summaries against extraction, measured on two builds of the same chats: their requests and
# prompt characters per extraction request and prompt character, the answer tokens of one of their requests, and its
# time per extraction request's. An update redoes about what its new extraction touches, so it scales by the
# extraction still to send; a build from scratch, by all of it. A small one asks more for its size, as every contact,
# domain and dimension takes requests of its own: LATER_SCRATCH, a factor and an exponent, runs through the 450
# requests those builds sent for 4,060 windows and the 145 a standard build of the same chats sent for 266.
LATER_REQUESTS = 0.11
LATER_SCRATCH = (14.0, 0.42)
LATER_CHARS = 0.24
LATER_ANSWER_TOKENS = 950
LATER_SECONDS = 2.0
# Steps of the later stages that each wait for every answer of the one before: domains, their tags, contacts,
# classifying, summarizing, merging, topics, portrait summaries.
LATER_STEPS = 8
# Student's t at 0.95 for 1 to 9 degrees of freedom: the mean of n probes ± t·sd/√n is a 90% interval.
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833)


def llm_settings(config_path: Path) -> SimpleNamespace:
    """The request settings extraction uses, with the endpoint of the API backend and the seconds Codex waits between
    two launches."""
    args = distill_profile.default_args()
    args.config_path = config_path
    args = distill_profile.resolve_llm_args(args)
    args.base_url = args.model_name = None
    args.launch_interval = 0.0
    config = pyjson5.loads(Path(config_path).read_text(encoding="utf-8"))
    if args.llm_provider == "api":
        endpoint = config.get("make_dataset_args") or {}
        args.base_url = str(endpoint.get("base_url") or "").strip().rstrip("/") or None
        args.model_name = str(endpoint.get("model_name") or "").strip() or None
    else:
        pacing = config.get("codex_exec_args") or {}
        args.launch_interval = float(pacing.get("request_interval_seconds", CODEX_REQUEST_INTERVAL_SECONDS))
    return args


def price_of(args: SimpleNamespace) -> Price | None:
    return lookup(args.base_url, args.model_name) if args.llm_provider == "api" else None


def can_limit(args: SimpleNamespace) -> bool:
    price = price_of(args)
    return bool(
        price
        and price.input > 0
        and price.output > 0
        and not BUDGET_PARAMETERS.intersection(args.extra_body or {})
    )


def validate_limit(args: SimpleNamespace, level: Level, cost_limit_usd: float | None) -> None:
    if cost_limit_usd is None:
        return
    if not math.isfinite(cost_limit_usd) or cost_limit_usd <= 0:
        raise ValueError("构建费用上限须为正数。")
    if level == "quick" or not can_limit(args):
        raise ValueError(
            "费用上限需要可用的 API 输入和输出单价，且 extra_body 不能覆盖模型、消息、回答长度或数量。"
        )


def settings_key(args: SimpleNamespace) -> str:
    """What a probe's usage depends on: the service, the model, how it is asked to think, and how much each request
    sends and may answer."""
    shape = (args.max_samples_per_window, args.max_content_chars, args.max_tokens)
    if args.llm_provider == "api":
        return cache_key(
            "api", args.base_url, args.model_name, args.reasoning_effort, args.extra_body, *shape
        )
    return cache_key("codex_exec", args.model, args.effort, *shape)


def probes_path() -> Path:
    return LLMCache().path.with_name(PROBES_NAME)


def saved_probe(args: SimpleNamespace) -> dict | None:
    try:
        probes = json.loads(probes_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    found = probes.get(settings_key(args)) if isinstance(probes, dict) else None
    if not isinstance(found, dict):
        return None
    if found.get("style_key") != clone.probe_key():
        found.pop("style", None)
    return found


def save_probe(args: SimpleNamespace, probe: dict) -> None:
    """Plaintext in either storage mode, like the build status: numbers and a time, never chat content."""
    path = probes_path()
    try:
        probes = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        probes = {}
    probes[settings_key(args)] = probe
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(probes, indent=2), encoding="utf-8")
    temporary.replace(path)


def chats_of_sources() -> list[list[dict]]:
    """Each contact's items as the build's snapshot of every source would write them, cut in memory."""
    from weclone.data import sources
    from weclone.data.agent import chat_snapshot

    contacts = chat_snapshot.contact_sessions(sources.list_sources())
    ids = chat_snapshot.contact_ids(contacts, preview=True)
    return [
        chat_snapshot.session_items(key, kept, chat_with, ids[key])
        for key, (chat_with, kept, _) in contacts.items()
    ]


def chats_of_snapshot(people_dir: Path) -> list[list[dict]]:
    return [
        distill_profile.chat_items(distill_profile.load_json(path))
        for path in distill_profile.iter_chat_files(people_dir)
    ]


def from_scratch(reorganize: bool) -> bool:
    """Whether a build organizes from scratch: asked to, or with no previous version to update."""
    from weclone.data.agent.profile_pipeline import shown_run

    return reorganize or shown_run() is None


def later_count(windows: int, whole: bool) -> int:
    """The requests of the stages after the extraction of `windows`, of a build from scratch when `whole`."""
    factor, exponent = LATER_SCRATCH if whole else (LATER_REQUESTS, 1.0)
    return round(factor * windows**exponent) if windows else 0


def count(
    chats: list[list[dict]],
    args: SimpleNamespace,
    purpose: str,
    whole: bool = False,
    level: Level = "full",
) -> tuple[dict, dict[str, list[list]]]:
    """The requests of each stage, and the extraction windows still to send, by task, of a standard or a full build.
    Windows answered already are not requests. The later stages scale by the windows still to send, or by all of them
    when `whole`, for a build that organizes from scratch."""
    if level == "quick":
        return dict.fromkeys((*TASKS.values(), "later", "later_chars", "style"), 0), {}
    cache = LLMCache()
    read = standard_sessions(chats) if level == "standard" else None
    plan: dict[str, Any] = {}
    pending: dict[str, list[list]] = {}
    later_requests = later_chars = 0
    for task, stage in TASKS.items():
        pending[task] = []
        for items in chats:
            _, since = distill_profile.current_state_time_window(items)
            found = distill_profile.plan_samples(
                items if read is None else [item for item in items if item["id"] in read],
                since,
                task=task,
                target_role=args.target_role,
                cache=cache,
                max_samples_per_window=args.max_samples_per_window,
                max_content_chars=args.max_content_chars,
            )
            pending[task] += found.windows
            scaled = (
                group_samples(
                    found.samples,
                    max_samples=args.max_samples_per_window,
                    max_content_chars=args.max_content_chars,
                )
                if whole
                else found.windows
            )
            later_requests += len(scaled)
            later_chars += sum(len(window_prompt(w, task=task, target_role=args.target_role)) for w in scaled)
        plan[stage] = len(pending[task])
    plan["later"] = later_count(later_requests, whole)
    plan["later_chars"] = round(later_chars * LATER_CHARS)
    if extracts_style(purpose, level):
        pending["style"] = clone.pending_batches(chats, level)
    plan["style"] = len(pending.get("style", []))
    return plan, pending


def _interval(values: list[float]) -> tuple[float, float]:
    """The mean and the half width of its 90% interval, relative to the mean."""
    mean = statistics.fmean(values)
    if len(values) < 2 or mean <= 0:
        return mean, 0.0
    return mean, T95[min(len(values), 10) - 2] * statistics.stdev(values) / math.sqrt(len(values)) / mean


def off_peak_share(price: Price, start: datetime, seconds: float) -> float:
    """The share of a build's time from `start` on that falls in the price's off-peak hours."""
    if price.off_peak is None:
        return 0.0
    duration = timedelta(seconds=seconds)
    if duration <= timedelta(0):
        return float(price.off_peak_at(start))
    current = start.astimezone(timezone.utc)
    end = current + duration
    off_peak = timedelta(0)
    while current < end:
        next_minute = current.replace(second=0, microsecond=0) + timedelta(minutes=1)
        segment_end = min(next_minute, end)
        if price.off_peak_at(current):
            off_peak += segment_end - current
        current = segment_end
    return off_peak / duration


def describe(plan: dict, probe: dict | None, args: SimpleNamespace, start: datetime | None = None) -> dict:
    """`probe_requests` is how many requests a probe would send now: none when every extraction window has an
    answer. The cost is for a build that starts at `start`, now unless given, at the price of each period its time
    falls in."""
    extraction = plan["distill_profile"] + plan["distill_event"]
    style = plan["style"]
    memory_probe = (probe or {}).get("windows") or []
    style_probe = (probe or {}).get("style") or []
    need_style = style and not style_probe
    need_memory = extraction and not memory_probe
    result: dict[str, Any] = {
        "backend": args.llm_provider,
        "can_limit": can_limit(args),
        "requests": extraction + style + plan["later"],
        "probe_requests": sum(min(PROBE_WINDOWS, plan[stage]) for stage in TASKS.values())
        + min(PROBE_WINDOWS, style),
        "plan": {key: plan[key] for key in ("distill_profile", "distill_event", "later", "style")},
        "probe": None,
        "unmetered": False,
        "input_tokens": None,
        "output_tokens": None,
        "cost": None,
        "seconds": None,
    }
    # An assistant trial cannot price a clone's pending style work.
    if need_memory or need_style:
        return result
    windows = memory_probe + (style_probe if style or not memory_probe else [])
    if not windows:
        return result
    seconds, rel_seconds = _interval([w["seconds"] for w in memory_probe or windows])
    style_seconds, style_rel = _interval([w["seconds"] for w in style_probe or windows])

    def wall(direction: int) -> float:
        per_request = seconds * max(0, 1 + direction * rel_seconds)
        per_style = style_seconds * max(0, 1 + direction * style_rel)
        each = [(plan[stage], 1, per_request) for stage in ("distill_profile", "distill_event")]
        each.extend([(style, 1, per_style), (plan["later"], LATER_STEPS, per_request * LATER_SECONDS)])
        return sum(
            n * max(s / max(1, args.batch_size), args.launch_interval) + min(n, steps) * s
            for n, steps, s in each
        )

    result["seconds"] = {"low": round(wall(-1)), "high": round(wall(1))}

    def averages(rows):
        return {
            key: statistics.fmean(w[key] for w in rows) if rows else 0.0
            for key in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "seconds")
        }

    memory = [w for w in memory_probe if w["metered"]]
    styled = [w for w in style_probe if w["metered"]]
    result["probe"] = {"requests": len(windows), "at": probe["at"], **averages(windows)}
    if (style and not styled) or (extraction and not memory) or not (memory or styled):
        result["unmetered"] = True
        return result
    if plan["later"] and not memory:
        # An all-cached extraction may still have organization work. No style surrogate for its price.
        return result
    means, style_means = averages(memory), averages(styled)
    chars = sum(w["chars"] for w in memory)
    later_input = plan["later_chars"] * (sum(w["input_tokens"] for w in memory) / chars if chars else 0.0)
    later_output = plan["later"] * (means["reasoning_tokens"] + LATER_ANSWER_TOKENS)
    result["input_tokens"] = round(
        extraction * means["input_tokens"] + style * style_means["input_tokens"] + later_input
    )
    result["output_tokens"] = round(
        extraction * means["output_tokens"] + style * style_means["output_tokens"] + later_output
    )
    price = price_of(args)
    if price is None:
        return result

    def total(share: float) -> tuple[float, float, float, float]:
        def cost(i, c, o):
            return (1 - share) * price.cost(i, c, o) + share * price.cost(i, c, o, off_peak=True)

        def unit(rows):
            return (
                _interval([cost(w["input_tokens"], w["cached_tokens"], w["output_tokens"]) for w in rows])
                if rows
                else (0.0, 0.0)
            )

        mean, rel = unit(memory)
        rate, err = unit(styled)
        base = extraction * mean + cost(round(later_input), 0, round(later_output))
        amount = base + style * rate
        uncertainty = (base * rel + style * rate * err) / amount if amount else 0.0
        return amount / max(1, result["requests"]), uncertainty, amount, rate

    start = start or datetime.now(timezone.utc)
    # A longer or a shorter build reaches into other periods, so each end of the range takes the period mix that
    # moves it furthest.
    ends = [total(off_peak_share(price, start, result["seconds"][end])) for end in ("low", "high")]
    low, high = min(ends, key=lambda end: end[2]), max(ends, key=lambda end: end[2])
    full_peak, full_off = total(0.0)[2], total(1.0)[2]
    if style:
        result["style_unit_cost"] = total(off_peak_share(price, start, wall(0)))[3]
    result["cost"] = {
        "low": low[2] * max(0.0, 1 - low[1]),
        "high": high[2] * (1 + high[1]),
        "per_request": {"low": low[0] * max(0.0, 1 - low[1]), "high": high[0] * (1 + high[1])},
        "off_peak_share": off_peak_share(price, start, wall(0)) if price.off_peak is not None else None,
        "off_peak_saving": 1 - full_off / full_peak if price.off_peak is not None and full_peak else None,
        "source": price.source,
        "vendor": price.vendor,
        "prices_date": price.date,
    }
    return result


def _describe_levels(
    chats: list[list[dict]], args: SimpleNamespace, purpose: str, whole: bool, probe: dict | None
) -> dict[Level, dict]:
    levels: tuple[Level, ...] = ("standard", "full") if purpose == "clone" else ("full",)
    return {level: describe(count(chats, args, purpose, whole, level)[0], probe, args) for level in levels}


def estimate(config_path: Path, purpose: str, reorganize: bool = False) -> dict[Level, dict]:
    """The estimates of a build of every source, before its snapshot exists: one for each level that asks the
    model."""
    args = llm_settings(config_path)
    return _describe_levels(chats_of_sources(), args, purpose, from_scratch(reorganize), saved_probe(args))


def _window(task: str, request, outcome) -> dict:
    """What one probed window used, attempts that were sent again included, by the client's retries too."""
    usages = [
        read_usage(usage)
        for response in outcome.attempts
        for usage in response.metadata.get("attempt_usages", [response.metadata.get("usage")])
    ]
    found = [usage for usage in usages if usage is not None]
    return {
        "task": task,
        "chars": len(request.messages[0]["content"]),
        "metered": bool(found),
        "input_tokens": sum(u.input_tokens for u in found),
        "cached_tokens": sum(u.cached_tokens for u in found),
        "output_tokens": sum(u.output_tokens for u in found),
        "reasoning_tokens": sum(u.reasoning_tokens for u in found),
        "seconds": sum(response.elapsed_s or 0.0 for response in outcome.attempts),
    }


def probe(
    config_path: Path, purpose: str, reorganize: bool = False, level: Level = "full"
) -> dict[Level, dict]:
    """Sends PROBE_WINDOWS random windows of each task that have no answer yet, as the build of `level` sends them,
    and returns the estimates with what they used. Raises RuntimeError when no window got an answer."""
    from weclone.core.inference.llm_client import RetryPolicy, generate_each

    if level == "quick":
        return {}
    args = llm_settings(config_path)
    chats, whole = chats_of_sources(), from_scratch(reorganize)
    _, pending = count(chats, args, purpose, whole, level)
    chosen = {
        task: random.sample(windows, min(PROBE_WINDOWS, len(windows))) for task, windows in pending.items()
    }
    if not any(chosen.values()):
        return _describe_levels(chats, args, purpose, whole, saved_probe(args))
    codex = args.llm_provider == "codex_exec"
    jobs = []
    for task, windows in chosen.items():
        for window in windows:
            if task == "style":
                request = clone.request(window, args)
                jobs.append((Window(task, window, request), request))
                continue
            request = make_window_request(
                window,
                task=task,
                source_path=Path("probe"),
                target_role=args.target_role,
                provider=args.llm_provider,
                model=args.model if codex else None,
                effort=args.effort if codex else None,
                max_tokens=args.max_tokens,
            )
            jobs.append((Window(task, window, request), request))
    # A service that keeps failing says so now rather than after the build's long retries.
    client = distill_profile.build_client(args, retry_policy=RetryPolicy(max_retries=2))

    def check(job, response):
        return clone.check(job.samples, response) if job.task == "style" else check_window(job, response)

    outcomes, stopped = [], None
    try:
        outcomes.extend(generate_each(client, jobs, check))
    except UsageLimitReached as exc:
        # The answers got before the limit are kept below.
        stopped = exc
    finally:
        client.close()

    windows, answered, errors = [], [], []
    for outcome in outcomes:
        task, samples, request = outcome.job
        measured = _window(task, request, outcome)
        if outcome.error:
            errors.append(outcome.error)
            if not measured["metered"]:
                continue
        elif task == "style":
            answered.extend(clone.cache_rows(outcome))
        else:
            for sample in samples:
                answer = distill_profile.written_answer(task, outcome.result[sample.sample_id])
                answered.append(
                    (
                        sample_cache_key(sample, task=task, target_role=args.target_role),
                        f"{task}_distill",
                        answer,
                        outcome.attempts[-1].model,
                    )
                )
        windows.append(measured)
    LLMCache().put_many(answered)
    if stopped is not None:
        raise stopped
    if chosen.get("style") and not any(o.job.task == "style" and not o.error for o in outcomes):
        raise RuntimeError("语言风格试算没有得到有效回答，请检查模型设置。")
    if not windows:
        raise RuntimeError(errors[0] if errors else "试算没有得到回答")
    logger.info(
        "Usage probe: {counts[windows]} windows, {counts[failed]} failed",
        counts={"windows": len(windows), "failed": len(errors)},
    )
    result = saved_probe(args) or {}
    result["at"] = datetime.now(timezone.utc).isoformat()
    for key, tasks in (("windows", TASKS), ("style", {"style"})):
        measured = [w for w in windows if w["task"] in tasks]
        if measured:
            result[key] = measured
            if key == "style":
                result["style_key"] = clone.probe_key()
        elif any(chosen.get(task) for task in tasks):
            raise RuntimeError(errors[0] if errors else "试算没有得到回答")
    save_probe(args, result)
    # Counted again, as the answered windows are cached now.
    return _describe_levels(chats, args, purpose, whole, result)
