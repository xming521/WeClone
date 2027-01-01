"""Tokens the model calls of this process used, as the services report them, and their cost when the model has a
price. Every attempt counts, retries and failed validation included, since a service bills every answer it sends."""

import json
import math
import threading
from collections import deque
from datetime import datetime, timezone
from time import monotonic
from typing import Any, NamedTuple

from .model_prices import Price

TOTALS = (
    "requests",
    "unmetered",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost",
)
# A build stops once no request that ended in this many seconds got an answer. The API client retries a failing
# service for about four minutes per request (_common.OPENAI_API_MAX_RETRIES), so by then the failures have outlasted
# a passing outage.
FAILING_SECONDS = 300
# Or once this many rounds of its concurrency failed in a row. A service that refuses at once (balance, key) fails
# that many within seconds, long before the rule above sees it. A service rejecting what one chat says fails only
# that chat's windows, among others that pass.
FAILING_ROUNDS = 10
# HTTP statuses that fault the request itself, not the account or the service: content that is malformed or refused
# (400, 422), too large (413) or withheld for legal reasons (451). Providers refuse content they won't process with
# these, at once, so the refused windows of one chat can fail many times in a row before another request returns.
# They count toward neither rule. A service that refuses every request this way fails every window of the stage.
REQUEST_FAULTS = frozenset({400, 413, 422, 451})


# A budget needs a finite bound on the completion, including thinking tokens.
DEFAULT_BUDGET_OUTPUT = 8192
BUDGET_PARAMETERS = frozenset({"model", "messages", "max_tokens", "max_completion_tokens", "n"})


class CostLimitReached(RuntimeError):
    """The current build cannot pay for another request out of its remaining budget."""


class CostUnknown(CostLimitReached):
    """The model stopped reporting usage, so a budget cannot be enforced."""


class UsageLimitReached(RuntimeError):
    """The service refused a request because the account's usage limit is reached, as Codex does when the plan's
    quota is used up. Its message is the service's own words."""


class RequestsFailing(RuntimeError):
    """The model requests of a build keep failing, as when the account has no balance left or its key no longer works.
    The message is what the service said about the last failure, `status` its HTTP status, None for a failure without
    one (a timeout, a connection that failed, Codex)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Usage(NamedTuple):
    input_tokens: int  # cache hits included
    cached_tokens: int
    output_tokens: int  # thinking included
    reasoning_tokens: int


def _number(raw: dict, *paths: str) -> int | None:
    for path in paths:
        value: Any = raw
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def read_usage(raw: Any) -> Usage | None:
    """The usage of a chat completion, of DeepSeek's and Kimi's variants of it, or of a Codex turn. A service that
    reports no cache hits is taken to have had none."""
    if not isinstance(raw, dict):
        return None
    input_tokens = _number(raw, "prompt_tokens", "input_tokens")
    output_tokens = _number(raw, "completion_tokens", "output_tokens")
    if input_tokens is None or output_tokens is None:
        return None
    cached = _number(
        raw,
        "prompt_tokens_details.cached_tokens",
        "prompt_cache_hit_tokens",
        "cached_tokens",
        "cached_input_tokens",
        "input_tokens_details.cached_tokens",
    )
    reasoning = _number(
        raw,
        "completion_tokens_details.reasoning_tokens",
        "reasoning_output_tokens",
        "output_tokens_details.reasoning_tokens",
    )
    return Usage(input_tokens, cached or 0, output_tokens, reasoning or 0)


def empty() -> dict[str, Any]:
    return dict.fromkeys(TOTALS, 0) | {"cost": 0.0}


def subtract(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """What was used between two readings of the totals."""
    return {
        key: None if after[key] is None or before[key] is None else after[key] - before[key] for key in TOTALS
    }


class Meter:
    """`price` prices each attempt at the rates of the moment it ends. Without one, `totals` gives no cost. `limit` is
    what the service said when a request last met the account's usage limit.

    Once `watch` arms it for a build, it also tells when the requests keep failing: none that ended in the last
    FAILING_SECONDS got an answer and at least the build's concurrency failed, or FAILING_ROUNDS times its concurrency
    failed in a row. Failures of the request itself (REQUEST_FAULTS) don't count."""

    def __init__(self):
        self.lock = threading.Lock()
        self._available = threading.Condition(self.lock)
        self._ceiling: float | None = None
        self._reserved = 0.0
        self._budget_error: CostLimitReached | None = None
        self.price: Price | None = None
        self.limit: str | None = None
        self._totals = empty()
        self._workers: int | None = None
        self._forget()

    def _forget(self) -> None:
        self._answered_at: float | None = None
        self._failed_at: deque[float] = deque()  # since the last answer
        self._streak = 0
        self._failing: tuple[str, int | None] | None = None

    def watch(self, workers: int | None, cost_limit_usd: float | None = None) -> None:
        """Tells from now on when requests keep failing, for a build that keeps `workers` requests out at once; None
        stops telling."""
        with self.lock:
            if cost_limit_usd is not None and (
                not math.isfinite(cost_limit_usd) or cost_limit_usd <= 0 or not self.price
            ):
                raise ValueError("构建费用上限必须为正数，且模型须有可用单价。")
            self._ceiling = self._totals["cost"] + cost_limit_usd if cost_limit_usd is not None else None
            self._reserved = 0.0
            self._budget_error = None
            self._workers = workers
            self._forget()

    def reserve(self, params: dict, *, openai: bool = False) -> float:
        """Reserve one API attempt before dispatch, including retries. Wait if an in-flight request
        can still free enough money. Reserve uncached input at one token per UTF-8 byte with room
        for the chat template, and a bounded completion. The provider's billing remains authoritative."""
        if self._ceiling is None:
            return 0.0
        price = self.price
        extra = params.get("extra_body", {})
        if BUDGET_PARAMETERS.intersection(extra):
            with self._available:
                self._available.notify_all()
                self._budget_error = CostUnknown(
                    "启用费用上限时不能用 extra_body 覆盖模型、消息、回答长度或数量。"
                )
                raise self._budget_error
        output_bound = (
            params.pop("max_tokens", None) or params.get("max_completion_tokens") or DEFAULT_BUDGET_OUTPUT
        )
        params["max_completion_tokens" if openai else "max_tokens"] = output_bound
        input_bound = len(json.dumps(params, ensure_ascii=False).encode("utf-8")) + 128
        assert price is not None  # checked in watch()
        amount = max(
            price.cost(input_bound, cached, output_bound, off_peak=off)
            for off in (False, True)
            for cached in (0, input_bound)
        )
        with self._available:
            while True:
                if self._budget_error:
                    raise self._budget_error
                remaining = self._ceiling - self._totals["cost"]
                if amount > remaining + 1e-12:
                    self._budget_error = CostLimitReached("剩余预算不足以支付下一次请求，已停止构建。")
                    self._available.notify_all()
                    raise self._budget_error
                if amount + self._reserved <= remaining + 1e-12:
                    self._reserved += amount
                    return amount
                self._available.wait()

    def _release_locked(self, reserved: float) -> None:
        self._reserved = max(0.0, self._reserved - reserved)
        self._available.notify_all()

    def release(self, reserved: float) -> None:
        """Return a reservation for a request cancelled before dispatch, without recording usage."""
        with self._available:
            self._release_locked(reserved)

    def ended(self, failure: tuple[str, int | None] | None) -> None:
        """A request ended: answered, or failed with what the service said and its HTTP status. A request cancelled
        before it ended is not reported."""
        if failure is not None and failure[1] in REQUEST_FAULTS:
            return
        now = monotonic()
        with self.lock:
            if failure is None:
                self._answered_at = now
                self._failed_at.clear()
                self._streak = 0
                return
            self._streak += 1
            self._failed_at.append(now)
            while now - self._failed_at[0] > FAILING_SECONDS:
                self._failed_at.popleft()
            if self._workers is None or self._failing is not None:
                return
            quiet = self._answered_at is None or now - self._answered_at >= FAILING_SECONDS
            if (
                quiet and len(self._failed_at) >= self._workers
            ) or self._streak >= FAILING_ROUNDS * self._workers:
                self._failing = failure

    def failing(self) -> RuntimeError | None:
        with self.lock:
            if self._budget_error is not None:
                return self._budget_error
            failing = self._failing
        return None if failing is None else RequestsFailing(*failing)

    def stopped(self) -> RuntimeError | None:
        """Why the build sends no more requests: the account's usage limit, or requests that keep failing."""
        return UsageLimitReached(self.limit) if self.limit is not None else self.failing()

    def record(
        self, raw_usage: Any, at: datetime | None = None, *, reserved: float = 0.0, refused: bool = False
    ) -> None:
        usage = read_usage(raw_usage)
        with self._available:
            if self._ceiling is not None:
                self._release_locked(reserved)
                # A 4xx rejection can be retried without charging an answer. An interrupted
                # response or a timeout leaves the bill unknown.
                if (usage is None and not refused) or (
                    usage is not None
                    and (
                        min(usage) < 0
                        or usage.cached_tokens > usage.input_tokens
                        or usage.reasoning_tokens > usage.output_tokens
                        or not (usage.input_tokens or usage.output_tokens)
                    )
                ):
                    self._budget_error = CostUnknown("模型服务没有返回有效用量，无法核算费用，已停止构建。")
                    usage = None
            self._totals["requests"] += 1
            if usage is None:
                self._totals["unmetered"] += 1
                return
            for key, value in usage._asdict().items():
                self._totals[key] += value
            if self.price is not None:
                off_peak = self.price.off_peak_at(at or datetime.now(timezone.utc))
                self._totals["cost"] += self.price.cost(
                    usage.input_tokens, usage.cached_tokens, usage.output_tokens, off_peak=off_peak
                )
                # Spending exactly the limit can finish a build. Any next request must reserve again.
                if self._ceiling is not None and self._totals["cost"] > self._ceiling + 1e-12:
                    self._budget_error = CostLimitReached("已达到本次构建费用上限。")

    def totals(self) -> dict[str, Any]:
        with self.lock:
            totals = dict(self._totals)
        if self.price is None:
            totals["cost"] = None
        return totals


METER = Meter()
