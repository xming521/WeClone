import contextvars
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Queue
from threading import Condition, Event, Lock, Thread
from typing import Any, Callable, Iterable, Iterator, Literal, Protocol

import httpx
import pyjson5
from openai import APITimeoutError, BadRequestError, DefaultHttpxClient, OpenAI
from pydantic import BaseModel

from weclone.utils.secure_storage import is_encrypted_mode, runtime_directory

from ._common import (
    API_TIMEOUT_SECONDS,
    CODEX_REQUEST_INTERVAL_SECONDS,
    OPENAI_API_BACKOFF_FACTOR,
    OPENAI_API_BASE_DELAY,
    OPENAI_API_JITTER,
    OPENAI_API_MAX_DELAY,
    OPENAI_API_MAX_RETRIES,
    calculate_retry_delay,
    is_loopback,
    logger,
    openrouter_proxy_url,
    project_root,
)
from .audit import LLMAuditCall, LLMAuditLogger
from .usage import METER, RequestsFailing, UsageLimitReached

ProviderName = Literal["codex_exec", "api"]
Message = dict[str, Any]
ParsedJson = dict[str, Any] | list[Any]
RUNTIME_ROOT = project_root()
CODEX_EXEC_RUN_DIR = Path(
    os.environ.get("CODEX_EXEC_RUN_DIR", RUNTIME_ROOT / "logs" / "codex_exec")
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


def _toml_value(value: Any) -> str:
    """A TOML value on one line, as `codex -c` and an inline config line take it."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))} = {_toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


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


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = OPENAI_API_MAX_RETRIES
    base_delay: float = OPENAI_API_BASE_DELAY
    max_delay: float = OPENAI_API_MAX_DELAY
    backoff_factor: float = OPENAI_API_BACKOFF_FACTOR
    jitter: bool = OPENAI_API_JITTER
    retry_statuses: tuple[int, ...] | None = None
    retry_exceptions: tuple[type[Exception], ...] = (Exception,)

    def accepts(self, exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        if status is not None:
            if self.retry_statuses is not None:
                return status in self.retry_statuses
            # The statuses the OpenAI SDK retries; any other 4xx (key, balance, model name, parameters) repeats.
            return status in (408, 409, 429) or status >= 500
        # A request that timed out waiting for its answer reached the provider, which bills it all the same,
        # and sent again it mostly times out again.
        if isinstance(exc.__cause__ if isinstance(exc, APITimeoutError) else exc, httpx.ReadTimeout):
            return False
        return isinstance(exc, self.retry_exceptions)

    def delay(self, attempt: int) -> float:
        return calculate_retry_delay(
            attempt, self.base_delay, self.max_delay, self.backoff_factor, self.jitter
        )


@dataclass
class LLMRequest:
    messages: list[Message]
    model: str | None = None
    provider: ProviderName | str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = 1024
    timeout: float | None = None
    stream: bool = False
    json_mode: bool = False
    json_schema: dict[str, Any] | None = None
    response_model: type[BaseModel] | None = None
    retry_policy: RetryPolicy | None = None
    extra_body: dict[str, Any] | None = None
    effort: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Function tools in the OpenAI format, and the tool_choice that goes with them (API backend only).
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | None = None

    @classmethod
    def from_prompt(cls, prompt: str, **kwargs: Any) -> "LLMRequest":
        return cls(messages=[{"role": "user", "content": prompt}], **kwargs)


@dataclass
class LLMResponse:
    ok: bool
    text: str | None = None
    error: str | None = None
    parsed_json: ParsedJson | None = None
    raw: Any = None
    provider: str = ""
    model: str = ""
    elapsed_s: float | None = None
    cost_usd: float | None = None
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    parsed_model: BaseModel | None = None
    # The tools the model called, as {"id", "name", "arguments"} with the arguments as the JSON text it wrote, and
    # its whole message, to be sent back as it is within the same tool loop (DeepSeek wants its reasoning back).
    tool_calls: list[dict[str, Any]] | None = None
    message: dict[str, Any] | None = None


PromptLike = LLMRequest | str | list[Message]
# Finish reasons of an answer that stopped before the model was done with it.
INCOMPLETE = frozenset({"length", "max_tokens", "content_filter"})


class LLMClient(Protocol):
    provider: str
    max_workers: int

    @property
    def stopped(self) -> RuntimeError | None: ...

    def chat(self, prompt: PromptLike, **kwargs: Any) -> LLMResponse: ...

    def chat_batch(self, prompts: Iterable[PromptLike], **kwargs: Any) -> list[LLMResponse]: ...

    def generate(self, request: LLMRequest) -> LLMResponse: ...

    def chat_async(self, prompt: PromptLike, **kwargs: Any) -> Future[LLMResponse]: ...

    def generate_batch(
        self, requests: Iterable[LLMRequest], *, callback: Callable[[int, LLMResponse], None] | None = None
    ) -> list[LLMResponse]: ...

    def close(self, wait: bool = True, cancel_futures: bool = False) -> None: ...


def messages_to_prompt(messages: list[Message]) -> str:
    for message in messages:
        if not isinstance(message.get("content", ""), str):
            raise ValueError(
                "codex_exec accepts text messages only; use the API backend for multimodal input"
            )
    if len(messages) == 1 and messages[0].get("role") == "user":
        return messages[0].get("content", "")

    rendered = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        rendered.append(f"{role.upper()}:\n{content}")
    return "\n\n".join(rendered)


def _response_audit_payload(response: LLMResponse) -> dict[str, Any]:
    return {
        "ok": response.ok,
        "text": response.text,
        "error": response.error,
        "parsed_json": response.parsed_json,
        "parsed_model": response.parsed_model,
        "provider": response.provider,
        "model": response.model,
        "elapsed_s": response.elapsed_s,
        "cost_usd": response.cost_usd,
        "finish_reason": response.finish_reason,
        "metadata": response.metadata,
    }


def _finish_audit(call: LLMAuditCall, response: LLMResponse) -> LLMResponse:
    call.finish(_response_audit_payload(response))
    return response


def _provider_request_id(raw: Any) -> str | None:
    value = getattr(raw, "_request_id", None)
    return str(value) if value else None


def _api_response_metadata(raw: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {"http_status": 200}
    usage = getattr(raw, "usage", None)
    if usage is not None:
        metadata["usage"] = usage.model_dump(mode="json") if hasattr(usage, "model_dump") else usage
    choices = getattr(raw, "choices", None)
    if choices:
        message = choices[0].message
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
        if reasoning:
            metadata["reasoning"] = reasoning if isinstance(reasoning, str) else str(reasoning)
    return metadata


def make_request(prompt: PromptLike, **kwargs: Any) -> LLMRequest:
    overrides = kwargs
    if isinstance(prompt, LLMRequest):
        return replace(prompt, **overrides) if overrides else prompt
    if isinstance(prompt, str):
        return LLMRequest.from_prompt(prompt, **overrides)
    return LLMRequest(messages=prompt, **overrides)


def parse_json_from_text(text: str | None) -> ParsedJson:
    if text is None:
        raise ValueError("empty response")
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    start_obj = stripped.find("{")
    start_arr = stripped.find("[")
    starts = [pos for pos in (start_obj, start_arr) if pos >= 0]
    if not starts:
        raise ValueError("no JSON object or array in response")
    start = min(starts)
    opening = stripped[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(stripped)):
        char = stripped[idx]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return json.loads(stripped[start : idx + 1])
    raise ValueError("unbalanced JSON in response")


def _schema_integers(value: Any, schema: dict[str, Any]) -> Any:
    """`value` with the integer strings turned into integers where `schema` asks for an integer. An endpoint that only
    guarantees valid JSON (json_object) does not hold the model to the schema's types, and models quote ids."""
    kind = schema.get("type")
    if kind == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        return {k: _schema_integers(v, properties[k]) if k in properties else v for k, v in value.items()}
    if kind == "array" and isinstance(value, list) and "items" in schema:
        return [_schema_integers(v, schema["items"]) for v in value]
    if kind == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value)
    return value


def _maybe_parse_response_json(request: LLMRequest, text: str | None) -> ParsedJson | None:
    if request.json_mode or request.json_schema or request.response_model:
        parsed = parse_json_from_text(text)
        return _schema_integers(parsed, request.json_schema) if request.json_schema else parsed
    return None


def _classify_error(text: str) -> str:
    lowered = (text or "").lower().replace("_", " ").replace("-", " ")
    if any(
        key in lowered
        for key in (
            "overload",
            "rate limit",
            "rate_limit",
            "too many requests",
            "high demand",
            "server busy",
            "容量不足",
        )
    ) or re.search(
        r"\b(?:429|503)\b|"
        r"\b(?:insufficient|not enough|at|exceeded|exhausted)\s+(?:model\s+|server\s+)?capacity\b|"
        r"\bcapacity[ _-]*(?:exceeded|exhausted|unavailable|limit)",
        lowered,
    ):
        return "overload/rate_limit"
    if any(key in lowered for key in ("usage limit", "quota", "exceeded", "out of credit", "insufficient")):
        return "quota"
    if any(key in lowered for key in ("auth", "unauthorized", "401", "login")):
        return "auth"
    return "other"


def _usage_limit(stdout: str, stderr: str) -> str | None:
    """What Codex said when it refused for the account's usage limit, from its error events or stderr."""
    messages = stderr.splitlines()
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        for part in (event, event.get("error"), event.get("item")):
            if isinstance(part, dict) and isinstance(part.get("message"), str):
                messages.append(part["message"])
    return next(
        (m.strip()[:500] for m in messages if re.search(r"usage[\s_-]*limit", m, re.IGNORECASE)), None
    )


def _codex_error_text(stdout: str, stderr: str) -> str:
    errors = [stderr]
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item", {})
        if event.get("type") in {"error", "turn.failed"} or (
            isinstance(item, dict) and item.get("type") == "error"
        ):
            errors.append(line)
    return "\n".join(errors)


# The response formats a request with a schema can ask for: the schema itself, or only valid JSON.
STRUCTURED_OUTPUTS = ("json_schema", "json_object")


class BaseBatchMixin:
    provider: str
    model: str | None

    def _init_runtime(self, max_workers: int, audit_logger: LLMAuditLogger | None) -> None:
        self.max_workers = max_workers
        self.audit_logger = audit_logger or LLMAuditLogger()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._stop_event = Event()
        self._resources_closed = Event()
        self._condition = Condition()
        self._active_calls = 0
        self._closed = False
        # Set when the service refused for the account's usage limit. No request is sent after it, and a batch raises it.
        self.limit: UsageLimitReached | None = None

    @property
    def stopped(self) -> RuntimeError | None:
        """Why this client sends no more requests: the account's usage limit, or the requests of a build that keep
        failing (usage.Meter.watch)."""
        if self.limit is not None:
            return UsageLimitReached(str(self.limit))
        return METER.failing()

    def chat(self, prompt: PromptLike, **kwargs: Any) -> LLMResponse:
        return self.generate(make_request(prompt, **kwargs))

    def chat_async(self, prompt: PromptLike, **kwargs: Any) -> Future[LLMResponse]:
        request = make_request(prompt, **kwargs)
        with self._condition:
            if self._closed:
                future: Future[LLMResponse] = Future()
                future.set_result(self.generate(request))
                return future
            future = self._executor.submit(self.generate, request)

        def audit_cancelled(done: Future[LLMResponse]) -> None:
            if done.cancelled():
                self._cancelled_response(request)

        future.add_done_callback(audit_cancelled)
        return future

    def chat_batch(
        self,
        prompts: Iterable[PromptLike],
        *,
        callback: Callable[[int, LLMResponse], None] | None = None,
        **kwargs: Any,
    ) -> list[LLMResponse]:
        return self.generate_batch((make_request(prompt, **kwargs) for prompt in prompts), callback=callback)

    def generate_batch(
        self, requests: Iterable[LLMRequest], *, callback: Callable[[int, LLMResponse], None] | None = None
    ) -> list[LLMResponse]:
        self._raise_stopped()
        request_list = list(requests)
        results: list[LLMResponse | None] = [None] * len(request_list)
        futures = {self.chat_async(request): i for i, request in enumerate(request_list)}
        completed: Queue[Future[LLMResponse]] = Queue()
        for future in futures:
            future.add_done_callback(completed.put)
        try:
            for _ in futures:
                future = completed.get()
                i = futures[future]
                try:
                    result = future.result()
                except CancelledError:
                    result = self._error_response(
                        request_list[i], CancelledError("request cancelled before execution")
                    )
                results[i] = result
                if callback is not None:
                    callback(i, result)
        except KeyboardInterrupt:
            self.close(wait=False, cancel_futures=True)
            raise
        # A batch that met the usage limit returns the answers it got, so they are kept; the next batch raises.
        return [result for result in results if result is not None]

    def _raise_stopped(self) -> None:
        stopped = self.stopped
        if stopped is not None:
            raise stopped

    def _error_response(self, request: LLMRequest, exc: Exception) -> LLMResponse:
        metadata: dict[str, Any] = {**getattr(exc, "partial_metadata", {}), "error_type": type(exc).__name__}
        status = getattr(exc, "status_code", None)
        if status is not None:
            metadata["http_status"] = status
        return LLMResponse(
            ok=False,
            text=getattr(exc, "partial_text", None),
            error=type(exc).__name__ if is_encrypted_mode() else f"{type(exc).__name__}: {exc}",
            provider=self.provider,
            model=request.model or self.model or "",
            metadata=metadata,
        )

    def _cancelled_response(self, request: LLMRequest, reason: Exception | None = None) -> LLMResponse:
        with self.audit_logger.start_call(
            request=request, provider=self.provider, model=request.model or self.model or ""
        ) as call:
            return _finish_audit(
                call, self._error_response(request, reason or CancelledError("client is closed"))
            )

    def generate(self, request: LLMRequest) -> LLMResponse:
        with self._condition:
            if self._stop_event.is_set():
                return self._cancelled_response(request)
            stopped = METER.failing()
            if stopped is not None:
                return self._cancelled_response(request, stopped)
            self._active_calls += 1
        started = time.monotonic()
        try:
            with self.audit_logger.start_call(
                request=request,
                provider=self.provider,
                model=request.model or self.model or "",
                backend=self._backend_metadata(),
            ) as call:
                try:
                    result = self._generate(request, call)
                    METER.ended(
                        None if result.ok else (result.error or "", result.metadata.get("http_status"))
                    )
                    if result.ok and (request.json_mode or request.json_schema or request.response_model):
                        try:
                            if result.finish_reason in INCOMPLETE:
                                raise ValueError(
                                    f"incomplete structured response: finish_reason={result.finish_reason}"
                                )
                            result.parsed_json = _maybe_parse_response_json(request, result.text)
                            if request.response_model is not None:
                                result.parsed_model = request.response_model.model_validate(
                                    result.parsed_json
                                )
                        except Exception as exc:
                            result.ok = False
                            result.error = f"json validation failed: {type(exc).__name__}"
                            result.metadata["error_type"] = type(exc).__name__
                except Exception as exc:
                    result = self._error_response(request, exc)
                    # A request stopped before the service answered says nothing about the service.
                    if not isinstance(exc, (CancelledError, UsageLimitReached, RequestsFailing)):
                        METER.ended((result.error or "", result.metadata.get("http_status")))
                result.elapsed_s = round(time.monotonic() - started, 3)
                return _finish_audit(call, result)
        except KeyboardInterrupt:
            self.close(wait=False, cancel_futures=True)
            raise
        finally:
            with self._condition:
                self._active_calls -= 1
                self._condition.notify_all()

    def _backend_metadata(self) -> dict[str, Any]:
        raise NotImplementedError

    def _generate(self, request: LLMRequest, call: LLMAuditCall) -> LLMResponse:
        raise NotImplementedError

    def _close_resources(self) -> None:
        pass

    def close(self, wait: bool = True, cancel_futures: bool = False) -> None:
        with self._condition:
            already_closed = self._closed
            self._closed = True
            self._stop_event.set()
            self._condition.notify_all()
        if already_closed:
            if wait:
                self._resources_closed.wait()
            return
        self._executor.shutdown(wait=False, cancel_futures=cancel_futures)

        def finish() -> None:
            with self._condition:
                self._condition.wait_for(lambda: self._active_calls == 0)
            try:
                self._executor.shutdown(wait=True)
                self._close_resources()
            finally:
                self._resources_closed.set()

        if wait:
            finish()
        else:
            Thread(target=finish, name="llm-client-close", daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        interrupted = exc_type is not None and issubclass(exc_type, KeyboardInterrupt)
        self.close(wait=not interrupted, cancel_futures=interrupted)


class OpenAICompatibleClient(BaseBatchMixin):
    provider = "api"

    def __init__(
        self,
        api_key: str,
        base_url: str | None,
        model: str | None = None,
        max_workers: int = 10,
        timeout: float = API_TIMEOUT_SECONDS,
        audit_logger: LLMAuditLogger | None = None,
        retry_policy: RetryPolicy | None = None,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
        structured_output: str | None = None,
    ):
        """`reasoning_effort` and `extra_body` go with every request; a request's own values take precedence.
        `structured_output` is the response format a request with a schema asks for, json_schema when unset."""
        if structured_output not in (None, *STRUCTURED_OUTPUTS):
            raise ValueError(f"structured_output must be one of {', '.join(STRUCTURED_OUTPUTS)}")
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.retry_policy = retry_policy or RetryPolicy()
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})
        self.structured_output = structured_output
        proxy_url = openrouter_proxy_url(base_url or "")
        if proxy_url:
            self.http_client = httpx.Client(proxy=proxy_url, timeout=timeout)
        elif is_loopback(base_url or ""):
            # A proxy the environment names cannot reach a service on this machine.
            self.http_client = DefaultHttpxClient(trust_env=False, timeout=timeout)
        else:
            self.http_client = None
        self.client = OpenAI(
            api_key=api_key, base_url=base_url, max_retries=0, timeout=timeout, http_client=self.http_client
        )
        self._init_runtime(max_workers, audit_logger)

    def _backend_metadata(self) -> dict[str, Any]:
        return {"base_url": self.base_url}

    def _read_response(self, raw: Any, request: LLMRequest, model: str) -> LLMResponse:
        if not request.stream:
            choice = raw.choices[0]
            text = choice.message.content
            calls = [
                {"id": call.id, "name": call.function.name, "arguments": call.function.arguments or ""}
                for call in (getattr(choice.message, "tool_calls", None) or [])
            ] or None
            ok = bool((text or "").strip()) or calls is not None
            return LLMResponse(
                ok=ok,
                text=text,
                raw=raw,
                provider=self.provider,
                model=getattr(raw, "model", None) or model,
                finish_reason=choice.finish_reason,
                metadata=_api_response_metadata(raw),
                error=None if ok else "empty response",
                tool_calls=calls,
                message=choice.message.model_dump(mode="json", exclude_none=True) if calls else None,
            )
        texts: list[str] = []
        reasoning: list[str] = []
        metadata: dict[str, Any] = {"http_status": 200}
        finish_reason = None
        try:
            for chunk in raw:
                if self._stop_event.is_set():
                    raise CancelledError("stream interrupted")
                if getattr(chunk, "usage", None) is not None:
                    metadata["usage"] = chunk.usage.model_dump(mode="json")
                for choice in chunk.choices:
                    if choice.index != 0:
                        continue
                    delta = choice.delta
                    if delta.content:
                        texts.append(delta.content)
                    detail = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    if detail:
                        reasoning.append(str(detail))
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
        except Exception as exc:
            exc.partial_text = "".join(texts)
            exc.partial_metadata = metadata
            raise
        finally:
            raw.close()
        text = "".join(texts)
        if reasoning:
            metadata["reasoning"] = "".join(reasoning)
        return LLMResponse(
            ok=bool(text.strip()),
            text=text,
            provider=self.provider,
            model=model,
            error=None if text.strip() else "empty response",
            finish_reason=finish_reason,
            metadata=metadata,
        )

    def _generate(self, request: LLMRequest, call: LLMAuditCall) -> LLMResponse:
        model = request.model or self.model
        if not model:
            raise ValueError("model is required for api backend")
        params: dict[str, Any] = {"model": model, "messages": request.messages, "stream": request.stream}
        for key in ("temperature", "top_p", "max_tokens", "timeout"):
            value = getattr(request, key)
            if value is not None:
                params[key] = value
        effort = request.effort or self.reasoning_effort
        if effort:
            params["reasoning_effort"] = effort
        extra_body = {**self.extra_body, **(request.extra_body or {})}
        if extra_body:
            params["extra_body"] = extra_body
        if request.stream:
            params["stream_options"] = {"include_usage": True}
        if request.tools:
            params["tools"] = request.tools
            if request.tool_choice:
                params["tool_choice"] = request.tool_choice
        if request.json_schema and self.structured_output != "json_object":
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "llm_response", "schema": request.json_schema, "strict": True},
            }
        elif request.json_mode or request.json_schema or request.response_model:
            params["response_format"] = {"type": "json_object"}
        policy = request.retry_policy or self.retry_policy
        empty_retries = 0
        # Every attempt is billed, so a request sent more than once carries the usage of each.
        usages: list[Any] = []
        for index in range(policy.max_retries + 1):
            if self._stop_event.is_set():
                raise CancelledError("request interrupted")
            attempt = index + 1
            call.start_attempt(attempt, parameters={k: v for k, v in params.items() if k != "messages"})
            raw = None
            try:
                raw = self.client.chat.completions.create(**params)
                result = self._read_response(raw, request, model)
            except Exception as exc:
                usages.append(getattr(exc, "partial_metadata", {}).get("usage"))
                METER.record(usages[-1])
                retry = index < policy.max_retries and policy.accepts(exc) and not self._stop_event.is_set()
                delay = policy.delay(index) if retry else None
                call.finish_attempt(
                    attempt,
                    status="failed",
                    error=exc,
                    provider_request_id=getattr(exc, "request_id", None),
                    will_retry=retry,
                    retry_reason="provider_error" if retry else None,
                    retry_delay_s=delay,
                )
                if not retry:
                    if isinstance(exc, BadRequestError):
                        logger.warning(
                            "{} refused the request; testing the connection under Settings > Model service sends "
                            "the same parameters",
                            self.base_url,
                        )
                    if len(usages) > 1:
                        exc.partial_metadata = {
                            **getattr(exc, "partial_metadata", {}),
                            "attempt_usages": usages,
                        }
                    raise
                logger.warning(
                    "LLM attempt {} failed: {}; retrying in {}s", attempt, type(exc).__name__, delay
                )
                if self._stop_event.wait(delay or 0):
                    raise CancelledError("retry interrupted")
                continue
            retry_empty = (
                not result.ok
                and bool(request.json_schema or request.json_mode or request.response_model)
                and empty_retries < 1
                and index < policy.max_retries
            )
            call.finish_attempt(
                attempt,
                status="succeeded" if result.ok else "empty_response",
                response=raw if not request.stream else _response_audit_payload(result),
                provider_request_id=_provider_request_id(raw),
                will_retry=retry_empty,
                retry_reason="empty_json" if retry_empty else None,
            )
            usages.append(result.metadata.get("usage"))
            METER.record(usages[-1])
            if retry_empty:
                empty_retries += 1
                continue
            if len(usages) > 1:
                result.metadata["attempt_usages"] = usages
            return result
        raise ValueError("retry policy max_retries must be nonnegative")

    def _close_resources(self) -> None:
        self.client.close()
        if self.http_client is not None:
            self.http_client.close()


class CodexExecClient(BaseBatchMixin):
    provider = "codex_exec"

    def __init__(
        self,
        model: str | None = None,
        effort: str = "low",
        max_workers: int = 10,
        timeout: int = 120,
        command: str = "codex",
        sandbox: str = "read-only",
        cwd: str | Path | None = None,
        extra_args: Iterable[str] | None = None,
        enable_web_search: bool = False,
        audit_logger: LLMAuditLogger | None = None,
        isolated_cwd: bool = False,
        request_interval_seconds: float | None = None,
        capacity_cooldown_seconds: float | None = None,
        config_path: str | Path | None = None,
    ):
        if isolated_cwd and cwd is not None:
            raise ValueError("cwd and isolated_cwd cannot be used together")
        config_file = Path(config_path) if config_path else RUNTIME_ROOT / "settings.jsonc"
        pacing = (
            pyjson5.loads(config_file.read_text(encoding="utf-8")).get("codex_exec_args", {})
            if config_file.exists()
            else {}
        )
        if request_interval_seconds is None:
            request_interval_seconds = float(
                pacing.get("request_interval_seconds", CODEX_REQUEST_INTERVAL_SECONDS)
            )
        if capacity_cooldown_seconds is None:
            capacity_cooldown_seconds = float(pacing.get("capacity_cooldown_seconds", 10.0))
        if request_interval_seconds < 0 or capacity_cooldown_seconds < 0:
            raise ValueError("Codex request interval and capacity cooldown must be non-negative")
        self.model = model
        self.effort = effort
        self.max_workers = max_workers
        self.timeout = timeout
        self.command = command
        self.sandbox = sandbox
        self.cwd = Path(cwd).resolve() if cwd else RUNTIME_ROOT
        self.requests_dir = CODEX_EXEC_RUN_DIR / "requests"
        self.extra_args = list(extra_args or [])
        self.enable_web_search = enable_web_search
        self.isolated_cwd = isolated_cwd
        self.request_interval_seconds = request_interval_seconds
        self.capacity_cooldown_seconds = capacity_cooldown_seconds
        self._next_launch_at = 0.0
        self._mcp_lock = Lock()
        self._mcp_overrides: list[str] | None = None
        self.source_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        self.homes_dir = CODEX_EXEC_RUN_DIR / "homes"
        self._home_lock = Lock()
        self._home_stack = ExitStack()
        self._state_dir: Path | None = None
        self._private_home: Path | None = None
        self._auth_seen: bytes | None = None
        self._catalog_args: list[str] = []
        self._env = dict(os.environ)
        self._init_runtime(max_workers, audit_logger)

    def _prepare_home(self) -> None:
        """Once per client, before its first call: a private Codex home for all of its calls, and the trimmed model
        catalog."""
        with self._home_lock:
            if self._state_dir is not None:
                return
            if is_encrypted_mode():
                state = self._home_stack.enter_context(runtime_directory("codex-home-"))
            else:
                self.homes_dir.mkdir(parents=True, exist_ok=True)
                _remove_dead_homes(self.homes_dir)
                state = Path(
                    self._home_stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix=f"{os.getpid()}-", dir=self.homes_dir, ignore_cleanup_errors=True
                        )
                    )
                )
            self._state_dir = state
            try:
                config = tomllib.loads((self.source_home / "config.toml").read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                config = {}
            login = _read_bytes(self.source_home / "auth.json")
            # A login kept in the system keyring is filed under the home's path, so only the user's own home reads it.
            if login is not None and config.get("cli_auth_credentials_store", "file") == "file":
                # The user's home adds their global AGENTS.md to every prompt and its config adds MCP servers,
                # plugins, hooks and notify; a home of the client's own has the login and nothing else.
                _replace_file(state / "auth.json", login)
                if (self.source_home / "models_cache.json").is_file():
                    shutil.copyfile(self.source_home / "models_cache.json", state / "models_cache.json")
                settings = {key: config[key] for key in CODEX_CARRIED_SETTINGS if key in config}
                settings |= CODEX_QUIET_SETTINGS
                (state / "config.toml").write_text(
                    "".join(f"{key} = {_toml_value(value)}\n" for key, value in settings.items()),
                    encoding="utf-8",
                )
                self._private_home, self._auth_seen = state, login
                self._env["CODEX_HOME"] = str(state)
            self._catalog_args = self._trimmed_catalog(state / "model-catalog.json")

    def _trimmed_catalog(self, path: Path) -> list[str]:
        """The `-c` that has Codex read its model catalog from `path`: the catalog it uses, less the fields that put
        tools into every request (code-mode exec and wait, experimental tools, apply_patch), about 2.4k tokens a call
        that a batch call never uses. An empty list, so calls keep those tools, when this Codex cannot show its
        catalog or does not take the trimmed one."""
        limit = min(self.timeout, 60)
        quiet = [
            arg
            for key, value in CODEX_QUIET_SETTINGS.items()
            for arg in ("-c", f"{key}={_toml_value(value)}")
        ]
        try:
            shown = subprocess.run(
                [self.command, "debug", "models", *quiet],
                env=self._env,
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
            path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
            args = ["-c", f"model_catalog_json={json.dumps(str(path))}"]
            subprocess.run(
                [self.command, "debug", "models", *quiet, *args],
                env=self._env,
                capture_output=True,
                check=True,
                timeout=limit,
            )
            return args
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            logger.warning(f"Codex model catalog not trimmed, calls keep its tools: {exc!r}")
            return []

    def _sync_auth(self) -> None:
        """Codex refreshes the login in the home it runs from, and the refresh retires the old refresh token, so a
        refresh in either home is copied to the other: a newer login in the user's home replaces the private copy,
        a refresh in the private home goes back to the user's."""
        if self._private_home is None:
            return
        with self._home_lock:
            source, private = self.source_home / "auth.json", self._private_home / "auth.json"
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

    def _close_resources(self) -> None:
        self._sync_auth()
        self._home_stack.close()

    def _disabled_mcp_args(self, cwd: Path) -> list[str]:
        with self._mcp_lock:
            if self._mcp_overrides is None:
                result = subprocess.run(
                    [self.command, "mcp", "list", "--json"],
                    cwd=cwd,
                    env=self._env,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=self.timeout,
                )
                entries = ", ".join(
                    f"{json.dumps(server['name'], ensure_ascii=False)} = {{ enabled = false }}"
                    for server in json.loads(result.stdout)
                )
                self._mcp_overrides = ["-c", "mcp_servers={" + entries + "}"] if entries else []
            return self._mcp_overrides

    def _wait_for_launch(self) -> None:
        with self._condition:
            while not self._stop_event.is_set():
                self._raise_stopped()
                remaining = self._next_launch_at - time.monotonic()
                if remaining <= 0:
                    self._next_launch_at = time.monotonic() + self.request_interval_seconds
                    return
                self._condition.wait(timeout=remaining)
            raise CancelledError("codex execution interrupted before launch")

    def _cool_down(self) -> None:
        with self._condition:
            self._next_launch_at = max(
                self._next_launch_at, time.monotonic() + self.capacity_cooldown_seconds
            )
            self._condition.notify_all()
        logger.warning(
            f"Codex capacity/rate limit: pause new requests for {self.capacity_cooldown_seconds:g}s"
        )

    def _build_command(
        self,
        request: LLMRequest,
        *,
        output_path: Path,
        schema_path: Path | None,
        cwd: Path,
    ) -> list[str]:
        model = request.model or self.model
        if not model:
            raise ValueError("model is required for codex exec backend")
        self._prepare_home()

        cmd = [self.command]
        cmd += [
            "exec",
            "--json",
            "--color",
            "never",
            "--ephemeral",
            "--skip-git-repo-check",
            "--cd",
            str(cwd),
            "--sandbox",
            self.sandbox,
            "--output-last-message",
            str(output_path),
            "--model",
            model,
        ]
        overrides = {
            "model_instructions_file": str(output_path.parent / "instructions.md"),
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
            "web_search": "live" if self.enable_web_search else "disabled",
            "features.code_mode_host": True,
            # Standard routing: do not inherit the Fast (priority) tier from ~/.codex/config.toml.
            "service_tier": "default",
            **CODEX_QUIET_SETTINGS,
        }
        if is_encrypted_mode():
            assert self._state_dir is not None
            overrides["log_dir"] = str(self._state_dir / "codex-log")
            overrides["sqlite_home"] = str(self._state_dir / "codex-state")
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
        ):
            overrides[f"features.{feature}"] = False
        for key, value in overrides.items():
            cmd += ["-c", f"{key}={json.dumps(value, ensure_ascii=False)}"]
        if self._private_home is None:  # the user's own config may start MCP servers; a private home has none
            cmd += self._disabled_mcp_args(cwd)
        cmd += self._catalog_args
        effort = request.effort or self.effort
        if effort:
            cmd += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
        if schema_path is not None:
            cmd += ["--output-schema", str(schema_path)]
        cmd += self.extra_args
        cmd.append("-")
        return cmd

    def _backend_metadata(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "cwd": self.cwd,
            "sandbox": self.sandbox,
            "enable_web_search": self.enable_web_search,
            "extra_args": self.extra_args,
            "isolated_cwd": self.isolated_cwd,
            "request_interval_seconds": self.request_interval_seconds,
            "capacity_cooldown_seconds": self.capacity_cooldown_seconds,
            "minimal_context": True,
            "private_home": self._private_home is not None,
            "trimmed_catalog": bool(self._catalog_args),
        }

    @contextmanager
    def _request_directory(self):
        if is_encrypted_mode():
            with runtime_directory("codex-request-") as directory:
                yield Path(directory)
            return
        if not self.isolated_cwd:
            self.requests_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="request-",
            dir=None if self.isolated_cwd else self.requests_dir,
            ignore_cleanup_errors=True,
        ) as directory:
            yield Path(directory)

    def _generate(self, request: LLMRequest, call: LLMAuditCall) -> LLMResponse:
        model = request.model or self.model or ""
        prompt = messages_to_prompt(request.messages)
        if request.stream:
            raise ValueError("codex_exec does not support stream=True")
        timeout = request.timeout if request.timeout is not None else self.timeout
        with self._request_directory() as tmp_path:
            output_path = tmp_path / "last_message.txt"
            (tmp_path / "instructions.md").write_text(
                "You are a helpful assistant. Follow the user's instructions and answer concisely.\n",
                encoding="utf-8",
            )
            schema_path = None
            if request.json_schema:
                schema_path = tmp_path / "output_schema.json"
                schema_path.write_text(json.dumps(request.json_schema, ensure_ascii=False), encoding="utf-8")
            run_cwd = tmp_path if self.isolated_cwd else self.cwd
            self._prepare_home()
            process_env = dict(self._env)
            if is_encrypted_mode():
                # Codex may write temporary files even in ephemeral mode; keep them in the runtime directory.
                process_env.update(TMPDIR=str(tmp_path), TMP=str(tmp_path), TEMP=str(tmp_path))
            cmd = self._build_command(request, output_path=output_path, schema_path=schema_path, cwd=run_cwd)
            call.start_attempt(
                1,
                parameters={
                    "model": model,
                    "effort": request.effort or self.effort,
                    "timeout": timeout,
                    "json_schema": request.json_schema,
                    **self._backend_metadata(),
                    "cwd": run_cwd,
                },
            )
            proc = None
            try:
                self._wait_for_launch()
                self._sync_auth()
                prompt_path = tmp_path / "prompt.txt"
                prompt_path.write_text(prompt, encoding="utf-8")
                with prompt_path.open("rb") as prompt_input:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=prompt_input,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=os.name == "posix",
                        env=process_env,
                    )
                started = time.monotonic()
                while True:
                    if self._stop_event.is_set():
                        raise CancelledError("codex execution interrupted")
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    try:
                        stdout, stderr = proc.communicate(timeout=min(0.25, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                output_text = output_path.read_text(encoding="utf-8").strip() if output_path.exists() else ""
            except BaseException as exc:
                if proc is not None and proc.poll() is None:
                    if os.name == "posix":
                        import signal

                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        proc.kill()
                    stdout, stderr = proc.communicate()
                    if (
                        isinstance(exc, subprocess.TimeoutExpired)
                        and _classify_error(_codex_error_text(stdout, stderr)) == "overload/rate_limit"
                    ):
                        self._cool_down()
                if proc is not None:
                    METER.record(None)
                call.finish_attempt(
                    1, status="timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed", error=exc
                )
                raise
            finally:
                if proc is not None:
                    self._sync_auth()
        raw_response = {
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "output": output_text,
        }
        call.finish_attempt(
            1, status="succeeded" if proc.returncode == 0 else "failed", response=raw_response
        )
        metadata: dict[str, Any] = {}
        web_search_calls = 0
        event_text = ""
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item", {})
            if event.get("type") == "item.completed" and isinstance(item, dict):
                if item.get("type") == "web_search":
                    web_search_calls += 1
                elif item.get("type") == "agent_message":
                    event_text = str(item.get("text", ""))
            if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
                metadata["usage"] = {
                    str(k): v
                    for k, v in event["usage"].items()
                    if isinstance(v, int) and not isinstance(v, bool)
                }
        METER.record(metadata.get("usage"))
        if self.enable_web_search:
            metadata["web_search_calls"] = web_search_calls
        text = output_text or event_text
        error_detail = _codex_error_text(stdout, stderr)
        error_category = _classify_error(error_detail)
        limit = _usage_limit(stdout, stderr) if proc.returncode != 0 or not text else None
        if limit is not None:
            with self._condition:
                self.limit = UsageLimitReached(limit)
                self._condition.notify_all()
            METER.limit = limit
            logger.warning("Codex usage limit reached: no more requests are sent")
            metadata["error_category"] = "usage_limit"
        elif error_category == "overload/rate_limit":
            self._cool_down()
            metadata["error_category"] = error_category
        error = None
        if proc.returncode != 0:
            detail = f"{stderr} || {output_text or stdout[:400]}"
            error = f"returncode={proc.returncode}[{_classify_error(detail)}]"
            if not is_encrypted_mode():
                error += f": {detail[:400]}"
            metadata["error_type"] = "CodexExecError"
        elif not text:
            error = "empty response"
        return LLMResponse(
            ok=error is None,
            text=text or None,
            error=error,
            raw=raw_response,
            provider=self.provider,
            model=model,
            metadata=metadata,
        )


@dataclass
class Settled:
    """A job of generate_each once it is settled: the answers its request got, and what `check` made of the last
    one, or why it was not taken."""

    job: Any
    attempts: list[LLMResponse] = field(default_factory=list)
    result: Any = None
    error: str = ""


def generate_each(
    client: LLMClient,
    jobs: Iterable[tuple[Any, LLMRequest]],
    check: Callable[[Any, LLMResponse], Any],
    *,
    attempts: int = 2,
) -> Iterator[Settled]:
    """Sends each job's request until `check` takes an answer, at most `attempts` times, and yields each job as it is
    settled. `check` returns what to keep of an answer and raises ValueError for one it cannot use.

    `client.max_workers` requests are out at once, and as one ends the next goes, so a slow answer holds up only its
    own job. A job sent again goes before new ones. Once the client stops (`client.stopped`), no more requests go
    out: the ones out are settled, then the reason is raised."""
    upcoming = iter(jobs)
    again: deque[tuple[Settled, LLMRequest]] = deque()
    ended: Queue[tuple[Settled, LLMRequest, Future[LLMResponse]]] = Queue()
    out = 0
    pool = ThreadPoolExecutor(max_workers=client.max_workers)
    try:
        while True:
            while out < client.max_workers and client.stopped is None:
                if again:
                    settled, request = again.popleft()
                else:
                    job = next(upcoming, None)
                    if job is None:
                        break
                    settled, request = Settled(job[0]), job[1]
                # The request reads and writes storage with the caller's key, as a server request has its own.
                future = pool.submit(contextvars.copy_context().run, client.generate, request)
                future.add_done_callback(lambda done, s=settled, r=request: ended.put((s, r, done)))
                out += 1
            if not out:
                break
            settled, request, future = ended.get()
            out -= 1
            try:
                response = future.result()
            except Exception as exc:
                response = LLMResponse(ok=False, error=f"{type(exc).__name__}: {exc}")
            settled.attempts.append(response)
            try:
                settled.result, settled.error = check(settled.job, response), ""
            except ValueError as exc:
                settled.result, settled.error = None, str(exc)
                settled.attempts[-1] = replace(response, ok=False, error=settled.error)
                if len(settled.attempts) < attempts:
                    again.append((settled, request))
                    continue
            yield settled
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    stopped = client.stopped
    if stopped is not None:
        raise stopped


def normalize_provider(provider: str) -> str:
    provider = provider.lower().strip().replace("-", "_")
    if provider in {"codex", "codex_exec"}:
        return "codex_exec"
    if provider in {"openai", "deepseek", "openrouter", "openai_compatible", "api"}:
        return "api"
    raise ValueError(f"unknown llm provider: {provider}")


def load_api_config(config_path: str | Path) -> dict[str, str]:
    config_file = Path(config_path)
    config_data = pyjson5.loads(config_file.read_text(encoding="utf-8"))
    make_dataset_args = config_data.get("make_dataset_args", {})
    api_key = make_dataset_args.get("llm_api_key")
    base_url = make_dataset_args.get("base_url")
    model = make_dataset_args.get("model_name")
    missing = [
        name
        for name, value in (
            ("make_dataset_args.llm_api_key", api_key),
            ("make_dataset_args.base_url", base_url),
            ("make_dataset_args.model_name", model),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"Missing API config fields in {config_file}: {missing}")
    return {
        "api_key": str(api_key).strip(),
        "base_url": str(base_url).strip(),
        "model": str(model).strip(),
    }


def build_llm_client(
    provider: ProviderName | str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    model_name: str | None = None,
    config_path: str | Path | None = None,
    max_workers: int = 10,
    timeout: float | None = None,
    effort: str = "low",
    reasoning_effort: str | None = None,
    extra_body: dict[str, Any] | None = None,
    structured_output: str | None = None,
    command: str = "codex",
    sandbox: str = "read-only",
    audit_logger: LLMAuditLogger | None = None,
    retry_policy: RetryPolicy | None = None,
    enable_web_search: bool = False,
    cwd: str | Path | None = None,
    extra_args: Iterable[str] | None = None,
    isolated_cwd: bool = False,
    request_interval_seconds: float | None = None,
    capacity_cooldown_seconds: float | None = None,
) -> LLMClient:
    """`effort` is codex exec's; the API backend takes `reasoning_effort`, `extra_body` and `structured_output`
    instead."""
    normalized_provider = normalize_provider(provider)
    resolved_model = model or model_name

    if normalized_provider == "codex_exec":
        return CodexExecClient(
            model=resolved_model,
            effort=effort,
            max_workers=max_workers,
            timeout=timeout or 120,
            command=command,
            sandbox=sandbox,
            audit_logger=audit_logger,
            enable_web_search=enable_web_search,
            cwd=cwd,
            extra_args=extra_args,
            isolated_cwd=isolated_cwd,
            request_interval_seconds=request_interval_seconds,
            capacity_cooldown_seconds=capacity_cooldown_seconds,
            config_path=config_path,
        )

    if config_path is not None:
        api_config = load_api_config(config_path)
        api_key = api_config["api_key"]
        base_url = api_config["base_url"]
        resolved_model = api_config["model"]

    missing = [
        name
        for name, value in (
            ("api_key", api_key),
            ("base_url", base_url),
            ("model", resolved_model),
        )
        if not value
    ]
    if missing:
        raise ValueError(f"Missing API client arguments: {missing}")

    return OpenAICompatibleClient(
        api_key=str(api_key),
        base_url=str(base_url),
        model=str(resolved_model),
        max_workers=max_workers,
        timeout=timeout or API_TIMEOUT_SECONDS,
        audit_logger=audit_logger,
        retry_policy=retry_policy,
        reasoning_effort=reasoning_effort,
        extra_body=extra_body,
        structured_output=structured_output,
    )


__all__ = [
    "CodexExecClient",
    "LLMClient",
    "LLMAuditLogger",
    "LLMRequest",
    "RetryPolicy",
    "LLMResponse",
    "OpenAICompatibleClient",
    "Settled",
    "build_llm_client",
    "generate_each",
    "load_api_config",
    "make_request",
    "messages_to_prompt",
    "normalize_provider",
    "parse_json_from_text",
]
