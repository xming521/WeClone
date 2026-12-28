"""The llm module for the codex backend: replies on the owner's Codex subscription, through one resident
`codex app-server` per harness process, driven over JSON-RPC on its stdin and stdout.

Each pair of contact and clone has a thread, whose id is the prompt cache key. The thread holds blocks 1-5 as its base
instructions, the tools as dynamic tools and block 6 as user and assistant messages; block 7 is the input of a turn.
After each reply the turn is reverted, its tool calls and output with it, so that the thread holds blocks 1-6 only,
as the api backend's requests do. The next reply injects what was said since. When the thread is no longer the start
of what a reply is built from, as after the night's tidy-up or an edit of the rules, it is deleted and a new one
opened. The threads live in memory: a restarted app-server starts them again from the prompt.

Codex sends one tool call at a time, so the harness's limit of tool rounds is a limit of calls here: the calls past it
are not run, and the model is told to answer.
"""

import json
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from dataclasses import dataclass, field
from queue import Empty, Queue
from types import SimpleNamespace
from typing import Callable

from loguru import logger

from weclone.core.inference.codex_home import (
    CODEX_MINIMAL_SETTINGS,
    CODEX_QUIET_SETTINGS,
    CodexHome,
    override_args,
)
from weclone.harness.prompt import Prompt
from weclone.harness.reply import Reply
from weclone.harness.tools import Tools
from weclone.prompts import harness as text

REQUEST_SECONDS = 60
# How often a turn looks whether its run was cancelled meanwhile.
POLL_SECONDS = 0.5
# How long an interrupted turn has to end.
STOP_SECONDS = 15
# Streams a reply never reads.
QUIET_NOTIFICATIONS = [
    "item/agentMessage/delta",
    "item/reasoning/textDelta",
    "item/reasoning/summaryTextDelta",
    "item/reasoning/summaryPartAdded",
    "account/rateLimits/updated",
]


def dynamic(spec: dict) -> dict:
    """A tool as the app-server takes it."""
    tool = spec["function"]
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool["description"],
        "inputSchema": tool["parameters"],
    }


class CodexError(Exception):
    pass


class Unavailable(CodexError):
    """Codex cannot run the clone's replies: not installed, or logged in where a private home cannot read it."""


class AppServer:
    """One `codex app-server` process. Responses go back to the request waiting for them; what the server sends
    about a thread, its notifications and its requests, to whoever listens to that thread."""

    def __init__(self, command: str, home: CodexHome, settings: dict):
        self.command = command
        self.home = home
        self.settings = settings
        assert home.state is not None
        # An empty folder of its own: Codex reads project docs and git state from where it runs.
        self.cwd = home.state / "cwd"
        self.process: subprocess.Popen | None = None
        self.dead = threading.Event()
        self._lock = threading.Lock()
        self._next_id = 0
        self._pending: dict[int, Future] = {}
        self._listeners: dict[str, Queue] = {}

    def start(self) -> None:
        self.cwd.mkdir(exist_ok=True)
        try:
            self.process = subprocess.Popen(
                [self.command, "app-server", *override_args(self.settings), *self.home.catalog_args],
                cwd=self.cwd,
                env=self.home.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=(self.home.state / "app-server.log").open("w"),
                text=True,
                encoding="utf-8",
                bufsize=1,
                start_new_session=os.name == "posix",
            )
        except OSError as exc:
            raise Unavailable(f"codex 启动不了：{exc}") from exc
        threading.Thread(target=self._read, name="codex-app-server", daemon=True).start()
        try:
            self.request(
                "initialize",
                {
                    "clientInfo": {"name": "weclone", "title": "WeClone", "version": "1"},
                    "capabilities": {
                        "experimentalApi": True,
                        "optOutNotificationMethods": QUIET_NOTIFICATIONS,
                    },
                },
            )
        except CodexError as exc:
            self.close()
            raise Unavailable(f"codex app-server 没有启动：{exc}") from exc
        self._send({"jsonrpc": "2.0", "method": "initialized"})

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "method" not in message:
                future = self._pending.pop(message.get("id"), None)
                if future is None:
                    continue
                if "error" in message:
                    future.set_exception(CodexError(f"{message['error'].get('message')}"))
                else:
                    future.set_result(message.get("result"))
                continue
            listener = self._listeners.get((message.get("params") or {}).get("threadId"))
            if listener is not None:
                listener.put(message)
            elif "id" in message:
                self.fail(message["id"], f"{message['method']} 没有人处理")
        self.dead.set()
        error = CodexError(f"codex app-server 退出了：{self.stderr_tail()}")
        for future in list(self._pending.values()):
            future.set_exception(error)
        for listener in list(self._listeners.values()):
            listener.put(None)

    def stderr_tail(self, chars: int = 500) -> str:
        assert self.home.state is not None
        try:
            return (self.home.state / "app-server.log").read_text(encoding="utf-8", errors="replace")[-chars:]
        except OSError:
            return ""

    def _send(self, message: dict) -> None:
        if self.dead.is_set() or self.process is None or self.process.stdin is None:
            raise CodexError("codex app-server 已经退出")
        with self._lock:
            try:
                self.process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            except OSError as exc:
                raise CodexError(f"codex app-server 已经退出：{exc}") from exc

    def request(self, method: str, params: dict, timeout: float = REQUEST_SECONDS):
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            future: Future = Future()
            self._pending[request_id] = future
        self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            return future.result(timeout)
        except FutureTimeout:
            self._pending.pop(request_id, None)
            raise CodexError(f"{method} 超时") from None

    def respond(self, request_id, result: dict) -> None:
        self._send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def fail(self, request_id, message: str) -> None:
        self._send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": message}})

    @contextmanager
    def listen(self, thread_id: str):
        """What the server sends about the thread meanwhile; None once the server is gone."""
        events: Queue = Queue()
        self._listeners[thread_id] = events
        if self.dead.is_set():
            events.put(None)
        try:
            yield events
        finally:
            self._listeners.pop(thread_id, None)

    def close(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            process.kill()


@dataclass
class Thread:
    id: str
    wanted: str  # the settings' model
    model: str | None  # the one Codex says it uses
    base: str  # blocks 1-5
    specs: list[dict]
    history: list[dict] = field(default_factory=list)  # block 6 as it is in the thread


def item(message: dict) -> dict:
    """A user or assistant message as a Responses API item."""
    kind = "input_text" if message["role"] == "user" else "output_text"
    return {
        "type": "message",
        "role": message["role"],
        "content": [{"type": kind, "text": message["content"]}],
    }


class CodexReplier:
    """The codex backend of one harness: its private Codex home and app-server, started on the first reply, and a
    thread for each pair. One pair's replies come one at a time (Harness.pair_lock); other pairs' run alongside.

    `service` is the settings' model service (config.model_service): its codex command, model, effort and timeout, the
    longest a reply may take, tool calls included. The harness puts a changed one in its place, which the next reply
    uses."""

    def __init__(self, service: SimpleNamespace):
        self.service = service
        self.command = service.codex_command
        self.home: CodexHome | None = None
        self.server: AppServer | None = None
        self.threads: dict[tuple[str, str], Thread] = {}
        self._lock = threading.Lock()

    def _server(self) -> AppServer:
        with self._lock:
            if self.server is not None and not self.server.dead.is_set():
                return self.server
            if self.server is not None:
                logger.warning(f"codex app-server 退出了，重新启动：{self.server.stderr_tail()}")
                self.threads.clear()
            if self.home is None:
                home = CodexHome(self.command)
                home.prepare(tool_search=False)
                if home.private is None:
                    home.close()
                    raise Unavailable("codex 的登录不在 auth.json 里，分身用不了 codex 后端")
                self.home = home
            settings = {
                **CODEX_MINIMAL_SETTINGS,
                **CODEX_QUIET_SETTINGS,
                **self.home.settings(),
                "web_search": "disabled",
                "features.code_mode_host": False,
            }
            server = AppServer(self.command, self.home, settings)
            server.start()
            self.server = server
            return server

    def generate(
        self,
        key: tuple[str, str],
        built: Prompt,
        tools: Tools,
        *,
        max_rounds: int,
        cancelled: Callable[[], bool] | None = None,
    ) -> Reply:
        """The pair's reply, its tool calls run here as Codex asks for them. Stops early, with an error, when
        `cancelled` turns true, as when the contact writes again meanwhile."""
        reply, service = Reply(), self.service
        try:
            server = self._server()
        except Unavailable as exc:
            return Reply(error=str(exc), unavailable="codex_unavailable")
        try:
            thread = self._thread(server, key, built, tools.specs, service.model)
            reply.model = thread.model
            with server.listen(thread.id) as events:
                turn = server.request(
                    "turn/start",
                    {
                        "threadId": thread.id,
                        "input": [{"type": "text", "text": built.turn}],
                        "effort": service.effort,
                    },
                )["turn"]["id"]
                try:
                    self._follow(
                        server, events, thread, turn, tools, max_rounds, service.timeout, reply, cancelled
                    )
                finally:
                    if not server.dead.is_set():
                        server.request("thread/revert", {"threadId": thread.id, "beforeTurnId": turn})
        except CodexError as exc:
            reply.error = str(exc)
            reply.text = None
            # What the thread holds is not known now: the next reply opens a new one.
            self._drop(server, key)
        finally:
            assert self.home is not None
            self.home.sync_auth()
        return reply

    def _thread(
        self, server: AppServer, key: tuple[str, str], built: Prompt, specs: list[dict], model: str
    ) -> Thread:
        """The pair's thread, holding blocks 1-6 of `built` and the tools of `specs`: the one it has with what was
        said since injected, or a new one."""
        with self._lock:
            found = self.threads.get(key)
        same = (
            found is not None
            and found.wanted == model
            and found.base == built.system
            and found.specs == specs
            and built.history[: len(found.history)] == found.history
        )
        if not same:
            if found is not None:
                self._drop(server, key)
            params = {
                "model": model,
                "baseInstructions": built.system,
                "dynamicTools": [dynamic(spec) for spec in specs],
                "cwd": str(server.cwd),
                "sandbox": "read-only",
                "approvalPolicy": "never",
                "ephemeral": False,
            }
            started = server.request("thread/start", params)
            found = Thread(started["thread"]["id"], model, started.get("model"), built.system, specs)
            with self._lock:
                self.threads[key] = found
        said = built.history[len(found.history) :]
        if said:
            server.request("thread/inject_items", {"threadId": found.id, "items": [item(m) for m in said]})
            found.history = list(built.history)
        return found

    def _drop(self, server: AppServer, key: tuple[str, str]) -> None:
        with self._lock:
            found = self.threads.pop(key, None)
        if found is None or server.dead.is_set():
            return
        try:
            server.request("thread/delete", {"threadId": found.id})
        except CodexError as exc:
            logger.warning(f"codex 线程没删掉：{exc}")

    def _follow(
        self,
        server: AppServer,
        events: Queue,
        thread: Thread,
        turn: str,
        tools: Tools,
        max_rounds: int,
        timeout: float,
        reply: Reply,
        cancelled: Callable[[], bool] | None,
    ) -> None:
        """Serves the turn's tool calls and reads its usage and answer, until it ends."""
        deadline = time.monotonic() + timeout
        answer, calls, stopping = None, 0, None

        def stop(reason: str | None) -> None:
            nonlocal stopping
            if stopping is not None:
                return
            stopping = time.monotonic()
            reply.error = reason
            server.request("turn/interrupt", {"threadId": thread.id, "turnId": turn})

        while True:
            try:
                event = events.get(timeout=POLL_SECONDS)
            except Empty:
                if cancelled is not None and cancelled():
                    stop("cancelled: the contact wrote again")
                elif time.monotonic() > deadline:
                    stop(f"timeout after {timeout:g}s")
                if stopping is not None and time.monotonic() - stopping > STOP_SECONDS:
                    raise CodexError("codex 没有停下这一轮")
                continue
            if event is None:
                raise CodexError(f"codex app-server 退出了：{server.stderr_tail()}")
            method, params = event["method"], event.get("params") or {}
            if params.get("turnId", turn) != turn:
                if "id" in event:
                    server.fail(event["id"], "这一轮已经结束")
                continue
            if "id" in event:
                if method == "item/tool/call":
                    calls += 1
                    arguments = json.dumps(params.get("arguments") or {}, ensure_ascii=False)
                    if stopping is not None or calls > max_rounds:
                        result = text.NO_MORE_TOOLS
                    else:
                        result = tools.run(params["tool"], arguments)
                    # As the api backend records its rounds, one call each.
                    reply.rounds += [
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": params["callId"],
                                    "type": "function",
                                    "function": {"name": params["tool"], "arguments": arguments},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": params["callId"], "content": result},
                    ]
                    server.respond(
                        event["id"],
                        {"contentItems": [{"type": "inputText", "text": result}], "success": True},
                    )
                    answer = None
                    # Handed to the owner: the reply ends with its call, as the api backend's does.
                    if tools.handoff is not None and reply.handoff is None:
                        reply.handoff = tools.handoff
                        stop(None)
                elif method == "item/tool/requestUserInput":
                    server.respond(event["id"], {"answers": {}})
                else:
                    server.fail(event["id"], f"{method} 不提供")
            elif method == "thread/tokenUsage/updated":
                last = params["tokenUsage"]["last"]
                reply.usage["prompt_tokens"] += last.get("inputTokens") or 0
                reply.usage["completion_tokens"] += last.get("outputTokens") or 0
                reply.usage["total_tokens"] += last.get("totalTokens") or 0
                reply.usage["cached_tokens"] += last.get("cachedInputTokens") or 0
                reply.usage["calls"] += 1
            elif method == "item/completed" and params["item"].get("type") == "agentMessage":
                answer = params["item"].get("text")
            elif method == "turn/completed":
                if stopping is not None:
                    return
                ended = params["turn"]
                if ended["status"] != "completed":
                    error = ended.get("error") or {}
                    reply.error = f"{ended['status']}: {error.get('codexErrorInfo')} {error.get('message')}"
                elif not (answer or "").strip():
                    reply.error = "no text after the tool rounds"
                else:
                    reply.text = answer
                return

    def close(self) -> None:
        if self.server is not None:
            self.server.close()
        if self.home is not None:
            self.home.close()
