"""Load inference models only after a request passes the web authentication gate."""

import asyncio
import json
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool

from weclone.harness import ai_notice
from weclone.utils import secure_storage as secure
from weclone.utils.config import create_config_by_arg_type, load_base_config

CHAT_PATH = "/v1/chat/completions"


def _encrypted_personal_source(path: Path) -> None:
    path = secure.resolve_path(path)
    if not path.exists():
        return
    files = [path] if path.is_file() else [item for item in path.rglob("*") if item.is_file()]
    if not any(secure.is_encrypted_file(item) for item in files if not item.name.endswith(".lock")):
        raise secure.SecurityError("安全模式不能加载旧明文个人模型或 adapter，请重新训练生成加密模型。")


def _validate_model_sources(config, base) -> None:
    if not secure.is_encrypted_mode():
        return
    # This also prevents third-party initialization from prompting on the server.
    secure.get_unlocked_key()
    adapters = config.get("adapter_name_or_path")
    if isinstance(adapters, str):
        for path in adapters.split(","):
            if path.strip():
                _encrypted_personal_source(Path(path.strip()))
    elif isinstance(adapters, list):
        for path in adapters:
            _encrypted_personal_source(Path(path))
    outputs = [getattr(base.common_args, "adapter_name_or_path", None)]
    for section in (getattr(base, "train_pt_args", None), getattr(base, "train_sft_args", None)):
        outputs.append(getattr(section, "output_dir", None))
    model = config.get("model_name_or_path")
    if isinstance(model, str) and Path(model).exists():
        model_path = Path(model).resolve()
        for output in outputs:
            if isinstance(output, str) and output:
                output_path = Path(output).resolve()
                if model_path == output_path or output_path in model_path.parents:
                    _encrypted_personal_source(model_path)


def inference_runtime():
    """Prepare the local model for an authenticated server request or CLI session."""
    base = load_base_config()
    config = create_config_by_arg_type("api_service", base).model_dump(mode="json")
    _validate_model_sources(config, base)
    return secure.sensitive_runtime(
        config,
        dataset_keys=(),
        model_keys=("model_name_or_path", "adapter_name_or_path"),
        output_keys=(),
    )


class LazyInferenceModel:
    def __init__(self):
        self._model = None
        self._runtime = None
        self._generation = None
        self._lock = asyncio.Lock()
        self._lifespan = None
        self._api = None
        self._api_lifespan = None

    def __getattr__(self, name):
        if self._model is None:
            raise RuntimeError("推理模型尚未通过授权请求初始化")
        return getattr(self._model, name)

    def _load(self):
        from llamafactory.chat import ChatModel

        generation = secure.get_generation() if secure.is_encrypted_mode() else None
        runtime = ExitStack()
        try:
            config = runtime.enter_context(inference_runtime())
            self._model = ChatModel(config)
            if generation is not None and secure.get_generation() != generation:
                raise secure.SecurityError("模型加载期间密码已重置，请重新生成个人模型。")
            self._generation = generation
            self._runtime = runtime
        except BaseException:
            runtime.close()
            self._model = None
            raise

    async def initialize(self):
        async with self._lock:
            if (
                self._model is not None
                and secure.is_encrypted_mode()
                and self._generation != secure.get_generation()
            ):
                await self._close()
                raise secure.SecurityError("密码已重置，请重新生成个人模型后重新启动推理服务。")
            if self._model is None:
                # Authentication middleware supplies the request key; threadpool copies its context.
                await run_in_threadpool(self._load)
                try:
                    self._lifespan = self._api_lifespan(self._api)
                    await self._lifespan.__aenter__()
                except BaseException:
                    await self._close()
                    raise

    async def _close(self):
        try:
            if self._lifespan is not None:
                lifespan, self._lifespan = self._lifespan, None
                await lifespan.__aexit__(None, None, None)
        finally:
            self._model = None
            self._generation = None
            if self._runtime is not None:
                runtime, self._runtime = self._runtime, None
                await run_in_threadpool(runtime.close)

    async def close(self):
        async with self._lock:
            await self._close()


def text_of(message) -> str | None:
    """The text of a chat request's message; None when it is not all text."""
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        texts = [part.get("text") if isinstance(part, dict) else None for part in content]
        return "".join(texts) if all(isinstance(text, str) for text in texts) else None
    return content if isinstance(content, str) else None


def asks_for_the_clone(body) -> bool:
    """Whether the last message of a chat request is the passphrase, from the contact."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or not messages:
        return False
    text = text_of(messages[-1])
    return text is not None and messages[-1].get("role") == "user" and ai_notice.is_passphrase(text)


def passphrase_answer(body: dict) -> Response:
    """The fixed answer to the passphrase, in the shape of a chat completion."""
    answer = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": body.get("model")}
    said_before = [
        text_of(m) or "" for m in body["messages"] if isinstance(m, dict) and m.get("role") != "system"
    ]
    text = ai_notice.worded(ai_notice.FINE_TUNED_ANSWERS, ai_notice.language(said_before))
    said = {"role": "assistant", "content": text}
    if not body.get("stream"):
        return JSONResponse(
            {
                **answer,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": said, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )
    chunks = [
        {
            **answer,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": end}],
        }
        for delta, end in ((said, None), ({}, "stop"))
    ]
    lines = [*(json.dumps(chunk, ensure_ascii=False) for chunk in chunks), "[DONE]"]
    return StreamingResponse((f"data: {line}\n\n" for line in lines), media_type="text/event-stream")


class ChatRoute(APIRoute):
    """The chat route, which answers the passphrase before anything loads the model."""

    def get_route_handler(self):
        chat = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                body = await request.json()
            except ValueError:
                body = None
            return passphrase_answer(body) if asks_for_the_clone(body) else await chat(request)

        return handle


def create_inference_app():
    from llamafactory.api.app import create_app

    model = LazyInferenceModel()
    original = create_app(model)
    model._api = original
    model._api_lifespan = original.router.lifespan_context

    @asynccontextmanager
    async def deferred_lifespan(_app):
        # LLaMA-Factory's lifespan reads engine.name, so enter it only after loading.
        yield

    original.router.lifespan_context = deferred_lifespan

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            await model.close()

    app = FastAPI(root_path=original.root_path, lifespan=lifespan)
    app.state.lazy_model = model
    chat = next(route for route in original.routes if getattr(route, "path", None) == CHAT_PATH)
    original.routes.remove(chat)
    original.router.add_api_route(
        CHAT_PATH,
        chat.endpoint,
        methods=["POST"],
        response_model=chat.response_model,
        dependencies=chat.dependencies,
        route_class_override=ChatRoute,
    )
    app.include_router(original.router, dependencies=[Depends(model.initialize)])
    return app
