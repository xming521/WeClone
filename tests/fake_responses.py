"""A local stand-in for the OpenAI Responses API, for running a real `codex app-server` without a real model: each
request gets the next answer of `script` and is kept, body and all, in `requests`."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = {
    "input_tokens": 100,
    "input_tokens_details": {"cached_tokens": 40},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 107,
}


def answer(text):
    return {"text": text}


def call(name, **arguments):
    return {"call": (name, arguments)}


def stall(seconds, text="（太晚了）"):
    """An answer that comes only after `seconds`, as a slow model's."""
    return {"stall": seconds, "text": text}


class FakeResponses:
    def __init__(self):
        self.requests: list[dict] = []
        self.script: list[dict] = []
        self.arrived = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                number = len(fake.requests)
                step = fake.script.pop(0) if fake.script else answer("（没有安排回答）")
                fake.arrived.set()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.event({"type": "response.created", "response": {"id": f"resp_{number}"}})
                    if "stall" in step:
                        time.sleep(step["stall"])
                    if "call" in step:
                        name, arguments = step["call"]
                        item = {
                            "type": "function_call",
                            "id": f"fc_{number}",
                            "call_id": f"call_{number}",
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        }
                    else:
                        item = {
                            "type": "message",
                            "role": "assistant",
                            "id": f"msg_{number}",
                            "content": [{"type": "output_text", "text": step["text"], "annotations": []}],
                        }
                    self.event({"type": "response.output_item.done", "output_index": 0, "item": item})
                    self.event(
                        {"type": "response.completed", "response": {"id": f"resp_{number}", "usage": USAGE}}
                    )
                except OSError:
                    pass  # the client went away, as an interrupted turn does

            def event(self, payload):
                data = json.dumps(payload, ensure_ascii=False)
                self.wfile.write(f"event: {payload['type']}\ndata: {data}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def model_input(request: dict) -> list[tuple]:
    """What a request shows the model, as (type, role, text) items, the tool list left out."""
    shown = []
    for item in request["input"]:
        if item["type"] == "message":
            shown.append(("message", item["role"], "".join(part.get("text", "") for part in item["content"])))
        elif item["type"] == "function_call":
            shown.append(("function_call", item["name"], item["arguments"]))
        elif item["type"] == "function_call_output":
            output = item["output"]
            shown.append(
                ("function_call_output", None, output if isinstance(output, str) else json.dumps(output))
            )
    return shown


def tool_names(request: dict) -> list[str]:
    """The tools a request offers the model, in the namespaces Codex puts them in."""
    names = [tool.get("name") for tool in request.get("tools") or []]
    for item in request["input"]:
        if item["type"] == "additional_tools":
            for group in item["tools"]:
                names += [f"{group['name']}.{tool['name']}" for tool in group.get("tools", [])] or [
                    group["name"]
                ]
    return names
