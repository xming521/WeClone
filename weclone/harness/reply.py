"""The llm module for the api backend: one reply from the reply model, with the tool loop run here.

Within one reply the model's whole assistant message goes back as it came (DeepSeek's thinking mode wants its
reasoning back with tool calls). Tool calls never reach the history: the next reply sees only the text sent.
"""

from dataclasses import dataclass, field
from typing import Callable

from weclone.core.inference.llm_client import INCOMPLETE, LLMRequest
from weclone.harness.tools import Tools

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
# A reply that repeats this many characters of the rules in a row is reading them out.
LEAK_CHARS = 15


@dataclass
class Reply:
    text: str | None = None
    handoff: str | None = None  # why the model handed the reply to the owner, when it did
    error: str | None = None
    # Why the backend cannot reply at all, as an error code: model_unavailable when the settings have no model
    # service, codex_unavailable when Codex is missing or its login cannot be read.
    unavailable: str | None = None
    model: str | None = None
    # The tool rounds after the prompt: the model's calls and what they returned.
    rounds: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: dict.fromkeys((*USAGE_FIELDS, "cached_tokens", "calls"), 0))

    def add_usage(self, usage: dict | None) -> None:
        usage = usage or {}
        for key in USAGE_FIELDS:
            self.usage[key] += usage.get(key) or 0
        details = usage.get("prompt_tokens_details") or {}
        self.usage["cached_tokens"] += (
            usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0
        )
        self.usage["calls"] += 1


def generate(
    client,
    messages: list[dict],
    tools: Tools,
    *,
    max_rounds: int,
    model_config: dict,
    cancelled: Callable[[], bool] | None = None,
) -> Reply:
    """Asks for the reply, running the tools the model calls for at most `max_rounds` rounds; after that the model
    has to answer. A reply handed to the owner ends once its round of calls has run. Once `cancelled` turns true, as
    when the contact writes again meanwhile, no more requests go out."""
    reply = Reply()
    rounds = 0
    while True:
        if cancelled is not None and cancelled():
            reply.error = "cancelled: the contact wrote again"
            return reply
        request = LLMRequest(
            messages=[*messages, *reply.rounds],
            max_tokens=None,
            model=model_config.get("model"),
            temperature=model_config.get("temperature"),
            tools=tools.specs,
            tool_choice="auto" if rounds < max_rounds else "none",
        )
        response = client.generate(request)
        reply.add_usage(response.metadata.get("usage"))
        reply.model = response.model or reply.model
        if not response.ok:
            reply.error = response.error or "empty response"
            return reply
        # Half a reply is never sent, nor a tool call cut off.
        if response.finish_reason in INCOMPLETE:
            reply.error = f"incomplete answer: {response.finish_reason}"
            return reply
        if response.tool_calls and rounds < max_rounds:
            rounds += 1
            reply.rounds.append(response.message)
            for call in response.tool_calls:
                result = tools.run(call["name"], call["arguments"])
                reply.rounds.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            if tools.handoff is not None:
                reply.handoff = tools.handoff
                return reply
            continue
        if not (response.text or "").strip():
            reply.error = "no text after the tool rounds"
            return reply
        reply.text = response.text
        return reply


def split(output: str) -> list[str]:
    """The model's output as messages: one a line, empty lines left out."""
    return [line.strip() for line in output.split("\n") if line.strip()]


def leaks(lines: list[str], guarded: tuple[str, ...], length: int = LEAK_CHARS) -> bool:
    """Whether a line repeats `length` characters in a row of the rules or the owner's rules."""
    sources = [g for g in guarded if g]
    return any(
        line[i : i + length] in source
        for line in lines
        for i in range(len(line) - length + 1)
        for source in sources
    )
