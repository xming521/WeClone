"""Plugins: what not everyone wants, that can be pulled out without touching the rest, through a narrow interface.

A plugin is of one kind, by the part of the clone it serves; anyone may write one of a kind and turn it on in place of
the built-in one. Whatever its kind, a plugin does only these, and never calls another plugin:

1. registers tools, which the core runs with the conversation bound, as it runs its own;
2. adds or replaces lines of the rules (block 1), and adds lines to what this turn is (block 7), each with its
   privacy level and the contacts it involves, which the core passes through the visibility function for the one
   being talked to;
3. has its settings, `harness_args.plugins.<name>`;
4. says whether a replay may use it and whether it sends data out of this machine.

Which plugins are on is the clone's setting, the same for every contact: a plugin's tools are in the request prefix,
which per contact would never be cached. They load when the harness starts; one lacking what it needs stays off with
a warning. Only the built-in plugins load until what a plugin of someone else's may read is settled.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, ClassVar

from loguru import logger

from weclone.data.agent import visibility
from weclone.prompts import harness as text

# Also the order of their lines in block 7: the clone's state, then the world around.
KINDS = ("life", "environment", "tools", "permission")
# Kinds of which a clone has one plugin at most: two would describe one life or one world twice.
SINGLE = ("life", "environment")


@dataclass(frozen=True)
class Note:
    """A line a plugin adds to block 7 or returns from a tool. `contacts` are the contact keys it involves, read by
    the visibility function as where it came from and whom it names; whoever may not see it gets `hidden` instead, as
    忙 for a busy hour, or nothing."""

    text: str
    level: str = "public"
    contacts: tuple[str, ...] = ()
    hidden: str | None = None


@dataclass(frozen=True)
class PluginTool:
    """A tool a plugin registers. `run` gets the conversation, bound by the core, and the model's arguments."""

    name: str
    description: str
    parameters: dict
    run: Callable[..., list[Note]]

    @property
    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


class Plugin:
    """The interface every kind shares. A plugin's rules and tools are read once, when the harness starts, so that
    the request prefix stays the same; its notes are asked for at each reply."""

    kind: ClassVar[str]
    version: ClassVar[str] = "1"
    # False for a plugin that reads live outside data, which a replay cannot go back to.
    replay: ClassVar[bool] = True
    sends_out: ClassVar[bool] = False

    def __init__(self, name: str, settings: dict):
        self.name = name
        self.settings = settings

    def missing(self) -> str | None:
        """What it needs and lacks, such as a service it reaches; None when it can run."""
        return None

    def tools(self) -> list[PluginTool]:
        return []

    def rules(self, lines: dict[str, str]) -> dict[str, str]:
        """The rules of block 1, by name, with its lines added or replaced. A line may hold {name} and {platform}."""
        return lines

    def notes(self, now: datetime) -> list[Note]:
        """Its lines of block 7 at `now`, the owner's local time. The same for every conversation: what one contact
        may not see the core leaves out."""
        return []


class Environment(Plugin):
    """The world around the clone: weather, holidays, what is open, the news. The core writes the date and time."""

    kind = "environment"


class Life(Plugin):
    """The clone's own day: where it is, what it does, whether it is free."""

    kind = "life"


class ToolPlugin(Plugin):
    """Tools only, such as looking things up on the web."""

    kind = "tools"


class Permission(Plugin):
    """Asking the owner and telling them when a reply waits for them."""

    kind = "permission"


# The plugins that ship with WeClone, by name.
BUILTIN: dict[str, type[Plugin]] = {}


class PluginError(ValueError):
    pass


class Plugins:
    """The plugins a harness runs with, and what they add to the core."""

    def __init__(self, enabled: list[Plugin]):
        self.enabled = sorted(enabled, key=lambda p: (KINDS.index(p.kind), p.name))
        self.rules = dict(text.RULES)
        self.tools: dict[str, PluginTool] = {}
        core = {tool["function"]["name"] for tool in text.TOOLS}
        for plugin in self.enabled:
            self.rules = plugin.rules(dict(self.rules))
            for tool in plugin.tools():
                if tool.name in core or tool.name in self.tools:
                    raise PluginError(f"插件 {plugin.name} 的工具 {tool.name} 和已有的工具重名")
                self.tools[tool.name] = tool

    @classmethod
    def load(cls, settings: dict[str, dict], *, replay: bool = False) -> "Plugins":
        """The plugins `settings` turns on, less those a replay cannot use when `replay`."""
        enabled = []
        for name, own in settings.items():
            found = BUILTIN.get(name)
            if found is None:
                logger.warning(f"没有叫 {name} 的插件，没有启用")
                continue
            if replay and not found.replay:
                continue
            plugin = found(name, own)
            lacking = plugin.missing()
            if lacking:
                logger.warning(f"插件 {name} 缺少{lacking}，没有启用")
                continue
            enabled.append(plugin)
        for kind in SINGLE:
            same = [p.name for p in enabled if p.kind == kind]
            if len(same) > 1:
                raise PluginError(f"{kind} 类插件只能开一个，现在开了 {'、'.join(same)}")
        return cls(enabled)

    @property
    def versions(self) -> dict[str, str]:
        return {plugin.name: plugin.version for plugin in self.enabled}

    def lines(self, conversation, now: datetime) -> list[str]:
        """What the plugins add to block 7, as the contact of `conversation` may see it. A plugin that fails adds
        nothing, and the reply goes on."""
        found = []
        for plugin in self.enabled:
            try:
                notes = plugin.notes(now)
            except Exception:
                logger.exception(f"插件 {plugin.name} 出错")
                continue
            found += shown(notes, conversation)
        return found


def shown(notes: list[Note], conversation) -> list[str]:
    """The notes as the contact of `conversation` may see them."""
    found = []
    for note in notes:
        if visibility.visible(
            level=note.level,
            cap=conversation.cap,
            sources=note.contacts,
            mentions=note.contacts,
            viewer=conversation.contact_key,
        ):
            found.append(note.text)
        elif note.hidden:
            found.append(note.hidden)
    return found
