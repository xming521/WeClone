"""The messages sent to the reply model: seven blocks, ordered from the slowest to change to the fastest, so that a
provider's prefix cache keeps hitting.

    system  1 rules  2 way of writing  3 the owner's rules  4 who you are  5 the contact
    history 6 the recent raw chat, the contact as user and the owner as assistant
    user    7 this turn: time, the contact's new messages

Each block has a character budget (harness_args.prompt); lists lose their least wanted items first.
"""

from dataclasses import dataclass, field
from datetime import datetime, tzinfo

from weclone.harness import history, knowledge
from weclone.harness.context import Conversation
from weclone.harness.history import Episode, Line
from weclone.prompts import harness as text
from weclone.utils.config_models import HarnessPromptArgs

IDENTITY_SCOPES = ("stable", "current")
# The relation card holds the newest facts about the contact, and as many online ones; recall finds the rest.
CONTACT_FACTS = 20


@dataclass
class Prompt:
    """The api backend sends `messages`, block 7 joined to the last turn of block 6 when that is the contact's. The
    codex backend keeps blocks 1-6 in a thread and sends block 7 alone, so it takes them apart."""

    messages: list[dict]
    blocks: dict[str, int] = field(default_factory=dict)
    # Keys of the items blocks 4 and 5 already hold, which the tools then leave out.
    shown: set[str] = field(default_factory=set)
    # Blocks 1 and 3, which a reply must not repeat: the other blocks hold only what the contact may know.
    guarded: tuple[str, ...] = ()
    system: str = ""  # blocks 1-5
    history: list[dict] = field(default_factory=list)  # block 6
    turn: str = ""  # block 7

    @property
    def chars(self) -> int:
        return sum(self.blocks.values())


def local(moment: str, zone: tzinfo) -> datetime:
    return datetime.fromisoformat(moment).astimezone(zone)


def month(moment: str, zone: tzinfo) -> str:
    return local(moment, zone).strftime("%Y-%m")


def day(moment: str, zone: tzinfo) -> str:
    return local(moment, zone).strftime("%Y-%m-%d")


def fact_line(fact: knowledge.Fact, viewer: str | None, zone: tzinfo) -> str:
    """属性：取值 with the date its time scope calls for: none for stable or dated, the month last seen for current,
    the months it held for superseded."""
    line = text.ENTRY.format(
        attr=knowledge.render(fact.attr, viewer), value=knowledge.render(fact.value, viewer)
    )
    if fact.time_scope == "current" and fact.last_at:
        line += text.AS_OF.format(month=month(fact.last_at, zone))
    elif fact.time_scope == "superseded" and fact.first_at:
        line += text.OUTDATED.format(start=month(fact.first_at, zone), end=month(fact.last_at, zone))
    return line


def dated(content: str, moment: str, viewer: str | None, zone: tzinfo) -> str:
    return knowledge.render(content, viewer) + text.DATED.format(date=day(moment, zone))


def spoken(lines: list[Line]) -> list[str]:
    return [
        text.SPOKEN.format(speaker=text.SPEAKERS[line.side], text=part)
        for line in lines
        for part in line.text.split("\n")
    ]


def episode_text(episode: Episode, zone: tzinfo) -> str:
    """An episode quoted as a dialogue under its start time."""
    return "\n".join([history.stamp(episode.start_at, zone), *spoken(episode.lines)])


def excerpt(episode: Episode, zone: tzinfo, query: list[str], limit: int) -> str:
    """An episode quoted as episode_text does when that fits in `limit`; else the lines around the first one with
    the most of `query` that fit, under its start time, with an ellipsis where lines were left out."""
    head, lines = history.stamp(episode.start_at, zone), spoken(episode.lines)
    if len(head) + sum(len(line) + 1 for line in lines) <= limit:
        return "\n".join([head, *lines])
    best = max(range(len(lines)), key=lambda i: (sum(term in lines[i] for term in query), -i))
    low = high = best
    used = len(head) + 2 * (len(text.ELIDED) + 1) + len(lines[best]) + 1
    grew = True
    while grew:
        grew = False
        for i in (high + 1, low - 1):
            if 0 <= i < len(lines) and used + len(lines[i]) + 1 <= limit:
                used += len(lines[i]) + 1
                low, high, grew = min(low, i), max(high, i), True
    return "\n".join(
        [
            head,
            *([text.ELIDED] if low > 0 else []),
            *lines[low : high + 1],
            *([text.ELIDED] if high < len(lines) - 1 else []),
        ]
    )


def fitting(lines: list[str], budget: int) -> list[str]:
    """The leading lines that fit in the budget."""
    kept, used = [], 0
    for line in lines:
        used += len(line) + 1
        if used > budget:
            break
        kept.append(line)
    return kept


def identity(conversation: Conversation, args: HarnessPromptArgs) -> tuple[str, list[str]]:
    """Block 4: who the owner is, the best-supported facts of dimension 1 this contact may know."""
    found = [
        f
        for f in conversation.facts
        if f.dim == 1
        and f.time_scope in IDENTITY_SCOPES
        and f.support >= args.identity_min_support
        and conversation.visible(f)
    ]
    found.sort(key=lambda f: -f.support)
    found = found[: args.identity_facts]
    lines = [f"- {fact_line(f, conversation.contact_key, conversation.zone)}" for f in found]
    lines = fitting(lines, args.identity_chars - len(text.IDENTITY_HEADING) - 1)
    if not lines:
        return "", []
    return "\n".join([text.IDENTITY_HEADING, *lines]), [f.key for f in found[: len(lines)]]


def contact_card(conversation: Conversation, args: HarnessPromptArgs) -> tuple[str, list[str]]:
    """Block 5 without the examples: the relation, then what the owner and the clone know about the contact."""
    viewer, zone = conversation.contact_key, conversation.zone
    head = [text.CONTACT_HEADING]
    if conversation.library is not None and viewer is not None:
        rows = conversation.library.query("SELECT * FROM contacts WHERE contact_key=?", (viewer,))
        relation = rows[0]["relation"] or rows[0]["relation_label"] if rows else ""
        if relation:
            head.append(text.RELATION.format(relation=knowledge.render(relation, viewer)))
    about = [
        f
        for f in conversation.facts
        if f.about(viewer) and f.time_scope != "superseded" and conversation.visible(f)
    ]
    about.sort(key=lambda f: f.last_at or "", reverse=True)
    items = [(f.key, f.last_at or "", fact_line(f, viewer, zone)) for f in about[:CONTACT_FACTS]]
    memory = conversation.memory[-CONTACT_FACTS:]
    items += [(m["id"], m["at"], dated(m["value"], m["at"], viewer, zone)) for m in memory]
    # Over the budget, the oldest go first.
    items.sort(key=lambda item: item[1], reverse=True)
    budget = args.contact_chars - sum(len(line) + 1 for line in head) - len(text.CONTACT_FACTS) - 1
    lines = fitting([f"- {line}" for _, _, line in items], budget)
    if lines:
        head += [text.CONTACT_FACTS, *lines]
    if len(head) == 1:
        return "", []
    return "\n".join(head), [key for key, _, _ in items[: len(lines)]]


def examples(conversation: Conversation, args: HarnessPromptArgs) -> str:
    """The end of block 5: a few of the contact's older chats, quoted for the owner's tone with them."""
    chosen: list[Episode] = []
    used = len(text.EXAMPLES_INTRO)
    for episode in reversed([e for e in conversation.offline if e.end_at < conversation.recent_from]):
        if len(chosen) == args.examples:
            break
        if not episode.owner_spoke() or episode.chars > args.example_max_chars:
            continue
        quoted = episode_text(episode, conversation.zone)
        if used + len(quoted) + 2 > args.examples_chars:
            break
        chosen.insert(0, episode)
        used += len(quoted) + 2
    if not chosen:
        return ""
    return "\n\n".join([text.EXAMPLES_INTRO, *(episode_text(e, conversation.zone) for e in chosen)])


def history_messages(episodes: list[Episode], zone: tzinfo, budget: int) -> list[dict]:
    """Block 6: the recent raw chat as turns, each episode opening with its start time on the contact's side. The
    recent raw chat is trimmed to the budget before, by the same sizes (Episode.shown_chars), so that nothing leaves
    the prompt without being left to search_chat; over it all the same, the oldest lines go."""
    lines: list[tuple[str, str]] = []
    for episode in episodes:
        first = True
        for line in episode.lines:
            content = line.text
            if first:
                stamp = history.stamp(episode.start_at, zone)
                if line.side == "contact":
                    content = f"{stamp}\n{content}"
                else:
                    lines.append(("contact", stamp))
                first = False
            lines.append((line.side, content))
    total = sum(len(c) for _, c in lines)
    while lines and total > budget:
        total -= len(lines.pop(0)[1])
    messages: list[dict] = []
    for side, content in lines:
        role = "user" if side == "contact" else "assistant"
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": role, "content": content})
    return messages


def ago(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    if minutes < 60:
        return text.AGO["minutes"].format(n=minutes)
    if minutes < 48 * 60:
        return text.AGO["hours"].format(n=minutes // 60)
    return text.AGO["days"].format(n=minutes // (24 * 60))


def turn(conversation: Conversation, args: HarnessPromptArgs, extra: list[str]) -> str:
    """Block 7: the time, how long since the last message, the lines others add (the frequency control's), and the
    contact's new messages, the newest kept whole when they run over the budget."""
    zone = conversation.zone
    now = local(conversation.now, zone)
    lines = [
        text.TURN_HEADING,
        text.NOW.format(
            date=now.strftime("%Y-%m-%d"), weekday=text.WEEKDAYS[now.weekday()], time=now.strftime("%H:%M")
        ),
    ]
    pending = conversation.pending()
    first_new = history.said_at(pending[0]) if pending else conversation.now
    ids = {m["id"] for m in pending}
    times = [history.said_at(m) for m in conversation.messages if m["id"] not in ids]
    last = max((t for t in times + [e.end_at for e in conversation.offline] if t <= first_new), default=None)
    if last is not None:
        seconds = (datetime.fromisoformat(first_new) - datetime.fromisoformat(last)).total_seconds()
        lines.append(text.SINCE_LAST.format(ago=ago(seconds)))
    lines += extra
    if pending:
        lines.append(text.NEW_MESSAGES)
        shown = []
        for message in pending:
            moment = local(history.said_at(message), zone)
            stamp = (
                moment.strftime("%H:%M") if moment.date() == now.date() else moment.strftime("%Y-%m-%d %H:%M")
            )
            shown.append(text.NEW_MESSAGE.format(time=stamp, text=message["content"]))
        budget = args.turn_chars - sum(len(line) + 1 for line in lines)
        kept = fitting(shown[::-1], budget - len(text.EARLIER_MESSAGES) - 4)[::-1] or shown[-1:]
        if len(kept) < len(shown):
            lines.append(text.EARLIER_MESSAGES.format(count=len(shown) - len(kept)))
        lines += kept
    return "\n".join(lines)


def build(
    conversation: Conversation,
    args: HarnessPromptArgs,
    *,
    platform: str | None = None,
    style: str = "",
    rules: dict[str, str] | None = None,
    turn_lines: list[str] | None = None,
) -> Prompt:
    """`rules` are block 1's lines as the plugins left them, the core's by default; `turn_lines` what the plugins
    and the frequency control add to block 7."""
    rules = "".join((rules or text.RULES).values()).format(
        name=conversation.character["name"], platform=platform or text.DEFAULT_PLATFORM
    )
    owner_rules = conversation.character["owner_rules"].strip()
    if owner_rules:
        owner_rules = f"{text.OWNER_RULES_HEADING}\n{owner_rules[: args.owner_rules_chars]}"
    block4, keys4 = identity(conversation, args)
    block5, keys5 = contact_card(conversation, args)
    block5_examples = examples(conversation, args)
    system = "\n\n".join(
        part
        for part in (
            rules[: args.rules_chars],
            style[: args.style_chars],
            owner_rules,
            block4,
            block5,
            block5_examples,
        )
        if part
    )
    recent = history_messages(conversation.recent(), conversation.zone, args.history_chars)
    block7 = turn(conversation, args, turn_lines or [])
    messages = [{"role": "system", "content": system}, *recent]
    if messages[-1]["role"] == "user":
        messages[-1] = {"role": "user", "content": f"{messages[-1]['content']}\n\n{block7}"}
    else:
        messages.append({"role": "user", "content": block7})
    blocks = {
        "1": len(rules[: args.rules_chars]),
        "2": len(style[: args.style_chars]),
        "3": len(owner_rules),
        "4": len(block4),
        "5": len(block5) + len(block5_examples),
        "6": sum(len(m["content"]) for m in recent),
        "7": len(block7),
    }
    return Prompt(
        messages,
        blocks,
        set(keys4) | set(keys5),
        (rules[: args.rules_chars], owner_rules),
        system=system,
        history=recent,
        turn=block7,
    )
