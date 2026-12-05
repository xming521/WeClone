"""WhatsApp chats exported on the phone (a chat's menu → More → Export chat), one text file per chat.

Android writes `<date> <time> - <name>: <text>` and the iPhone `[<date> <time>] <name>: <text>`, both in the date and
time format of the phone's language. A line without that start belongs to the message above it. Text WhatsApp writes
itself (attachments, system messages, the edited mark) starts with a left-to-right mark.

A file tells neither the order of its date's fields nor whose messages are the owner's. The date order is the one that
reads every date of the phone's exports as a valid date with the fewest messages earlier than the one above them, and
the owner is found from the file names (`find_owner`).
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path

from weclone.utils.log import logger

DAY_PERIODS_FILE = Path(__file__).with_name("day_periods.json")
LRM = "‎"

# A message's first line, after any leading format characters, with every kind of space read as a plain one.
START = re.compile(
    r"\[?(?P<date>\d{1,4}(?P<sep>[./-]) ?\d{1,2}(?P=sep) ?\d{1,4})\.?,? "
    r"(?P<time>[^\d\]\n]{0,20}?\d{1,2}[:.]\d{2}(?:[:.]\d{2})?[^\d\]\n]{0,20}?)(?:\] | - )"
)
SPACE = re.compile(r"[^\S\n]")
# Quotes a system message puts round what someone wrote, such as a group's new name. A sender cut off with one of
# them open was cut at a colon inside the quoted text: the line is a system message.
QUOTE_PAIRS = ("“”", "「」", "『』", "«»")

# The extensions WhatsApp gives the media it attaches; stickers are WebP, photos JPEG.
MEDIA_TYPES = {
    **dict.fromkeys(("jpg", "jpeg", "png", "heic", "heif", "bmp"), "图片"),
    **dict.fromkeys(("webp", "gif"), "动画表情"),
    **dict.fromkeys(("mp4", "3gp", "mov", "mkv", "webm", "avi"), "视频"),
    **dict.fromkeys(("opus", "ogg", "m4a", "aac", "mp3", "amr", "wav"), "语音"),
    **dict.fromkeys(
        ("pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "txt", "zip", "rar", "apk", "vcf"), "文件"
    ),
}
MEDIA_FILE = re.compile(r"[\w-]+\.(" + "|".join(MEDIA_TYPES) + r")\b", re.IGNORECASE)
# An attachment line without the mark, as older WhatsApp wrote it, known by the file name WhatsApp gives the media:
# `IMG-20250309-WA0001.jpg (file attached)` on Android, `<attached: 00000012-PHOTO-2025-03-09-19-10-05.jpg>` on the
# iPhone. A file name someone typed is text.
ATTACHMENT = re.compile(
    r"(?:[A-Z]{3}-\d{8}-WA\d+\.\w+ \(.+\)|<[^<>]+: \d{8}-[A-Z]+-\d{4}(?:-\d{2}){5}\.\w+>)"
)
# What WhatsApp writes in place of a message it leaves out, such as `<Media omitted>`.
PLACEHOLDER = re.compile(r"<[^<>\n]+>")
EDITED = re.compile(r"\s*‎<[^<>\n]*>$")
LOCATION = re.compile(r"[^\s:：]{1,20}[:：] ?(https://maps\.google\.com/\?q=\S+)")
# WhatsApp's words for a deleted message, which an export writes as an ordinary one: the ones seen in Chinese and
# English exports. In another language the words stay a text message.
DELETED = {"你已删除这条消息", "This message was deleted", "You deleted this message"}


@dataclass
class Message:
    time: datetime
    sender: str
    text: str


@dataclass
class Export:
    name: str  # the file's path as it was given, with the zip or folder it was in
    messages: list[Message]

    def senders(self) -> Counter:
        return Counter(message.sender for message in self.messages)


@dataclass
class _Line:
    date: tuple[int, int, int]
    time: tuple[int, int, int]
    sender: str | None  # None for a system message
    text: str
    form: str  # the date's separator and which fields have four digits, the same in every export of one phone


def day_period_key(text: str) -> str:
    """A day period word as day_periods.json keys it: without digits, spaces, dots and colons, case folded."""
    return re.sub(r"[\d\s.:]", "", text).casefold()


@cache
def day_periods() -> dict[str, str]:
    return json.loads(DAY_PERIODS_FILE.read_text(encoding="utf-8"))["periods"]


def clean_name(name: str) -> str:
    """A name without the format characters the iPhone puts round phone numbers."""
    return "".join(char for char in name if unicodedata.category(char) != "Cf").strip()


def name_key(text: str) -> str:
    """Letters and digits only, case folded: how a name is looked for in a file name, which may have lost the rest."""
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def _clock(text: str) -> tuple[int, int, int]:
    hour, minute, *second = (int(part) for part in re.findall(r"\d+", text))
    period = day_period_key(text)
    if period:
        hours = day_periods().get(period)
        if hours is None:
            logger.warning(f"Unknown day period in a WhatsApp export: {period}")
        else:
            # The hour the period covers of the two a 12-hour clock may mean.
            fits = [h for h in {hour % 12, hour % 12 + 12} if hours[h] == "1"]
            if len(fits) == 1:
                hour = fits[0]
    return hour, minute, second[0] if second else 0


def _cut_in_quotes(text: str) -> bool:
    return text.count('"') % 2 == 1 or any(
        text.count(open_) != text.count(close) for open_, close in QUOTE_PAIRS
    )


def _lines(text: str) -> list[_Line] | None:
    """The messages of an export, or None for a text file that is not one."""
    lines: list[_Line] = []
    for raw in text.splitlines():
        offset = 0
        while offset < len(raw) and unicodedata.category(raw[offset]) == "Cf":
            offset += 1
        match = START.match(SPACE.sub(" ", raw), offset)
        if match is None:
            if not lines:
                if raw.strip():
                    return None
                continue
            if lines[-1].sender is not None:
                lines[-1].text += "\n" + raw
            continue
        sender, colon, body = raw[match.end() :].partition(": ")
        if colon and _cut_in_quotes(sender):
            sender, colon, body = "", "", raw[match.end() :]
        first, second, third = (int(part) for part in re.findall(r"\d+", match["date"]))
        fields = (first, second, third)
        form = match["sep"] + "".join("4" if part >= 1000 else "2" for part in fields)
        lines.append(_Line(fields, _clock(match["time"]), clean_name(sender) if colon else None, body, form))
    return lines or None


def _date(fields: tuple[int, ...], order: str) -> tuple[int, int, int] | None:
    parts = dict(zip(order, fields))
    year, month, day = parts["y"], parts["m"], parts["d"]
    year += 2000 if year < 100 else 0
    try:
        date = datetime(year, month, day)
    except ValueError:
        return None
    # A chat exported from a phone has no messages from days to come.
    return None if (date - datetime.now()).days > 1 else (year, month, day)


def _orders(form: str) -> tuple[str, ...]:
    """The field orders a date form may have: the year is its four-digit field, or the last one when none is."""
    return ("ymd",) if form[1] == "4" else ("dmy", "mdy")


def _times(lines: list[_Line], order: str) -> list[tuple[int, ...]] | None:
    times = []
    for line in lines:
        date = _date(line.date, order)
        if date is None:
            return None
        times.append((*date, *line.time))
    return times


def _date_order(files: list[list[_Line]]) -> str:
    """The order that reads every date as a valid one with the fewest messages earlier than the one above them."""
    scores = {}
    for order in _orders(files[0][0].form):
        runs = [_times(lines, order) for lines in files]
        if all(run is not None for run in runs):
            scores[order] = sum(later < earlier for run in runs for earlier, later in zip(run, run[1:]))  # type: ignore[arg-type]
    if not scores:
        raise ValueError("No order of the fields reads every date of these WhatsApp exports")
    return min(scores, key=scores.__getitem__)


def parse(files: list[tuple[str, str]]) -> list[Export]:
    """The exports among (name, text) files, with system messages left out. Files that are not exports are skipped."""
    parsed = [(name, lines) for name, text in files if (lines := _lines(text)) is not None]
    by_form: dict[str, list[list[_Line]]] = {}
    for _, lines in parsed:
        by_form.setdefault(lines[0].form, []).append(lines)
    orders = {form: _date_order(group) for form, group in by_form.items()}
    exports = []
    for name, lines in parsed:
        order = orders[lines[0].form]
        messages = []
        for line in lines:
            date = _date(line.date, order)
            if line.sender is not None and date is not None:
                messages.append(Message(datetime(*date, *line.time), line.sender, line.text))
        exports.append(Export(name, messages))
    return exports


def find_owner(exports: list[Export]) -> str | None:
    """The owner's name: in a chat whose file name names someone, one of the others, and the one name every chat
    with such a hint leaves. None when the chats leave no name or more than one."""
    candidates: set[str] | None = None
    for export in exports:
        senders = set(export.senders())
        named = {
            sender for sender in senders if name_key(sender) and name_key(sender) in name_key(export.name)
        }
        if named and senders - named:
            candidates = (senders - named) if candidates is None else candidates & (senders - named)
    return next(iter(candidates)) if candidates and len(candidates) == 1 else None


def all_senders(exports: list[Export]) -> list[str]:
    """Every sender, the most frequent first."""
    counts: Counter = Counter()
    for export in exports:
        counts.update(export.senders())
    return [name for name, _ in counts.most_common()]


def title(export: Export, exports: list[Export]) -> str:
    """A chat's name from its file name: the file's own, or the folder's where every export has the same file name
    (the iPhone calls them all _chat.txt). A copy number a download added goes."""
    path = Path(export.name)
    name = path.stem
    if path.parent.name and sum(Path(other.name).stem == name for other in exports) > 1:
        name = path.parent.name
    return re.sub(r"\s?\(\d+\)$", "", name).strip() or name


def classify(text: str) -> list[tuple[str, str, str]]:
    """The (type name, message, src) rows of a message's text: an attachment and its caption, a text message, or
    nothing for a system message or one WhatsApp left out."""
    first, _, rest = text.partition("\n")
    marked = first.startswith(LRM)
    if marked or ATTACHMENT.fullmatch(first.strip()):
        found = MEDIA_FILE.search(first)
        if found is not None:
            kind = MEDIA_TYPES[found[1].lower()]
            rows = [(kind, kind, found[0])]
            if rest.strip():
                rows.append(("文本", rest.strip(), ""))
            return rows
        if marked:
            return []
    text = EDITED.sub("", text).strip()
    if not text or PLACEHOLDER.fullmatch(text):
        return []
    if location := LOCATION.fullmatch(text):
        return [("位置", "位置", location[1])]
    if text in DELETED:
        return [("消息撤回", "消息撤回", "")]
    return [("文本", text, "")]


def message_id(message: Message, seen: Counter) -> str:
    """An id from what the message says, so the same message in two exports of a chat has the same one."""
    key = (message.time.isoformat(), message.sender, message.text)
    seen[key] += 1
    return hashlib.sha1("\0".join((*key, str(seen[key]))).encode("utf-8")).hexdigest()[:16]
