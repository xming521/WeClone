"""The owner's way of writing: the prompt's second block, and the line ends taken off before sending.

At import the style extraction of the run is read the way the style page reads it, and what the prompt needs is kept
in the library: for each trait of the shared catalog its rate, 95% interval and most used forms, and the shape table
of the frequency control. The wording is done at run time, so a change of the prompt needs no new import.

The block only says what a model does about right when it follows it to the letter (rates written into a prompt get
overdone several times over):

- how the owner writes a thing the model will write anyway: which laugh, which particles, which emoji;
- the two ends: what the owner hardly ever does (95% interval at most `rare_share`) and nearly always does (at least
  `always_share`). Everything in between is left to the model.
"""

import functools
import hashlib
import json
import sqlite3
import unicodedata
from pathlib import Path

from weclone.data.agent.profile_pipeline import STYLE_DIR, TYPING_DIR
from weclone.harness import frequency
from weclone.harness.knowledge import Library
from weclone.prompts import harness as text
from weclone.utils import secure_storage
from weclone.utils.config_models import HarnessPromptArgs

CATALOG = Path(__file__).resolve().parents[1] / "data" / "agent" / "distill_style" / "traits.json"
# As on the style page: a few short forms, nothing spanning lines, and for its traits no lone punctuation mark or
# symbol. The extra items are marks and emoji, whose forms are such characters.
FORMS = 4
FORM_CHARS = 8
# Line ends taken off when the owner hardly ever writes them; a question mark always stays.
LINE_ENDS = {"comma": ("，", ","), "period": ("。", ".")}


@functools.cache
def catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def specs() -> list[dict]:
    return catalog()["traits"] + catalog()["extra"]


def lone_mark(form: str) -> bool:
    return len(form) == 1 and unicodedata.category(form)[0] in "PS"


def forms_of(item: dict, path: str, *, marks: bool) -> list[str]:
    found = next((d for d in item["distributions"] if d["path"] == path), None)
    forms = [form for form, _ in (found or {}).get("top", [])]
    return [f for f in forms if len(f) <= FORM_CHARS and "\n" not in f and (marks or not lone_mark(f))][
        :FORMS
    ]


def import_style(db: sqlite3.Connection, run: Path, inputs: dict, keys_by_id: dict[str, str]) -> None:
    """Copies what the prompt needs of the run's style extraction into the library, when the run has one: the whole
    speaking style, or else the typing habits."""
    from weclone.server import style_view

    name = next((n for n in (STYLE_DIR, TYPING_DIR) if style_view.complete(Path(run) / n)), None)
    if name is None:
        return
    style = Path(run) / name
    view = style_view.build_view(style)
    manifest = secure_storage.read_json(style / "manifest.json")
    corpora = (
        manifest.get("grouping", {}).get("corpora", {}) if manifest.get("grouping", {}).get("enabled") else {}
    )
    for file in ["manifest.json", "person/metrics.json", *(f"{g}/metrics.json" for g in sorted(corpora))]:
        inputs[f"{name}/{file}"] = hashlib.sha256(secure_storage.read_bytes(style / file)).hexdigest()

    traits = []
    for spec in specs():
        item = view["items"].get(spec["item"])
        leaves = [
            next((leaf for leaf in (item or {}).get("leaves", []) if leaf["path"] == p), None)
            for p in spec["paths"]
        ]
        if item is None or not all(leaves):
            continue
        messages = leaves[0]["person"]["messages"]
        if not messages or any(leaf["person"]["messages"] != messages for leaf in leaves):
            continue
        person = leaves[0]["person"]
        entry = {"id": spec["id"], "rate": sum(leaf["person"]["hits"] for leaf in leaves) / messages}
        # Summed rates carry no interval of their own.
        if len(leaves) == 1:
            entry.update(
                interval=person.get("interval"),
                cls=person.get("class"),
                missing=person.get("missing_share") or 0,
            )
        if spec.get("forms"):
            entry["forms"] = forms_of(item, spec["forms"], marks=spec in catalog()["extra"])
        traits.append(entry)

    groups = {
        name: [keys_by_id[c] for c in info.get("contacts", []) if c in keys_by_id]
        for name, info in corpora.items()
    }
    shapes = frequency.shapes(style, groups)
    rows = [("traits", traits), *([("shapes", shapes)] if shapes else [])]
    db.executemany(
        "INSERT INTO style_traits VALUES (?, ?)", [(k, json.dumps(v, ensure_ascii=False)) for k, v in rows]
    )
    db.execute(
        "INSERT INTO style_runs VALUES (?, ?, ?)",
        (name, inputs[f"{name}/manifest.json"], json.dumps(groups, sort_keys=True)),
    )


def stored(library: Library | None, key: str):
    if library is None:
        return None
    rows = library.query("SELECT value FROM style_traits WHERE key=?", (key,))
    return json.loads(rows[0]["value"]) if rows else None


def ends(traits: list[dict], args: HarnessPromptArgs) -> tuple[set[str], set[str]]:
    """Ids of the traits the owner hardly ever shows and of those nearly always shown, by their 95% intervals."""
    rare, always = set(), set()
    for trait in traits:
        interval = trait.get("interval")
        if not interval or trait.get("missing", 0) > catalog()["max_missing"]:
            continue
        if interval[1] <= args.rare_share:
            rare.add(trait["id"])
        elif interval[0] >= args.always_share:
            always.add(trait["id"])
    return rare, always


def block(library: Library | None, args: HarnessPromptArgs) -> str:
    """Block 2. Over its budget, the forms the owner uses least go first."""
    traits = stored(library, "traits")
    if not traits:
        return ""
    by_id = {spec["id"]: spec for spec in specs()}
    traits = [t for t in traits if t["id"] in by_id and not by_id[t["id"]].get("shape")]
    rare, always = ends(traits, args)

    def quoted(forms):
        return "".join(text.STYLE_FORM.format(form=f) for f in forms)

    lines, plain_rare, plain_always, writings = [], [], [], []
    for trait in sorted(traits, key=lambda t: -t["rate"]):
        title = by_id[trait["id"]]["title"]
        forms = trait.get("forms") if by_id[trait["id"]].get("writing") else None
        if trait["id"] in rare:
            if forms:
                lines.append(text.STYLE_RARE_FORMS.format(title=title, forms=quoted(forms)))
            else:
                plain_rare.append(title)
        elif trait["id"] in always:
            plain_always.append(title)
        if forms and trait["id"] not in rare and shown(trait, args):
            writings.append(text.STYLE_FORMS.format(title=title, forms=quoted(forms)))
    if plain_always:
        lines.insert(0, text.STYLE_ALWAYS.format(items=text.STYLE_SEPARATOR.join(plain_always)))
    if plain_rare:
        lines.insert(0, text.STYLE_RARE.format(items=text.STYLE_SEPARATOR.join(plain_rare)))
    kept, used = [text.STYLE_HEADING], len(text.STYLE_HEADING)
    for line in lines + writings:
        if used + len(line) + 1 > args.style_chars:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept) if len(kept) > 1 else ""


def shown(trait: dict, args: HarnessPromptArgs) -> bool:
    """Whether the style page shows the trait: often enough, and a reliable rate."""
    reliable = "interval" not in trait or (
        trait.get("cls") == "estimable" and trait.get("missing", 0) <= catalog()["max_missing"]
    )
    return reliable and trait["rate"] >= catalog()["min_rate"]


def line_ends(library: Library | None, args: HarnessPromptArgs) -> tuple[str, ...]:
    """The marks to take off the end of a line: the comma and the full stop when the owner hardly ever writes them."""
    rare, _ = ends(stored(library, "traits") or [], args)
    return tuple(mark for trait, marks in LINE_ENDS.items() if trait in rare for mark in marks)


def tidy(line: str, marks: tuple[str, ...]) -> str:
    """A line without a trailing mark of `marks`; an ellipsis keeps its dots."""
    while line and line[-1] in marks and not (line[-1] == "." and line[-2:-1] == "."):
        line = line[:-1].rstrip()
    return line
