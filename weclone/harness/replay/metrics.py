"""The scorecard items of a replay run that need no model, each against the owner's real replies at the same points.

Items marked for the continuous set are worked out on its points; the rest on the comparison set's. Every contact
counts the same: a point's weight is its comparison weight (1 on the continuous set) over its contact's total, so a
weighted mean is the mean over contacts of each contact's mean, and a distribution is the contacts' mixed in equal
parts. The classifier test is the exception: it pools the points, with folds by contact.

Style: replies with a question mark, replies with an emoji, the surface marks of the style extraction by message,
the skeleton classifier test (C2ST: how well a classifier tells the clone's replies from the owner's by their
punctuation, emoji, laughs and particles alone; an AUC of 0.5 is not at all), and content similarity (chrF).
Length (continuous set): characters and messages per reply, how often the reply kept within the "这次" line's caps,
and of the replies longer than its cap, how many the owner also wrote longer. Tools: how often the reply model looked
something up, on the points that need the owner's information and on the others, and the calls and tokens a reply
took.
"""

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import regex

from weclone.data.agent.distill_style.orthographic_style import punctuation_events, punctuation_runs
from weclone.data.agent.distill_style.stats import nonspace_length
from weclone.harness import frequency, reply
from weclone.harness.replay import runner, sets
from weclone.utils import secure_storage

LOOKUPS = ("recall", "search_chat", "open_episode")
EMOJI = regex.compile(r"\p{Extended_Pictographic}|\[[^\[\]\s]{1,12}\]")
# Surface marks by message, named as in the style trait catalog: punctuation classes of the style extraction.
MARKS = {
    "comma": ("comma",),
    "period": ("period",),
    "question": ("question",),
    "exclamation": ("exclamation",),
    "ellipsis": ("ellipsis",),
    "tilde": ("wave",),
    "colon": ("colon", "semicolon"),
}
# Skeleton tokens kept besides punctuation and emoji: laughs and sentence-final particles; the rest of a stretch of
# text is one placeholder.
LAUGH = regex.compile(r"((?:[哈呵嘿嘻]|h){2,})", regex.IGNORECASE)
PARTICLES = frozenset("呢吧哦噢啊呀哇哪吗么嘛啦咯嗯")
CHRF_ORDER = 6
CHRF_BETA = 2
FOLDS = 5
# The fewest replies of each side for the classifier test.
C2ST_MIN = 20


def lines_of(texts: list[str]) -> list[str]:
    return [line for text in texts for line in reply.split(text)]


def marks(line: str) -> set[str]:
    """The surface marks of one message."""
    labels = {event["label"] for event in punctuation_events(line)}
    found = {name for name, classes in MARKS.items() if labels & set(classes)}
    if punctuation_runs(line):
        found.add("repeatedPunctuation")
    if not labels - {"numeric_dot"}:
        found.add("noPunctuation")
    if EMOJI.search(line):
        found.add("emoji")
    return found


MARK_NAMES = (*MARKS, "repeatedPunctuation", "noPunctuation", "emoji")


def skeleton(lines: list[str]) -> list[str]:
    """A reply as style tokens: punctuation, emoji, laughs, particles ending a stretch, spaces and message breaks;
    every other stretch of text becomes one placeholder."""
    out: list[str] = []
    for n, line in enumerate(lines):
        if n:
            out.append("⏎")
        for token in regex.findall(
            r"\p{Extended_Pictographic}+|\[[^\[\]\s]{1,12}\]|[\p{P}\p{S}]|\s+|[^\p{P}\p{S}\s]+", line
        ):
            if token.isspace():
                out.append("␣")
            elif EMOJI.match(token) or regex.fullmatch(r"[\p{P}\p{S}]", token):
                out.append(token)
            else:
                body, tail = token, []
                while body and body[-1] in PARTICLES:
                    tail.insert(0, body[-1])
                    body = body[:-1]
                # Split with the laughs kept, at the odd places.
                for i, piece in enumerate(LAUGH.split(body)):
                    if i % 2:
                        out.append("哈")
                    elif piece and out[-1:] != ["□"]:
                        out.append("□")
                out += tail
    return out


def features(tokens: list[str]) -> Counter:
    return Counter(tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])])


def auc(scores: list[float], labels: list[int]) -> float:
    """The AUC of scores for the labels (1 above 0), ties counted half."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    positive = sum(labels)
    negative = len(labels) - positive
    total = sum(r for r, y in zip(ranks, labels) if y)
    return (total - positive * (positive + 1) / 2) / (positive * negative)


def c2st(clone: list[list[str]], owner: list[list[str]], groups: list[str], seed: int = 0) -> float | None:
    """How well naive Bayes on skeleton unigrams and bigrams tells the clone's replies (pairs in `clone`, `owner`)
    from the owner's, as the AUC of the folds' held-out scores; folds by contact, so that a contact's tone is never
    learnt and tested on. None with too few replies."""
    if len(clone) < C2ST_MIN:
        return None
    texts = [features(t) for t in clone] + [features(t) for t in owner]
    labels = [1] * len(clone) + [0] * len(owner)
    names = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(names)
    if len(names) >= 2:
        fold_of_group = {g: i % min(FOLDS, len(names)) for i, g in enumerate(names)}
        folds = [fold_of_group[g] for g in groups] * 2
    else:
        order = list(range(len(clone)))
        rng.shuffle(order)
        place = {p: i % FOLDS for i, p in enumerate(order)}
        folds = [place[i] for i in range(len(clone))] * 2
    scores = [0.0] * len(texts)
    for fold in sorted(set(folds)):
        train = [i for i, f in enumerate(folds) if f != fold]
        counts = {1: Counter(), 0: Counter()}
        for i in train:
            counts[labels[i]].update(texts[i])
        vocabulary = set(counts[1]) | set(counts[0])
        totals = {y: sum(counts[y].values()) + len(vocabulary) for y in (0, 1)}
        for i, f in enumerate(folds):
            if f != fold:
                continue
            scores[i] = sum(
                n * (math.log((counts[1][t] + 1) / totals[1]) - math.log((counts[0][t] + 1) / totals[0]))
                for t, n in texts[i].items()
                if t in vocabulary
            )
    return round(auc(scores, labels), 4)


def chrf(hypothesis: str, reference: str) -> float:
    """chrF (character n-grams up to 6, recall weighted by beta 2), 0 to 100, spaces left out."""
    hyp, ref = "".join(hypothesis.split()), "".join(reference.split())
    if not hyp or not ref:
        return 0.0
    precisions, recalls = [], []
    for n in range(1, CHRF_ORDER + 1):
        h = Counter(hyp[i : i + n] for i in range(len(hyp) - n + 1))
        r = Counter(ref[i : i + n] for i in range(len(ref) - n + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precisions.append(overlap / sum(h.values()))
        recalls.append(overlap / sum(r.values()))
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if not p and not r:
        return 0.0
    return 100 * (1 + CHRF_BETA**2) * p * r / (CHRF_BETA**2 * p + r)


def wasserstein(a: list[float], wa: list[float], b: list[float], wb: list[float]) -> float:
    """The 1-Wasserstein distance between two weighted samples."""
    values = np.array(sorted(set(a) | set(b)), dtype=float)

    def cdf(x, w):
        x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
        return np.array([w[x <= v].sum() for v in values]) / w.sum()

    if len(values) < 2:
        return 0.0
    return float(np.sum(np.abs(cdf(a, wa) - cdf(b, wb))[:-1] * np.diff(values)))


def mean(values: list[float], weights: list[float]) -> float | None:
    total = sum(weights)
    return round(sum(v * w for v, w in zip(values, weights)) / total, 4) if total else None


def compared(clone: list[float], owner: list[float], weights: list[float]) -> dict:
    found = {"clone": mean(clone, weights), "owner": mean(owner, weights)}
    found["diff"] = None if found["clone"] is None else round(abs(found["clone"] - found["owner"]), 4)
    return found


class Point:
    """A record of the run with the owner's real reply at its point."""

    def __init__(self, record: dict, replay_set: dict, point: dict):
        self.record = record
        self.contact = record["contact"]
        self.answered = bool(record["messages"])
        self.lines = list(record["messages"])
        self.owner = lines_of([replay_set["messages"][i]["text"] for i in point["reply"]])
        self.weight = 1.0

    @property
    def chars(self) -> int:
        return sum(nonspace_length(line) for line in self.lines)

    @property
    def owner_chars(self) -> int:
        return sum(nonspace_length(line) for line in self.owner)


def balanced(points: list[Point]) -> list[float]:
    """Each point's weight over its contact's total, so that each contact counts the same."""
    totals: dict[str, float] = defaultdict(float)
    for p in points:
        totals[p.contact] += p.weight
    return [p.weight / totals[p.contact] for p in points]


def style(points: list[Point]) -> dict:
    answered = [p for p in points if p.answered and p.owner]
    w = balanced(answered)
    question = compared(
        [float(any(c in "".join(p.lines) for c in "？?")) for p in answered],
        [float(any(c in "".join(p.owner) for c in "？?")) for p in answered],
        w,
    )
    emoji = compared(
        [float(bool(EMOJI.search("".join(p.lines)))) for p in answered],
        [float(bool(EMOJI.search("".join(p.owner)))) for p in answered],
        w,
    )

    def share(lines: list[str], name: str) -> float:
        return sum(name in marks(line) for line in lines) / len(lines)

    by_mark = {
        name: compared([share(p.lines, name) for p in answered], [share(p.owner, name) for p in answered], w)
        for name in MARK_NAMES
    }
    diffs = [m["diff"] for m in by_mark.values() if m["diff"] is not None]
    return {
        "replies": len(answered),
        "question_share": question,
        "emoji_share": emoji,
        "marks": by_mark,
        "marks_mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "skeleton_c2st_auc": c2st(
            [skeleton(p.lines) for p in answered],
            [skeleton(p.owner) for p in answered],
            [p.contact for p in answered],
        ),
        "chrf": mean([chrf("\n".join(p.lines), "\n".join(p.owner)) for p in answered], w),
    }


def length(points: list[Point]) -> dict:
    answered = [p for p in points if p.answered and p.owner]
    w = balanced(answered)
    capped = [
        (
            p,
            frequency.CHAR_CAPS[p.record["shape_drawn"]["bucket"]],
            frequency.COUNT_CAPS[p.record["shape_drawn"]["count"]],
        )
        for p in answered
        if p.record.get("shape_drawn")
    ]
    capped = [(p, chars, count) for p, chars, count in capped if chars is not None or count is not None]
    followed = [
        float((chars is None or p.chars <= chars) and (count is None or len(p.lines) <= count))
        for p, chars, count in capped
    ]
    over = [(p, chars) for p, chars, _ in capped if chars is not None]
    longer = [(p, chars) for p, chars in over if p.chars > chars]
    return {
        "replies": len(answered),
        "chars": {
            "clone": mean([p.chars for p in answered], w),
            "owner": mean([p.owner_chars for p in answered], w),
            "wasserstein": round(
                wasserstein([p.chars for p in answered], w, [p.owner_chars for p in answered], w), 4
            )
            if answered
            else None,
        },
        "messages": {
            "clone": mean([len(p.lines) for p in answered], w),
            "owner": mean([len(p.owner) for p in answered], w),
            "wasserstein": round(
                wasserstein([len(p.lines) for p in answered], w, [len(p.owner) for p in answered], w), 4
            )
            if answered
            else None,
        },
        "this_time_followed": mean(followed, balanced([p for p, _, _ in capped])),
        "over_cap": mean([float(p.chars > c) for p, c in over], balanced([p for p, _ in over])),
        "over_cap_owner_too": mean(
            [float(p.owner_chars > c) for p, c in longer], balanced([p for p, _ in longer])
        ),
    }


def tools(points: list[Point], labels: dict) -> dict:
    def lookups(p: Point) -> int:
        return sum(call["name"] in LOOKUPS for call in p.record["tools"])

    by_kind = {}
    for name, kind in (("needs_info", True), ("no_info", False)):
        found = [
            p
            for p in points
            if p.record["point"] in labels and labels[p.record["point"]]["needs_owner_info"] is kind
        ]
        w = balanced(found)
        by_kind[name] = {
            "points": len(found),
            "lookup_rate": mean([float(lookups(p) > 0) for p in found], w),
            "lookups_per_reply": mean([lookups(p) for p in found], w),
        }
    w = balanced(points)
    usage = {
        key: mean([p.record["usage"].get(key) or 0 for p in points], w)
        for key in ("calls", "prompt_tokens", "cached_tokens", "completion_tokens", "total_tokens")
    }
    return {**by_kind, "per_reply": usage}


def outcomes(points: list[Point]) -> dict:
    w = balanced(points)
    return {
        "points": len(points),
        "handed_to_owner": mean([float(p.record["decision"] == "hand_to_owner") for p in points], w),
        "failed": mean([float(p.record["status"] == "failed") for p in points], w),
        "held_for_owner": mean(
            [
                float(p.record["decision"] == "reply" and p.record["status"] == "pending_approval")
                for p in points
            ],
            w,
        ),
    }


def report(run_dir: Path) -> dict:
    """The scorecard. Items of a set are worked out on its points when the run answered them all, else on every
    point the run answered, each weighing the same; `on` says which."""
    run_dir = Path(run_dir)
    manifest = secure_storage.read_json(run_dir / runner.MANIFEST)
    records = secure_storage.read_json(run_dir / runner.POINTS)
    set_path = Path(manifest["set"]["path"])
    replay_set = sets.load(set_path)
    if sets.file_digest(set_path) != manifest["set"]["sha256"]:
        raise sets.ReplaySetError("回放集在这次运行之后改过了")
    by_id = {p["id"]: p for p in replay_set["points"]}
    answered = {r["point"] for r in records}

    def on(name: str, weights: dict[str, float]) -> tuple[str, list[Point]]:
        found = []
        covered = bool(weights) and set(weights) <= answered
        for record in records:
            if covered and record["point"] not in weights:
                continue
            point = Point(record, replay_set, by_id[record["point"]])
            point.weight = weights[record["point"]] if covered else 1.0
            found.append(point)
        return (name if covered else "run"), found

    style_on, compared_points = on("comparison", {c["id"]: c["weight"] for c in replay_set["comparison"]})
    length_on, in_a_row = on("continuous", dict.fromkeys(replay_set["continuous"], 1.0))
    return {
        "run": str(run_dir),
        "prompt_version": manifest["prompt_version"],
        "points": len(records),
        "outcomes": {"on": style_on, **outcomes(compared_points)} if compared_points else None,
        "style": {"on": style_on, **style(compared_points)} if compared_points else None,
        "length": {"on": length_on, **length(in_a_row)} if in_a_row else None,
        "tools": {"on": style_on, **tools(compared_points, replay_set["labels"])}
        if compared_points
        else None,
    }
