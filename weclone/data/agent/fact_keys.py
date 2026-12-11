"""Fact keys: which fact of the previous version, or of the owner's conclusions, a newly organized fact continues.

A fact is known by its evidence, the memories it was summarized from, since its wording may change from one build to
the next. Within each dimension, new facts are paired one to one with the candidates whose evidence overlaps theirs
most, by the Jaccard index, a pair needing the evidence they share to be at least half of all of theirs. Facts left
over are paired again by the sessions their memories come from, which still match when the same chats yield other
memories. A paired fact keeps the candidate's key, so the owner's conclusions about it hold; the rest get new keys.
"""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from fractions import Fraction
from uuid import uuid4


def candidates(previous: dict | None, reviews: list[dict]) -> list[dict]:
    """The facts a new fact may continue: those of the previous version's organized memories, then the reviewed facts
    it does not have, each with its memory and session keys."""
    found = []
    if previous is not None:
        sessions = {key: source["sample"] for key, source in previous["sources"].items()}
        for fact in previous["facts"]:
            found.append(
                {
                    "key": fact["key"],
                    "dim": fact["dim"],
                    "attr": fact["attr"],
                    "value": fact["value"],
                    "memory_keys": set(fact["source_ids"]),
                    "session_keys": {sessions[key] for key in fact["source_ids"] if key in sessions},
                }
            )
    known = {candidate["key"] for candidate in found}
    found += [
        {**review, "memory_keys": set(review["memory_keys"]), "session_keys": set(review["session_keys"])}
        for review in reviews
        if review["key"] not in known
    ]
    return found


def pair(new: list[tuple[set, dict]], old: list[tuple[set, dict]]) -> dict[int, int]:
    """One-to-one pairs of new and old facts, by index, given each with its evidence. Pairs are taken by Jaccard index,
    highest first, then by the same attribute, then by how much of the value reads alike. Only pairs that share any
    evidence are scored."""
    holders = defaultdict(list)
    for j, (evidence, _) in enumerate(old):
        for item in evidence:
            holders[item].append(j)
    scored = []
    for i, (evidence, fact) in enumerate(new):
        shared = Counter(j for item in evidence for j in holders[item])
        for j, common in shared.items():
            union = len(evidence) + len(old[j][0]) - common
            if 2 * common < union:
                continue
            other = old[j][1]
            alike = SequenceMatcher(None, fact["value"], other["value"], autojunk=False).ratio()
            scored.append((-Fraction(common, union), fact["attr"] != other["attr"], -alike, i, j))
    scored.sort()
    pairs, taken = {}, set()
    for *_, i, j in scored:
        if i not in pairs and j not in taken:
            pairs[i] = j
            taken.add(j)
    return pairs


def assign(
    facts: list[dict], sources: dict[str, dict], previous: dict | None, reviews: list[dict]
) -> list[dict]:
    """The facts, each with its fact key and how it changed from the previous version: new when the previous version
    has no fact of its key, same when that fact has its attribute and value, changed otherwise. `sources` are this
    build's memories by memory key, `previous` the previous version's organized memories, `reviews` the reviewed
    facts as conclusions.review_candidates() gives them."""
    olds = candidates(previous, reviews)
    keys: dict[int, str] = {}
    for dim in sorted({fact["dim"] for fact in facts}):
        new = [i for i, fact in enumerate(facts) if fact["dim"] == dim]
        old = [j for j, candidate in enumerate(olds) if candidate["dim"] == dim]
        for evidence in ("memory_keys", "session_keys"):
            used = set(keys.values())
            left_new = [i for i in new if i not in keys]
            left_old = [j for j in old if olds[j]["key"] not in used]
            pairs = pair(
                [(fact_evidence(facts[i], sources, evidence), facts[i]) for i in left_new],
                [(olds[j][evidence], olds[j]) for j in left_old],
            )
            keys.update((left_new[a], olds[left_old[b]]["key"]) for a, b in pairs.items())
    before = {fact["key"]: fact for fact in (previous or {}).get("facts", [])}
    result = []
    for i, fact in enumerate(facts):
        key = keys.get(i) or str(uuid4())
        old = before.get(key)
        if old is None:
            change = "new"
        elif (old["attr"], old["value"]) == (fact["attr"], fact["value"]):
            change = "same"
        else:
            change = "changed"
        result.append({**fact, "key": key, "change": change})
    return result


def fact_evidence(fact: dict, sources: dict[str, dict], evidence: str) -> set[str]:
    if evidence == "memory_keys":
        return set(fact["source_ids"])
    return {sources[key]["sample"] for key in fact["source_ids"]}
