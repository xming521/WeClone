from weclone.data.agent import fact_keys


def fact(dim, attr, value, source_ids, key=None):
    row = {"dim": dim, "attr": attr, "value": value, "source_ids": source_ids}
    return row if key is None else {**row, "key": key}


def sources(sessions):
    """Memories by memory key, given each memory's session as memory key → session key."""
    return {key: {"id": key, "sample": session} for key, session in sessions.items()}


SESSIONS = {"m1": "s1", "m2": "s1", "m3": "s2", "m4": "s3", "m5": "s4"}


def previous(*facts):
    return {"sources": sources(SESSIONS), "facts": list(facts)}


def assigned(facts, before, reviews=()):
    return [
        (row["key"], row["change"])
        for row in fact_keys.assign(facts, sources(SESSIONS), before, list(reviews))
    ]


def test_the_same_evidence_keeps_the_key_whatever_the_wording():
    before = previous(fact(5, "爱好", "郊游", ["m1", "m2"], "k1"), fact(5, "爱好", "潜水", ["m3"], "k2"))
    facts = [fact(5, "爱好", "潜水", ["m3"]), fact(5, "爱好", "周末郊游", ["m2", "m1"])]
    assert assigned(facts, before) == [("k2", "same"), ("k1", "changed")]


def test_overlapping_evidence_keeps_the_key_only_when_half_of_it_is_shared():
    before = previous(
        fact(5, "爱好", "郊游", ["m1", "m2", "m3"], "k1"), fact(6, "关系", "同学", ["m1", "m2"], "k2")
    )
    facts = [fact(5, "爱好", "郊游", ["m1", "m2"]), fact(6, "关系", "同学", ["m2", "m4", "m5"])]
    [(first, change), (second, other)] = assigned(facts, before)
    assert (first, change) == ("k1", "same")
    # m2 is a quarter of {m1, m2, m4, m5}; the sessions s1 and s3, s4 share a third.
    assert second not in {"k1", "k2"} and other == "new"


def test_a_fact_split_in_two_hands_its_key_to_the_closer_half():
    before = previous(fact(5, "计划", "周末郊游并学潜水", ["m1", "m2", "m3", "m4"], "k1"))
    split = [fact(5, "爱好", "学潜水", ["m3", "m4"]), fact(5, "计划", "周末郊游", ["m1", "m2"])]
    [(first, _), (second, change)] = assigned(split, before)
    # Both halves share half the evidence; the one of the same attribute keeps the key.
    assert second == "k1" and change == "changed" and first != "k1"
    split = [fact(5, "计划", "学潜水", ["m3", "m4"]), fact(5, "计划", "周末郊游", ["m1", "m2"])]
    [(first, _), (second, _)] = assigned(split, before)
    # Of the same attribute too, the value that reads more alike keeps it.
    assert second == "k1" and first != "k1"
    split = [fact(5, "计划", "周末郊游", ["m1", "m2", "m3"]), fact(5, "计划", "周末郊游", ["m4"])]
    [(first, _), (second, _)] = assigned(split, before)
    assert first == "k1" and second != "k1"


def test_facts_merged_into_one_keep_one_of_their_keys():
    before = previous(
        fact(5, "爱好", "潜水", ["m3", "m4"], "k1"), fact(5, "计划", "周末郊游", ["m1", "m2"], "k2")
    )
    [(key, change)] = assigned([fact(5, "计划", "周末郊游，学潜水", ["m1", "m2", "m3", "m4"])], before)
    assert (key, change) == ("k2", "changed")


def test_facts_whose_memories_were_extracted_anew_match_by_their_sessions():
    before = previous(fact(5, "爱好", "郊游", ["m1", "m2"], "k1"), fact(5, "爱好", "潜水", ["m3"], "k2"))
    # Read again, the same chats gave other memories.
    now = {**SESSIONS, "n1": "s1", "n2": "s2", "n3": "s3"}
    facts = [
        fact(5, "爱好", "潜水", ["n2"]),
        fact(5, "爱好", "郊游", ["n1"]),
        fact(5, "爱好", "读书", ["n3"]),
    ]
    result = fact_keys.assign(facts, sources(now), before, [])
    assert [(row["key"], row["change"]) for row in result[:2]] == [("k2", "same"), ("k1", "same")]
    assert result[2]["key"] not in {"k1", "k2"} and result[2]["change"] == "new"


def test_memory_keys_pair_before_session_keys_and_each_key_is_taken_once():
    before = previous(fact(5, "爱好", "郊游", ["m1"], "k1"))
    # Both share the session s1 with k1, the second its memory too.
    facts = [
        fact(5, "爱好", "郊游", ["m2"]),
        fact(5, "爱好", "郊游", ["m1"]),
        fact(5, "爱好", "郊游", ["m1"]),
    ]
    keys = [key for key, _ in assigned(facts, before)]
    assert keys[1] == "k1" and keys[0] != "k1" and keys[2] != "k1" and len(set(keys)) == 3


def test_facts_pair_only_within_their_dimension():
    before = previous(fact(5, "爱好", "郊游", ["m1"], "k1"))
    [(key, change)] = assigned([fact(4, "习惯", "郊游", ["m1"])], before)
    assert key != "k1" and change == "new"


def test_a_reviewed_fact_missing_from_the_previous_version_still_lends_its_key():
    review = {
        "key": "r1",
        "dim": 5,
        "attr": "爱好",
        "value": "郊游",
        "memory_keys": ["m1"],
        "session_keys": ["s1"],
    }
    # One the previous version has is taken from it, not from the review.
    stale = {**review, "key": "k1", "memory_keys": ["m5"], "session_keys": ["s4"]}
    before = previous(fact(5, "爱好", "潜水", ["m3"], "k1"))
    facts = [fact(5, "爱好", "郊游", ["m1"]), fact(5, "爱好", "潜水", ["m3"])]
    assert assigned(facts, before, [review, stale]) == [("r1", "new"), ("k1", "same")]
    # With no previous version at all.
    assert assigned(facts[:1], None, [review]) == [("r1", "new")]
