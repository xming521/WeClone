import hashlib
import json
from datetime import timezone

import pytest

from tests import harness_data
from tests.harness_data import KEYS, write_run
from weclone.data.agent import conclusions
from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.agent import visibility
from weclone.harness import knowledge, prompt
from weclone.harness.characters import create_character
from weclone.harness.db import HarnessStore
from weclone.utils import secure_storage

NOW = "2026-01-01T00:00:00.000+00:00"


@pytest.fixture
def imported(tmp_path, storage):
    storage()
    store = HarnessStore(tmp_path / "harness")
    with store.connect() as db:
        character = create_character(db, "B", NOW)
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    report = knowledge.import_run(store, run, character["id"], timezone.utc, NOW, registry)
    return store, character["id"], run, registry, report


def library(store, character_id):
    with store.connect(write=False) as db:
        return knowledge.Libraries(store).active(db, character_id)


def by_key(found):
    return {fact.key: fact for fact in found}


def test_importing_a_run_twice_gives_the_same_library(imported):
    store, character_id, run, registry, report = imported
    path = store.snapshots_dir / f"{report['snapshot_id']}.sqlite3"
    first = path.read_bytes()
    again = knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    assert again["snapshot_id"] == report["snapshot_id"] and path.read_bytes() == first
    assert report["facts"] == 5 and report["records"] == 6 and report["facts_by_level"]["sensitive"] == 1
    assert "北京" not in json.dumps(report, ensure_ascii=False)
    with store.connect(write=False) as db:
        rows = db.execute("SELECT status FROM knowledge_snapshots").fetchall()
    assert [row["status"] for row in rows] == ["active"]


def test_contacts_become_placeholders_and_render_per_conversation(imported):
    store, character_id, *_ = imported
    facts = by_key(knowledge.facts(library(store, character_id)))
    stingy = facts["f-stingy"]
    # The P id and the owner's remark after it both go.
    assert stingy.value == f"<我>觉得{knowledge.placeholder(KEYS['P1'])}很抠门"
    assert knowledge.render(stingy.value, KEYS["P1"]) == "你觉得对方很抠门"
    assert knowledge.render(stingy.value, KEYS["P2"]) == "你觉得某人很抠门"
    assert stingy.sources == (KEYS["P2"],) and stingy.mentions == (KEYS["P1"],)
    lib = library(store, character_id)
    (record,) = lib.query("SELECT content FROM records WHERE record_key='ES1'")
    assert knowledge.render(record["content"], KEYS["P1"]) == "对方和你聊了泰山日出，你喜欢B站的爬山视频"
    (contact,) = lib.query("SELECT * FROM contacts WHERE contact_id='P1'")
    assert contact["relation"] == "<我>的大学同学，常一起爬山" and contact["relation_label"] == "大学同学"
    assert facts["f-school"].topic == "求学" and facts["f-school"].first_at == "2025-05-01T20:00:00.000+00:00"


def test_a_contact_named_in_an_attribute_becomes_a_placeholder_too(tmp_path, storage, monkeypatch):
    storage()
    named = ("f-foot", 7, "P1（老同学）伤病恢复", "脚伤快好了", ["S2"], "normal", "current", 1, None)
    unknown = ("f-old", 7, "P99伤病经历", "骨折过", ["S3"], "normal", "current", 1, None)
    monkeypatch.setattr(harness_data, "FACTS", [named, unknown])
    store = HarnessStore(tmp_path / "harness")
    with store.connect() as db:
        character_id = create_character(db, "B", NOW)["id"]
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    report = knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    # An id no contact has is counted, so that the import shows it.
    assert report["unresolved_contact_ids"] == 1
    facts = by_key(knowledge.facts(library(store, character_id)))
    foot = facts["f-foot"]
    assert prompt.fact_line(foot, KEYS["P1"], timezone.utc) == "对方伤病恢复：脚伤快好了（截至 2025-05）"
    assert foot.about(KEYS["P1"]) and not foot.about(KEYS["P2"]) and foot.mentions == (KEYS["P1"],)
    assert facts["f-old"].attr == "某人伤病经历"


@pytest.mark.parametrize(
    "tier, viewer, expected",
    [
        ("stranger", None, {"f-school"}),
        ("acquaintance", "P3", {"f-school", "f-hike", "f-job", "f-id"}),
        ("close", "P3", {"f-school", "f-hike", "f-job", "f-stingy", "f-id"}),
        ("self", None, {"f-school", "f-hike", "f-job", "f-stingy", "f-id"}),
        # The source contact sees the private fact told to them; the one it talks about sees it only up to normal.
        ("acquaintance", "P2", {"f-school", "f-hike", "f-job", "f-stingy"}),
        ("close", "P1", {"f-school", "f-hike", "f-job"}),
    ],
)
def test_visibility_by_tier_source_and_mention(imported, tier, viewer, expected):
    store, character_id, *_ = imported
    cap = visibility.TIER_CAPS[tier]
    viewer_key = KEYS[viewer] if viewer else None
    shown = {f.key for f in knowledge.facts(library(store, character_id)) if f.visible(cap, viewer_key, NOW)}
    assert shown == expected


def test_a_fact_from_several_chats_follows_the_tier_even_for_its_sources():
    a, b = KEYS["P1"], KEYS["P2"]
    assert visibility.visible(level="private", cap="normal", sources=[a], viewer=a)
    assert not visibility.visible(level="private", cap="normal", sources=[a, b], viewer=a)
    assert visibility.visible(level="private", cap="private", sources=[a, b], viewer=a)
    # A source that the fact also mentions gets the mention's cap.
    assert not visibility.visible(level="private", cap="private", sources=[a, b], mentions=[a], viewer=a)


def test_a_fact_first_seen_later_does_not_exist_yet(imported):
    store, character_id, *_ = imported
    facts = by_key(knowledge.facts(library(store, character_id)))
    assert facts["f-job"].visible("sensitive", None, "2025-06-01T22:00:00.000+00:00") is False
    assert facts["f-job"].visible("sensitive", None, "2025-06-01T22:00:01.000+00:00") is True


def test_the_owners_conclusions_are_read_at_every_use(imported):
    store, character_id, *_ = imported
    with conclusions.connect() as db:
        for key, status, value in (
            ("f-school", "approved", "<我>在上海读研究生"),
            ("f-job", "rejected", None),
        ):
            db.execute(
                "INSERT INTO fact_reviews VALUES (?, 1, ?, ?, ?, NULL, ?, ?, ?, '[]', 1, ?)",
                (
                    key,
                    status,
                    "教育" if value else None,
                    value,
                    "教育" if value else "求职",
                    "<我>在北京读研究生" if value else "<我>最近在找工作",
                    json.dumps(["S1" if value else "S4"]),
                    NOW,
                ),
            )
        db.execute(
            "INSERT INTO manual_facts VALUES ('m1', 1, '[1, \"生活\", \"爱好\"]', '爱好', '<我>喜欢下棋', 'approved', 1, ?)",
            (NOW,),
        )
    facts = by_key(knowledge.facts(library(store, character_id)))
    assert facts["f-school"].value == "<我>在上海读研究生" and facts["f-school"].status == "approved"
    assert not facts["f-job"].visible("sensitive", None, NOW)
    # A fact added by hand has no privacy level yet, so only the owner sees it.
    assert facts["m1"].visible("sensitive", None, NOW) and not facts["m1"].visible("private", None, NOW)


def test_a_run_of_only_the_chat_snapshot_imports(tmp_path, storage):
    storage()
    store = HarnessStore(tmp_path / "harness")
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry, people_only=True)
    report = knowledge.import_run(store, run, "c1", timezone.utc, NOW, registry, new_name="B")
    assert report["facts"] == 0 and report["episodes"] == 5
    assert knowledge.facts(library(store, "c1")) == []


def test_a_failed_check_leaves_no_file_and_the_active_library(imported, tmp_path):
    store, character_id, run, registry, report = imported
    labels = secure_storage.read_json(run / "memory_organization" / "classifications.json")
    secure_storage.write_json(run / "memory_organization" / "classifications.json", labels[:-1])
    with pytest.raises(knowledge.LibraryError, match="覆盖"):
        knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    assert [p.name for p in store.snapshots_dir.iterdir()] == [f"{report['snapshot_id']}.sqlite3"]
    assert library(store, character_id).snapshot_id == report["snapshot_id"]


def test_in_encrypted_mode_the_library_is_ciphertext(tmp_path, storage):
    storage("encrypted")
    secure_storage.ensure_initialized("knowledge-test")
    try:
        store = HarnessStore(tmp_path / "harness")
        registry = tmp_path / "contacts.json"
        run = write_run(tmp_path / "run", registry)
        report = knowledge.import_run(store, run, "c1", timezone.utc, NOW, registry, new_name="B")
        stored = secure_storage.encrypted_path(store.snapshots_dir / f"{report['snapshot_id']}.sqlite3")
        assert (
            stored.read_bytes().startswith(secure_storage.MAGIC)
            and "北京".encode() not in stored.read_bytes()
        )
        assert by_key(knowledge.facts(library(store, "c1")))["f-school"].attr == "教育"
    finally:
        secure_storage.lock()


def test_a_run_of_another_format_is_not_imported(tmp_path, storage):
    storage()
    run = write_run(tmp_path / "run", tmp_path / "contacts.json")
    path = run / "memory_organization" / "organized_memories.json"
    secure_storage.write_json(path, {**secure_storage.read_json(path), "format": pipeline.PROFILE_FORMAT - 1})
    with pytest.raises(knowledge.LibraryError, match="重新构建"):
        knowledge.build_library(run, "c1", timezone.utc, tmp_path / "contacts.json")


def test_the_people_of_a_record_leave_out_the_two_who_chat(tmp_path, storage):
    storage()
    registry = tmp_path / "contacts.json"
    run = write_run(tmp_path / "run", registry)
    path = run / "memory_organization" / "records.json"
    records = secure_storage.read_json(path)
    next(r for r in records if r["id"] == "S2")["people"] = [
        "<我>",
        "<对方>",
        "<我>的导师",
        "<对方>的弟弟",
        "老王",
    ]
    secure_storage.write_json(path, records)
    store = HarnessStore(tmp_path / "harness")
    knowledge.import_run(store, run, "c1", timezone.utc, NOW, registry, new_name="小明")
    [row] = library(store, "c1").query("SELECT people FROM records WHERE record_key='S2'")
    assert json.loads(row["people"]) == ["<我>的导师", f"{knowledge.placeholder(KEYS['P1'])}的弟弟", "老王"]


def rewrite_facts(run, change):
    """Changes the run's organized facts, keeping the profile tree pointing at them."""
    path = run / "memory_organization" / "organized_memories.json"
    organized = secure_storage.read_json(path)
    change({fact["key"]: fact for fact in organized["facts"]})
    secure_storage.write_json(path, organized)
    tree = secure_storage.read_json(run / pipeline.PROFILE_FILE)
    tree["input_sha256"] = hashlib.sha256(secure_storage.read_bytes(path)).hexdigest()
    secure_storage.write_json(run / pipeline.PROFILE_FILE, tree)


def review(key, attr, value, old_attr, old_value, sources):
    with conclusions.connect() as db:
        db.execute(
            "INSERT INTO fact_reviews VALUES (?, 1, 'approved', ?, ?, NULL, ?, ?, ?, '[]', 1, ?)",
            (key, attr, value, old_attr, old_value, json.dumps(sources), NOW),
        )


def test_a_source_another_source_talks_about_is_capped_like_anyone_named(imported):
    store, character_id, run, registry, _ = imported
    rewrite_facts(run, lambda facts: facts["f-stingy"].update(source_ids=["S2", "S3"]))
    knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    stingy = by_key(knowledge.facts(library(store, character_id)))["f-stingy"]
    assert set(stingy.sources) == {KEYS["P1"], KEYS["P2"]} and KEYS["P1"] in stingy.mentions
    close = visibility.TIER_CAPS["close"]
    assert not stingy.visible(close, KEYS["P1"], NOW) and stingy.visible(close, KEYS["P2"], NOW)


def test_the_owners_text_is_templated_and_a_renamed_attribute_keeps_the_librarys(imported):
    store, character_id, *_ = imported
    review(
        "f-stingy",
        "评价",
        "<我>觉得P1（老同学 发小）很抠门",
        "看法",
        "<我>觉得P1（老同学 发小）很抠门",
        ["S3"],
    )
    review(
        "f-hike", "计划", "<我>和P3（球友）、P9（网友）约好周日爬山", "计划", "<我>和P1约好周六去爬山", ["S2"]
    )
    with conclusions.connect() as db:
        db.execute(
            "INSERT INTO manual_facts VALUES ('m1', 1, '[1, \"生活\", \"爱好\"]', '爱好', '<我>常和P2（同事）下棋', "
            "'approved', 1, ?)",
            (NOW,),
        )
    facts = by_key(knowledge.facts(library(store, character_id)))
    assert facts["f-stingy"].attr == "评价" and "老同学" not in facts["f-stingy"].value
    assert knowledge.render(facts["f-hike"].value, KEYS["P3"]) == "你和对方、某人约好周日爬山"
    assert KEYS["P3"] in facts["f-hike"].mentions
    assert knowledge.render(facts["m1"].value, None) == "你常和某人下棋" and facts["m1"].mentions == (
        KEYS["P2"],
    )


def test_an_id_no_contact_has_becomes_someone(imported):
    store, character_id, run, registry, _ = imported
    rewrite_facts(run, lambda facts: facts["f-job"].update(value="<我>和P999（私人备注）都在找工作"))
    report = knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    job = by_key(knowledge.facts(library(store, character_id)))["f-job"]
    assert report["unresolved_contact_ids"] == 1 and job.value == "<我>和某人都在找工作"


def test_a_record_whose_contact_is_not_its_episodes_is_refused(imported):
    store, character_id, run, registry, report = imported
    path = run / "memory_organization" / "records.json"
    records = secure_storage.read_json(path)
    next(r for r in records if r["id"] == "S5")["sample"] = "e1"
    secure_storage.write_json(path, records)
    with pytest.raises(knowledge.LibraryError, match="对不上"):
        knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
    assert library(store, character_id).snapshot_id == report["snapshot_id"]


def test_a_run_up_to_a_cutoff_holds_nothing_after_it(imported):
    store, character_id, run, registry, _ = imported
    path = run / "people" / "manifest.json"
    manifest = secure_storage.read_json(path)
    secure_storage.write_json(path, {**manifest, "cutoff": "2025-06-01T00:00:00"})
    with pytest.raises(knowledge.LibraryError, match="截止日之后"):
        knowledge.import_run(store, run, character_id, timezone.utc, NOW, registry)
