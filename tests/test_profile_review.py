import json
import re

import pytest
from fastapi.testclient import TestClient

from tests.profile_data import write_run
from weclone.data.agent import conclusions
from weclone.data.agent import profile_pipeline as pipeline
from weclone.server.profile_review import DEFAULT_STATIC_DIR, ReviewStore, create_app


def test_bundled_frontend_assets_exist():
    index = (DEFAULT_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    referenced = re.findall(r'(?:src|href)="\./(assets/[^"]+)"', index)
    assert referenced
    assert [name for name in referenced if not (DEFAULT_STATIC_DIR / name).is_file()] == []


def profile(*facts):
    """A profile of dimension 8 whose facts sit in their topics in the order given. Each fact is (key, topic, attr,
    value, memory keys); a memory key's session key is its first letter."""
    topics: dict[str, dict[str, list[int]]] = {}
    for index, (_, topic, attr, _, _) in enumerate(facts):
        topics.setdefault(topic, {}).setdefault(attr, []).append(index)
    sids = sorted({sid for *_, memories in facts for sid in memories})
    return {
        "domains": [],
        "dimensions": [
            {
                "dim": 8,
                "name": "兴趣",
                "groups": [
                    {
                        "name": topic,
                        "items": [{"attr": attr, "fact_indices": indices} for attr, indices in attrs.items()],
                    }
                    for topic, attrs in topics.items()
                ],
            }
        ],
        "facts": [
            {"key": key, "dim": 8, "attr": attr, "value": value, "source_ids": memories, "sensitivity": "normal"}
            for key, _, attr, value, memories in facts
        ],
        "sources": {sid: {"id": sid, "content": f"{sid} 来源", "sample": sid[0]} for sid in sids},
    }


RUN = profile(
    ("run", "运动", "运动偏好", "喜欢跑步", ["a1"]),
    ("swim", "运动", "运动偏好", "喜欢游泳", ["b1"]),
    ("read", "阅读", "阅读偏好", "喜欢科幻小说", ["c1"]),
)


@pytest.fixture
def setup(tmp_path, storage):
    storage()
    write_run(pipeline.RUNS_DIR / "20260101_000000", RUN)
    client = TestClient(create_app(static_dir=tmp_path / "no-static"))
    client.headers["X-WeClone-Request"] = "1"
    password = {"password": "review-test", "confirmation": "review-test"}
    assert client.post("/api/auth/setup", json=password).status_code == 200
    return client


def facts(client):
    return client.get("/api/profile").json()["facts"]


def by_key(client):
    return {fact["id"]: fact for fact in facts(client)}


def review(client, items, status):
    return client.post(
        "/api/reviews/batch",
        json={"items": [{"id": item["id"], "version": item["version"]} for item in items], "status": status},
    )


def edit(client, fact, **changes):
    payload = {key: fact[key] for key in ("value", "attr", "group_id", "version")}
    payload.update(changes)
    return client.patch(f"/api/facts/{fact['id']}", json=payload)


def rebuild(client, name, data):
    """A later build with `data` as its profile, opened on the page."""
    write_run(pipeline.RUNS_DIR / name, data)
    assert client.put("/api/run", json={"name": name}).status_code == 200


def test_export_leaves_out_rejected_facts_and_run_stays_unwritten(setup):
    client = setup
    source = pipeline.RUNS_DIR / "20260101_000000" / pipeline.PROFILE_FILE
    original = source.read_bytes()
    first, second, third = facts(client)
    assert first["node_id"] == second["node_id"]
    assert (first["id"], first["version"], first["change"]) == ("run", 0, "same")
    assert len(client.get("/api/avatar-profile").json()["facts"]) == 3
    assert review(client, [first], "approved").status_code == 200
    assert review(client, [third], "rejected").status_code == 200
    avatar = client.get("/api/avatar-profile?download=true")
    assert "attachment" in avatar.headers["content-disposition"]
    assert avatar.headers["cache-control"] == "no-store"
    exported = avatar.json()
    assert [f["value"] for f in exported["facts"]] == ["喜欢跑步", "喜欢游泳"]
    assert set(exported["sources"]) == {"a1", "b1"}
    assert exported["dimensions"][0]["groups"][0]["items"][0]["fact_indices"] == [0, 1]
    assert len(exported["dimensions"][0]["groups"]) == 1
    assert "original" not in exported["facts"][0]
    assert exported["facts"][0]["sensitivity"] == "normal"
    assert source.read_bytes() == original
    assert sorted(path.name for path in source.parent.iterdir()) == ["profile_hierarchy.json"]
    restarted = TestClient(create_app())
    restarted.cookies.update(client.cookies)
    restarted.headers["X-WeClone-Request"] = "1"
    assert facts(restarted) == facts(client)


def test_the_owner_reads_and_writes_facts_in_the_first_person(setup):
    client = setup
    first = facts(client)[0]
    # The page shows the marks as 我, and sends the text back that way.
    written = edit(client, first, value="我常说“我行”，妈妈说“我不信”").json()
    assert written["value"] == "<我>常说“我行”，妈妈说“我不信”"
    kept = edit(client, written, value="我常说“我行”，妈妈说“我不信”").json()
    assert kept["version"] == written["version"]
    assert "<我>" not in client.get("/api/avatar-profile").text
    added = {"value": "我喜欢写自我总结", "attr": "习惯", "group_id": first["group_id"]}
    assert client.post("/api/facts", json=added).json()["value"] == "<我>喜欢写自我总结"


def test_saving_a_change_adopts_and_keeps_original(setup):
    client = setup
    first = facts(client)[0]
    review(client, [first], "rejected")
    first = facts(client)[0]
    same = edit(client, first).json()
    assert same["status"] == "rejected" and same["version"] == first["version"]
    changed = edit(client, first, value="喜欢短途徒步").json()
    assert changed["status"] == "approved"
    assert changed["original"]["value"] == "喜欢跑步"
    assert changed["source_ids"] == ["a1"]
    assert client.get("/api/avatar-profile").json()["facts"][0]["value"] == "喜欢短途徒步"
    history = client.get(f"/api/facts/{first['id']}/history").json()
    assert len(history) == 2
    assert history[0]["before"]["value"] == "喜欢跑步"
    assert history[0]["after"]["value"] == "喜欢短途徒步"
    # Writing the machine version back is approving it, with no edit kept.
    restored = edit(client, changed, value="喜欢跑步").json()
    assert (restored["value"], restored["status"]) == ("喜欢跑步", "approved")
    with conclusions.connect() as db:
        row = db.execute("SELECT attr, value FROM fact_reviews WHERE fact_key='run'").fetchone()
    assert tuple(row) == (None, None)


def test_move_and_rename_only_one_fact(setup):
    client = setup
    first, second, third = facts(client)
    moved = edit(client, first, attr="新属性", group_id=third["group_id"]).json()
    assert moved["group_id"] == third["group_id"]
    assert moved["node_id"] != second["node_id"]
    assert facts(client)[1] == second
    # Moving back to an existing attribute lands on that node.
    moved_back = edit(client, moved, attr=second["attr"], group_id=second["group_id"]).json()
    assert moved_back["node_id"] == second["node_id"]


def test_batch_conflict_is_atomic_and_stale_edit_rejected(setup):
    client = setup
    first, second, _ = facts(client)
    review(client, [second], "rejected")
    conflict = review(client, [first, second], "approved")
    assert conflict.status_code == 409 and conflict.json()["code"] == "batch_changed"
    assert [f["status"] for f in facts(client)][:2] == ["pending", "rejected"]
    assert client.get(f"/api/facts/{first['id']}/history").json() == []
    stale = edit(client, second, value="过期页面修改")
    assert stale.status_code == 409 and stale.json()["code"] == "fact_changed"
    assert facts(client)[1]["value"] == second["value"]
    duplicate = review(client, [first, first], "approved")
    assert duplicate.status_code == 422 and duplicate.json()["code"] == "duplicate_facts"


def test_manual_fact_and_direct_dimension_export(setup):
    client = setup
    payload = {"value": "偏好手工制作", "attr": "手作", "group_id": "dimension:8"}
    created = client.post("/api/facts", json=payload)
    assert created.status_code == 201
    manual = created.json()
    assert manual["origin"] == "manual" and manual["source_ids"] == []
    assert manual["status"] == "approved" and "change" not in manual
    review(client, facts(client)[:3], "rejected")
    avatar = client.get("/api/avatar-profile").json()
    assert avatar["sources"] == {}
    assert avatar["dimensions"][0]["groups"][0]["items"][0]["fact_indices"] == [0]
    assert avatar["facts"][0]["value"] == payload["value"]


def test_validation_and_reversing_decision(setup):
    client = setup
    first = facts(client)[0]
    assert edit(client, first, value="  ").status_code == 422
    assert edit(client, first, group_id=first["node_id"]).status_code == 422
    assert edit(client, first, source_ids=[]).status_code == 422
    for status in ("approved", "rejected", "pending", "approved"):
        assert review(client, [facts(client)[0]], status).status_code == 200
        assert facts(client)[0]["status"] == status
    assert len(facts(client)) == 3


def test_conclusions_follow_facts_into_a_new_run(setup):
    client = setup
    old = by_key(client)
    review(client, [old["run"]], "approved")
    edit(client, old["swim"], value="喜欢自由泳")
    review(client, [old["read"]], "rejected")
    groups = {fact["id"]: fact["group_id"] for fact in facts(client)}
    rebuild(
        client,
        "20260102_000000",
        profile(
            ("run", "运动", "运动偏好", "喜欢跑步", ["a1", "a2"]),
            ("swim", "运动", "运动偏好", "喜欢游泳", ["b1"]),
            ("read", "阅读", "阅读偏好", "喜欢硬科幻", ["c1"]),
        ),
    )
    new = by_key(client)
    # Approved and unchanged, edited and unchanged, rejected without new evidence: all stay decided.
    assert (new["run"]["status"], new["run"].get("outdated")) == ("approved", None)
    assert (new["swim"]["value"], new["swim"]["status"]) == ("喜欢自由泳", "approved")
    assert (new["read"]["value"], new["read"]["status"]) == ("喜欢硬科幻", "rejected")
    assert {fact["id"]: fact["group_id"] for fact in facts(client)} == groups
    assert client.get("/api/run").json()["reviewed_at"]
    assert all("reviewed_at" not in run for run in client.get("/api/runs").json())


def test_changed_facts_ask_again(setup):
    client = setup
    old = by_key(client)
    review(client, [old["run"]], "approved")
    edit(client, old["swim"], value="喜欢自由泳")
    review(client, [old["read"]], "rejected")
    rebuild(
        client,
        "20260102_000000",
        profile(
            ("run", "运动", "运动偏好", "喜欢长跑", ["a1"]),
            ("swim", "运动", "运动偏好", "喜欢蛙泳", ["b1"]),
            ("read", "阅读", "阅读偏好", "喜欢科幻小说", ["c1", "c2"]),
        ),
    )
    new = by_key(client)
    # Approved as the machine wrote it: the new version, to check again.
    assert (new["run"]["value"], new["run"]["status"], new["run"]["outdated"]) == ("喜欢长跑", "pending", True)
    assert "suggestion" not in new["run"]
    # Edited: the owner's words stay, with the new version beside them.
    assert (new["swim"]["value"], new["swim"]["status"], new["swim"]["outdated"]) == ("喜欢自由泳", "pending", True)
    assert new["swim"]["suggestion"] == {"attr": "运动偏好", "value": "喜欢蛙泳"}
    # Rejected, with evidence it had not been rejected on.
    assert (new["read"]["status"], new["read"]["outdated"]) == ("pending", True)
    # Taking the new version, keeping the edit, and approving as it stands each settle the fact.
    taken = edit(client, new["swim"], **new["swim"]["suggestion"]).json()
    assert (taken["value"], taken["status"]) == ("喜欢蛙泳", "approved")
    assert "outdated" not in taken and "suggestion" not in taken
    review(client, [new["run"]], "approved")
    kept = edit(client, new["read"]).json()
    assert (kept["status"], kept.get("outdated")) == ("approved", None)
    assert [fact.get("outdated") for fact in facts(client)] == [None, None, None]


def test_conclusions_of_absent_facts_wait_for_them(setup):
    client = setup
    old = by_key(client)
    review(client, [old["read"]], "rejected")
    created = client.post("/api/facts", json={"value": "常去书店", "attr": "书店", "group_id": old["read"]["group_id"]})
    rebuild(client, "20260102_000000", profile(("run", "运动", "运动偏好", "喜欢跑步", ["a1"])))
    shown = facts(client)
    assert [fact["id"] for fact in shown] == ["run", created.json()["id"]]
    # The topic the hand-written fact sits in is made again by name, with the same id.
    assert shown[1]["group_id"] == old["read"]["group_id"]
    location = next(loc for loc in client.get("/api/profile").json()["locations"] if loc["id"] == shown[1]["group_id"])
    assert (location["name"], location["parent_id"]) == ("阅读", "dimension:8")
    assert client.delete("/api/runs/20260101_000000").status_code == 200
    rebuild(client, "20260103_000000", RUN)
    assert by_key(client)["read"]["status"] == "rejected"


def test_domain_metadata_only_in_review_profile(tmp_path, storage):
    storage()
    data = {
        "domains": [
            {
                "name": "兴趣",
                "description": "<我>的爱好。",
                "topics": [{"name": "运动", "fact_indices": [0]}, {"name": "阅读", "fact_indices": [1]}],
            }
        ],
        "dimensions": [
            {
                "dim": 8,
                "name": "兴趣与偏好",
                "groups": [
                    {
                        "name": "兴趣",
                        "items": [
                            {"name": "运动", "items": [{"attr": "运动偏好", "fact_indices": [0]}]},
                            {"name": "阅读", "items": [{"attr": "阅读偏好", "fact_indices": [1]}]},
                        ],
                    }
                ],
            }
        ],
        "facts": [{"dim": 8, "attr": "运动偏好", "value": "喜欢跑步"}, {"dim": 8, "attr": "阅读偏好", "value": "喜欢科幻"}],
        "sources": {},
    }
    store = ReviewStore(write_run(tmp_path / "run", data))
    assert store.profile()["domains"] == [{"name": "兴趣", "description": "<我>的爱好。", "topics": ["运动", "阅读"]}]
    assert "domains" not in store.profile(export=True)


def test_invalid_profile_is_refused(tmp_path, storage):
    storage()
    data = {
        "domains": [],
        "dimensions": [{"dim": 8, "name": "兴趣", "groups": []}],
        "facts": [{"value": "未挂载"}],
        "sources": {},
    }
    run = write_run(tmp_path / "run", data)
    with pytest.raises(ValueError, match="every fact"):
        ReviewStore(run).profile()
    data["facts"] = []
    write_run(run, data)
    assert ReviewStore(run).profile()["facts"] == []
    path = run / pipeline.PROFILE_FILE
    unkeyed = {**json.loads(path.read_text()), "facts": [{"value": "x"}]}
    unkeyed["dimensions"][0]["groups"] = [{"name": "t", "items": [{"attr": "a", "fact_indices": [0]}]}]
    path.write_text(json.dumps(unkeyed))
    with pytest.raises(ValueError, match="fact key"):
        ReviewStore(run).profile()
