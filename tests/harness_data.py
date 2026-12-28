"""A small build-profile run for the harness tests: three contacts, their chats, memories and facts, written as
build-profile writes them, with no model."""

import hashlib
from pathlib import Path

from weclone.data.agent import profile_pipeline as pipeline
from weclone.data.agent.contacts import contact_key
from weclone.utils import secure_storage

KEYS = {cid: contact_key("csv", f"wxid_{cid.lower()}") for cid in ("P1", "P2", "P3")}

EPISODES = {
    "P1": [
        ("e1", "2025-05-01T20:00:00", [("user", "最近在干嘛"), ("assistant", "在北京读研呢\n天天写论文")]),
        ("e2", "2025-05-02T21:00:00", [("user", "周六去爬山吗"), ("assistant", "去啊\n几点")]),
        ("e3", "2025-05-03T09:00:00", [("user", "泰山日出真好看"), ("assistant", "哈哈哈 下次还去")]),
    ],
    "P2": [("e4", "2025-06-01T22:00:00", [("user", "你那个老同学怎么样"), ("assistant", "他太抠门了")])],
    "P3": [("e5", "2025-06-10T10:00:00", [("user", "身份证号发我一下"), ("assistant", "等下发你")])],
}

# (id, episode, contact, kind, type, content, level, mentions)
RECORDS = [
    ("S1", "e1", "P1", "S", "stable_fact", "<我>在北京读研究生", "public", []),
    ("S2", "e2", "P1", "S", "goal", "<我>和<对方>约好周六去爬山", "normal", []),
    ("ES1", "e3", "P1", "ES", "ES", "<对方>和<我>聊了泰山日出，<我>喜欢B站的爬山视频", "normal", []),
    ("S3", "e4", "P2", "S", "stable_fact", "<我>觉得老同学很抠门", "private", ["P1"]),
    ("S4", "e4", "P2", "S", "current_state", "<我>最近在找工作", "normal", []),
    ("S5", "e5", "P3", "S", "stable_fact", "<我>的身份证号是110101199001011234", "sensitive", []),
]

# (key, dim, attr, value, sources, level, scope, support, topic)
FACTS = [
    ("f-school", 1, "教育", "<我>在北京读研究生", ["S1"], "public", "current", 3, "求学"),
    ("f-hike", 5, "计划", "<我>和P1约好周六去爬山", ["S2"], "normal", "current", 1, "出行"),
    ("f-stingy", 6, "看法", "<我>觉得P1（老同学 发小）很抠门", ["S3"], "private", "current", 1, None),
    ("f-job", 1, "求职", "<我>最近在找工作", ["S4"], "normal", "current", 3, "求学"),
    ("f-id", 1, "证件", "<我>的身份证号是110101199001011234", ["S5"], "sensitive", "stable", 3, "求学"),
]


def chat_time(day_time: str, offset: int) -> str:
    hour = int(day_time[11:13])
    return f"{day_time[:11]}{hour:02d}:{offset:02d}:00"


def write_run(run: Path, registry: Path, *, people_only: bool = False) -> Path:
    secure_storage.write_json(registry, {key: cid for cid, key in KEYS.items()})
    contacts = []
    for cid, episodes in EPISODES.items():
        sessions = []
        for eid, start, messages in episodes:
            sessions.append(
                {
                    "id": eid,
                    "time": chat_time(start, len(messages) - 1),
                    "chat_with": f"备注{cid}",
                    "chat_with_id": cid,
                    "messages": [
                        {"role": role, "content": text, "time": chat_time(start, i)}
                        for i, (role, text) in enumerate(messages)
                    ],
                }
            )
        secure_storage.write_json(run / "people" / f"{cid}.json", sessions)
        contacts.append(
            {"chat_with_id": cid, "chat_with": f"备注{cid}", "relation": "大学同学" if cid == "P1" else ""}
        )
    secure_storage.write_json(
        run / "people" / "manifest.json", {"session_gap_seconds": 600, "cutoff": None, "contacts": contacts}
    )
    if people_only:
        return run
    times = {eid: start for episodes in EPISODES.values() for eid, start, _ in episodes}
    records = [
        {
            "id": rid,
            "sample": eid,
            "peer": cid,
            "kind": kind,
            "type": rtype,
            "sample_time": times[eid],
            "content": content,
            "tags": [],
            "importance": 3,
            "confidence": 4,
            "origins": [],
        }
        for rid, eid, cid, kind, rtype, content, _, _ in RECORDS
    ]
    labels = [
        {"id": rid, "fields": [], "sensitivity": level, "mentions": mentions}
        for rid, _, _, _, _, _, level, mentions in RECORDS
    ]
    secure_storage.write_json(run / "memory_organization" / "records.json", records)
    secure_storage.write_json(run / "memory_organization" / "classifications.json", labels)
    peers = {cid: {"chat_with": f"备注{cid}", "relation": ""} for cid in KEYS}
    peers["P1"]["relation"] = "<我>的大学同学，常一起爬山"
    facts = [
        {
            "key": key,
            "change": "same",
            "dim": dim,
            "domain": "生活",
            "attr": attr,
            "value": value,
            "source_ids": sources,
            "sensitivity": level,
            "time_scope": scope,
            "support_count": support,
            **({"peer": "P2"} if dim == 6 else {}),
        }
        for key, dim, attr, value, sources, level, scope, support, _ in FACTS
    ]
    organized = run / "memory_organization" / "organized_memories.json"
    secure_storage.write_json(
        organized,
        {
            "format": pipeline.PROFILE_FORMAT,
            "domains": [{"name": "生活", "description": "日常"}],
            "facts": facts,
            "peers": peers,
            "sources": {},
        },
    )
    digest = hashlib.sha256(secure_storage.read_bytes(organized)).hexdigest()
    shown = [{**fact, "topic": topic} for fact, (*_, topic) in zip(facts, FACTS) if topic is not None]
    secure_storage.write_json(
        run / pipeline.PROFILE_FILE,
        {
            "format": pipeline.PROFILE_FORMAT,
            "input_sha256": digest,
            "domains": [
                {"name": "生活", "description": "日常", "topics": [{"name": "求学"}, {"name": "出行"}]}
            ],
            "dimensions": [],
            "facts": shown,
            "sources": {},
        },
    )
    return run


def rate(numerator: int, messages: int, interval, key="message_rate", forms=None, cls="estimable"):
    node = {key: numerator / messages, "hit_messages": numerator, "nonempty_messages": messages}
    node["reliability"] = {key: {"interval": interval, "class": cls}}
    if forms:
        node["forms"] = forms
    return node


def shape(**buckets):
    """bubbles_by_length with the given {bucket: {count label: turns}}, the rest empty."""
    labels = ("1", "2", "3", "4+")
    names = {"b1_2": "1-2", "b3_4": "3-4", "b5_8": "5-8", "b9_16": "9-16", "b17_32": "17-32", "b33": "33+"}
    table = {bucket: dict.fromkeys(labels, 0) for bucket in names.values()}
    for name, counts in buckets.items():
        table[names[name]].update(counts)
    return {"burst_pattern": {"measurements": {"surface": {"bubbles_by_length": table}}}}


def write_style(run: Path) -> Path:
    """A style extraction as the style page reads it: rare commas, full stops and emoji (🌚 mostly), lines broken
    without marks nearly always, laughs as 哈哈哈, and the shape tables of the owner and of P1."""
    person = {
        "078": {"measurements": {"surface": rate(10, 1000, [0.005, 0.02], forms={"，": 9, ",": 1})}},
        "079": {"measurements": {"surface": rate(5, 1000, [0.001, 0.01], forms={"。": 4, ".": 1})}},
        "080": {"measurements": {"surface": rate(120, 1000, [0.1, 0.14], forms={"？": 110, "?": 10})}},
        "088": {"measurements": {"surface": rate(950, 1000, [0.93, 0.97], key="unpunctuated_boundary_rate")}},
        "111": {"measurements": {"surface": rate(15, 1000, [0.01, 0.02], forms={"🌚": 12, "🐈": 3})}},
        "099-105": {
            "measurements": {
                "contextual": rate(300, 1000, [0.27, 0.33], forms={"哈哈哈": 50, "hhh": 10, "？": 5})
            }
        },
        **shape(b1_2={"1": 30}, b5_8={"1": 40, "2": 20}, b17_32={"2": 5, "3": 5}),
    }
    items = list(person)
    style = run / "style"
    secure_storage.write_json(
        style / "manifest.json",
        {
            "protocol": "test",
            "coverage": {item: {"name": item, "state": "extracted"} for item in items},
            "grouping": {
                "enabled": True,
                "corpora": {"group-P1": {"group": "P1", "contacts": ["P1"], "messages": 400}},
            },
        },
    )
    secure_storage.write_json(style / "person" / "metrics.json", person)
    secure_storage.write_json(style / "group-P1" / "metrics.json", shape(b33={"4+": 10}))
    return run
