"""One annotation per owner turn, shared by the clone, style page, trial and build."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from weclone.core.inference.llm_client import LLMRequest, generate_each
from weclone.data.agent import distill_profile
from weclone.data.agent.build_levels import STANDARD_SESSIONS, Level
from weclone.data.agent.llm_cache import LLMCache, cache_key
from weclone.prompts.clone_style import CONDITIONAL, FLAGS, PROMPT, QUOTES

from . import affective_style, interactional_style, orthographic_style, paralinguistic_style, stats
from .batching import DEFAULT_LLM_BATCH_INPUT_CHARS, DEFAULT_LLM_BATCH_OUTPUT_CHARS, DEFAULT_LLM_BATCH_SIZE
from .data import DEFAULT_WINDOW_DAYS, UNITS, apply_time_window, chat_records, write_json
from .grouping import assign_groups, build_corpora, corpus_of, corpus_scope, public
from .reporting import metric_values, reliability_table
from .sampling import DEFAULT_GROUP_FLOOR, DEFAULT_SAMPLE_SEED, sample_records
from .taxonomy import CATEGORIES, metadata
from .variation import RATE_KEYS, group_variation

# Keep the standalone checklist extractor separate from the production clone.
# Bound the number of answer objects as well as the input length. A long session can span batches.
MAX_TURNS = 32
CATALOG = Path(__file__).with_name("traits.json")


@dataclass(frozen=True)
class Limits:
    batch_size: int = DEFAULT_LLM_BATCH_SIZE
    chars: int = DEFAULT_LLM_BATCH_INPUT_CHARS
    turns: int = MAX_TURNS


@dataclass
class Segment:
    dialogue: list
    targets: list
    key: str


def probe_key():
    return cache_key(PROMPT, MAX_TURNS, DEFAULT_LLM_BATCH_SIZE, DEFAULT_LLM_BATCH_INPUT_CHARS)


def segments(row, limits=Limits()):
    dialogue, targets, chars = [], [], 0
    for message in row["dialogue"]:
        owner = message["role"] == "assistant"
        text = message["text"]
        if dialogue and (len(targets) == limits.turns or chars + len(text) > limits.chars):
            if targets:
                yield Segment(dialogue, targets, cache_key(PROMPT, dialogue))
            dialogue, targets, chars = [], [], 0
        dialogue.append(("B" if owner else "A", text))
        if owner:
            targets.append((row["sample_id"], message["message_id"]))
        chars += len(text)
    if targets:
        yield Segment(dialogue, targets, cache_key(PROMPT, dialogue))


def batches(parts, limits=Limits()):
    batch, size, turns = [], 0, 0
    for part in parts:
        chars = sum(len(text) for _, text in part.dialogue)
        if batch and (
            len(batch) >= limits.batch_size
            or turns + len(part.targets) > limits.turns
            or size + chars > limits.chars
        ):
            yield batch
            batch, size, turns = [], 0, 0
        batch.append(part)
        size += chars
        turns += len(part.targets)
    if batch:
        yield batch


@dataclass
class Plan:
    sampling: dict
    parts: list[Segment]
    answers: dict
    pending: list[list[Segment]]


def plan(
    records,
    grouping,
    count,
    seed=DEFAULT_SAMPLE_SEED,
    floor=DEFAULT_GROUP_FLOOR,
    *,
    limits=Limits(),
):
    groups = {r["sample_id"]: name for r in records if (name := corpus_of(r, grouping))}
    selected, sampling = sample_records(records, count or len(records), seed, groups, floor)
    parts = [part for row in sorted(selected, key=lambda r: r["sample_id"]) for part in segments(row, limits)]
    unique = {part.key: part for part in parts}
    answers = LLMCache().get_many(unique)
    pending = list(batches((p for key, p in unique.items() if key not in answers), limits))
    return Plan(sampling, parts, answers, pending)


def style_limits(level: Level) -> tuple[int, int]:
    """Semantic sample count and lookback days for both the trial and the build. Zero disables each limit."""
    if level == "full":
        return 0, 0
    if level == "standard":
        return STANDARD_SESSIONS, DEFAULT_WINDOW_DAYS
    raise ValueError("Quick builds only count typing habits")


def pending_batches(chats, level: Level):
    files = (
        (Path(f"{items[0].get('chat_with_id') or i}.json"), items) for i, items in enumerate(chats) if items
    )
    samples, days = style_limits(level)
    records, _ = apply_time_window(chat_records(files), days)
    return plan(records, assign_groups(records), samples).pending if records else []


def request(batch, args):
    index = 0
    dialogues = []
    for part in batch:
        lines = []
        for who, text in part.dialogue:
            if who == "B":
                index += 1
                who += str(index)
            lines.append([who, text])
        dialogues.append(lines)
    return LLMRequest.from_prompt(
        PROMPT + json.dumps(dialogues, ensure_ascii=False, separators=(",", ":")),
        provider=args.llm_provider,
        model=args.model,
        effort=args.effort,
        max_tokens=args.max_tokens,
        json_mode=True,
        metadata={"task": "clone_style", "samples": len(batch)},
    )


def check(batch, response):
    raw = response.parsed_json
    results = raw.get("results") if isinstance(raw, dict) else None
    if not response.ok or not isinstance(results, dict) or len(results) != sum(len(p.targets) for p in batch):
        raise ValueError("Missing style results")
    index, answers = 0, {}
    for part in batch:
        values = []
        for who, text in part.dialogue:
            if who != "B":
                continue
            index += 1
            labels = results.get(str(index))
            if (
                not isinstance(labels, dict)
                or labels.keys() - QUOTES.keys() - FLAGS.keys() - CONDITIONAL.keys()
            ):
                raise ValueError("Invalid style fields")
            for key, value in labels.items():
                if value is None:
                    continue
                if key in QUOTES:
                    if not isinstance(value, str) or not value.strip() or value not in text:
                        raise ValueError("Style quote missing from the owner's message")
                elif type(value) is not bool:
                    raise ValueError("Expected a style flag")
            if labels.get("implicitEmotion") or labels.get("symbolicEmotion"):
                labels["emotional"] = True
            values.append(labels)
        answers[part.key] = values
    return answers


def cache_rows(outcome):
    return [(k, "clone_style", v, outcome.attempts[-1].model) for k, v in outcome.result.items()]


def annotate(work, args, progress):
    if not work.pending:
        return
    cache = LLMCache()
    client = distill_profile.build_client(args)
    saved, failed, total = [], 0, len(work.pending)
    try:
        jobs = ((batch, request(batch, args)) for batch in work.pending)
        progress(0, total)
        for done, outcome in enumerate(generate_each(client, jobs, check), 1):
            if outcome.error:
                failed += 1
            else:
                work.answers.update(outcome.result)
                saved.extend(cache_rows(outcome))
            if done % args.batch_size == 0:
                cache.put_many(saved)
                saved.clear()
            progress(done, total, failed)
    finally:
        client.close()
        cache.put_many(saved)
    if failed == total:
        raise RuntimeError("语言风格请求均未得到有效回答，请检查模型设置后重试。")


def nested(node, parts):
    for key in parts:
        node = node.setdefault(key, {})
    return node


def summarize_trait(spec, texts, labels, measurements):
    """Write the same rate, denominator, clustered reliability and length strata the two readers use."""
    name = spec["id"]
    eligible, hits, forms = {}, set(), Counter()
    unknown = failed = 0
    for key, text in texts.items():
        if key not in labels:
            failed += 1
            continue
        values = labels[key]
        if name in CONDITIONAL and name not in values:
            continue
        value = values.get(name, False)
        if value is None:
            unknown += 1
            continue
        eligible[key] = text
        if value:
            hits.add(key)
            if name in QUOTES:
                forms[value] += 1
    path = spec["paths"][0].split("/")
    rate = stats.ratio(len(hits), len(eligible))
    strata = stats.by_length(eligible, hits)
    reliability = stats.with_missing(stats.reliability(eligible, hits), unknown, failed)
    if path[-1] in RATE_KEYS:
        node = nested(measurements, path[:-1])
        field = path[-1]
        node[field] = rate
        node["by_length"] = {field: strata}
        node["reliability"] = {field: reliability}
    else:
        node = nested(measurements, path[:-2])
        field, label = path[-2:]
        node.setdefault(field, {})[label] = rate
        nested(node, ["by_length", field])[label] = strata
        nested(node, ["reliability", field])[label] = reliability
    if name in QUOTES:
        *prefix, field = spec["forms"].split("/")
        nested(measurements, prefix)[field] = forms


def build(args, output, inputs, progress):
    from .run import parse_messages

    records, grouping = inputs["records"], inputs["grouping"]
    # Scale the number of answer objects down with a smaller output character budget.
    turns = max(1, min(MAX_TURNS, MAX_TURNS * args.llm_batch_output_chars // DEFAULT_LLM_BATCH_OUTPUT_CHARS))
    limits = Limits(args.llm_batch_size, args.llm_batch_input_chars, turns)
    work = plan(records, grouping, args.llm_samples, args.sample_seed, args.group_floor, limits=limits)
    service = distill_profile.default_args()
    service.config_path = args.settings
    service = distill_profile.resolve_llm_args(service)
    if args.clone_workers is not None:
        service.batch_size = args.clone_workers
    annotate(work, service, progress)
    labels = {
        key: value
        for p in work.parts
        if p.key in work.answers
        for key, value in zip(p.targets, work.answers[p.key], strict=True)
    }
    semantic = build_corpora(records, grouping, work.sampling)
    surface = build_corpora(records, grouping)
    parsed = parse_messages("syntax", records, args, {})
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    specs = catalog["traits"] + catalog["extra"]
    coverage = {s["item"]: dict(metadata(s["item"]), state="extracted", extractor="clone") for s in specs}
    raw_scope, sampled_scope = corpus_scope(surface), corpus_scope(semantic)
    corpora = {}
    for name, rows in surface.items():
        texts = stats.message_texts(semantic.get(name, []))
        raw = {
            **orthographic_style.summarize(rows, None)["metrics"],
            **paralinguistic_style.summarize(rows, parsed)["metrics"],
            "163": {"forms": affective_style.summarize(rows, parsed)["163"]["forms"]},
        }
        raw.update(interactional_style.summarize(rows, None, args.long_characters))
        artifacts = {"raw": raw, "semantic": {}, "personal": {}}
        scope = {"surface": raw_scope[name], "semantic": sampled_scope.get(name)}
        metrics = {
            key: dict(info, measurements=metric_values(key, artifacts), measurement_scope=scope)
            for key, info in coverage.items()
        }
        for spec in specs:
            if "contextual" in spec["paths"][0]:
                summarize_trait(spec, texts, labels, metrics[spec["item"]]["measurements"])
        (output / name).mkdir()
        write_json(output / name / "metrics.json", metrics)
        corpora[name] = metrics
    write_json(output / "sampling.json", work.sampling)
    write_json(output / "reliability.json", reliability_table(corpora["person"]))
    if len(corpora) > 1:
        write_json(output / "group_variation.json", group_variation(corpora, public(grouping)))
    categories = {
        key: {"name": name, "items": [k for k, v in coverage.items() if v["category"] == key]}
        for key, name in CATEGORIES.items()
    }
    manifest = {
        "protocol": "clone-traits-v1",
        "coverage": coverage,
        "categories": categories,
        "corpora": list(corpora),
        "grouping": public(grouping),
        "window": inputs["window"],
        "units": UNITS,
        "length_buckets": stats.LENGTH_STRATA,
        "sampling": {k: v for k, v in work.sampling.items() if not k.endswith("_ids")},
    }
    write_json(output / "manifest.json", manifest)
    return manifest
