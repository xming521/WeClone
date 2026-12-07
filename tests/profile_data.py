"""Builders shared by the tests that serve a hand-made profile."""

from pathlib import Path

from weclone.data.agent import profile_pipeline as pipeline
from weclone.utils import secure_storage


def fact(dim, attr, value, sensitivity, sids, *, scope="current", support=1):
    return {
        "dim": dim,
        "attr": attr,
        "value": value,
        "sensitivity": sensitivity,
        "time_scope": scope,
        "support_count": support,
        "source_ids": sids,
    }


def write_run(run: Path, data: dict, purpose: str = "assistant") -> Path:
    """A finished build-profile run with `data` as its profile, written as build-profile writes it. Facts without a
    fact key get one from their position."""
    facts = [{"key": f"fact-{index}", "change": "same", **item} for index, item in enumerate(data["facts"])]
    secure_storage.write_json(
        run / pipeline.PROFILE_FILE, {"format": pipeline.PROFILE_FORMAT, **data, "facts": facts}
    )
    pipeline.write_status(run, {**pipeline.new_status(purpose), "state": "succeeded"})
    return run
