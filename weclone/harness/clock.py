"""The one place the harness reads the time from, so that a replay can run on a simulated clock.

Times are kept as aware UTC datetimes and stored as fixed-length ISO strings, which sort as the times do. Chat exports
carry naive local times; they are read as times of the owner's time zone.
"""

import os
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class SimulatedClock:
    """A clock that only moves when told to."""

    def __init__(self, start: datetime):
        self._now = utc(start)

    def now(self) -> datetime:
        return self._now

    def set(self, moment: datetime) -> None:
        self._now = utc(moment)

    def advance(self, seconds: float) -> datetime:
        self._now += timedelta(seconds=seconds)
        return self._now


def owner_zone(name: str | None) -> tzinfo:
    """The owner's time zone: the one named, or this machine's."""
    return ZoneInfo(name) if name else machine_zone()


def machine_zone(localtime: Path = Path("/etc/localtime")) -> tzinfo:
    """This machine's time zone with its rules, as TZ or the zone file /etc/localtime links to names it, so that a
    zone with summer time is right all year. Where neither names one, as on Windows, the offset it has today."""
    name = os.environ.get("TZ", "").lstrip(":")
    if not name and localtime.is_symlink():
        target = str(localtime.resolve())
        name = target.split("/zoneinfo/", 1)[1] if "/zoneinfo/" in target else ""
    try:
        if name:
            return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        pass
    zone = datetime.now().astimezone().tzinfo
    assert zone is not None
    return zone


def utc(moment: datetime, zone: tzinfo | None = None) -> datetime:
    """`moment` in UTC. A naive one is read as a time of `zone`, the owner's, or as UTC without one."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=zone or timezone.utc)
    return moment.astimezone(timezone.utc)


def iso(moment: datetime) -> str:
    return utc(moment).isoformat(timespec="milliseconds")


def parse(text: str, zone: tzinfo | None = None) -> datetime:
    return utc(datetime.fromisoformat(text), zone)
