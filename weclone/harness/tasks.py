"""The clone's body clock: what happens without a message, by the time of day. In v1 that is the nightly tidy-up
(dream) and the extraction jobs it queues.

The tidy-up comes at the start of the owner's night: the longest run of hours in which the owner sent under
`dream_hour_share` of their messages, wrapping round midnight (1 am in the sample data), or the quietest hour when
none is that quiet. Hours are the owner's local ones. A pair that chatted before then is tidied once it has been quiet
for an episode gap, so that a chat going on at that hour is never cut in two. Tidying a pair cuts its chats since the
last tidy-up into episodes, queues their extraction and sets its recent raw chat again, without waiting for the
extraction: the memories wait anyway until their episodes leave the recent raw chat.

The clock keeps no state of its own. What is due is read from the tables each time (last_dream_at, memory_jobs), so a
server that was down catches up when it starts. `tick` does what is due at the clock's time and says when to wake
next: the server runs it in a loop, a replay calls it on a simulated clock.
"""

import asyncio
import json
from datetime import datetime, time, timedelta, tzinfo

from loguru import logger

from weclone.core.inference.llm_client import generate_each
from weclone.core.inference.usage import UsageLimitReached
from weclone.data.agent.chat_snapshot import SESSION_GAP_SECONDS
from weclone.data.agent.interaction_rhythm import DEFAULTS
from weclone.harness import characters, history, memory
from weclone.harness.clock import iso, parse, utc
from weclone.harness.runtime import Harness

# The model client already retries a failed call within seconds; a job tries again later, after an outage.
JOB_RETRY_SECONDS = 600
# At the account's usage limit, as of a Codex plan, which lasts hours or days, jobs wait without using up attempts.
LIMIT_RETRY_SECONDS = 3600
# The loop wakes at least this often, so a suspended machine or a changed system clock is caught up with, and a clone
# created while the server runs gets its clock.
MAX_SLEEP_SECONDS = 300


def dream_hour(shares: list[float], threshold: float) -> int:
    """The first hour of the longest run of hours under `threshold`, wrapping round midnight; the quietest hour when
    no hour, or every hour, is under it."""
    quiet = [share < threshold for share in shares]
    if all(quiet) or not any(quiet):
        return min(range(len(shares)), key=lambda h: shares[h])
    # Counted from a busy hour on, so a run across midnight is seen whole.
    first, best, run = quiet.index(False), (0, 0), 0
    for step in range(1, len(shares) + 1):
        hour = (first + step) % len(shares)
        run = run + 1 if quiet[hour] else 0
        if run > best[0]:
            best = (run, (hour - run + 1) % len(shares))
    return best[1]


def moments(now: datetime, hour: int, zone: tzinfo) -> tuple[datetime, datetime]:
    """The last tidy-up time at or before `now`, and the next one after it."""
    today = datetime.combine(now.astimezone(zone).date(), time(hour), tzinfo=zone)
    last = (
        today
        if utc(today) <= now
        else datetime.combine(today.date() - timedelta(days=1), time(hour), tzinfo=zone)
    )
    return utc(last), utc(datetime.combine(last.date() + timedelta(days=1), time(hour), tzinfo=zone))


class BodyClock:
    """The clock of one clone."""

    def __init__(self, harness: Harness, character_id: str):
        self.harness = harness
        self.character_id = character_id

    def hour(self, db) -> int:
        """The tidy-up hour, from the owner's messages by hour in the active library, or the built-in defaults."""
        library = self.harness.libraries.active(db, self.character_id)
        rows = library.query("SELECT value FROM interaction_traits WHERE key='person'") if library else []
        shares = json.loads(rows[0]["value"])["hour_shares"]["values"] if rows else DEFAULTS["hour_shares"]
        return dream_hour(shares, self.harness.args.interaction.dream_hour_share)

    def tick(self) -> datetime:
        """Does what is due now; returns when something is due next."""
        now = self.harness.now()
        wakes = [self.dream(now), self.run_jobs()]
        return min(w for w in wakes if w is not None)

    def dream(self, now: datetime) -> datetime:
        """Tidies the pairs due and quiet; returns when the next one is due."""
        with self.harness.store.connect(write=False) as db:
            last, upcoming = moments(now, self.hour(db), self.harness.zone)
            # Pairs not tidied since the last tidy-up time that chatted before it, with when they last spoke. A
            # tidy-up takes what was said from the last one's time up to its own, that time excluded, so a message
            # said at the very moment of one is taken by the next.
            due = db.execute(
                "SELECT s.user_id, MAX(COALESCE(m.sent_at, m.created_at)) AS latest FROM user_character_states s "
                "JOIN messages m ON m.user_id = s.user_id AND m.character_id = s.character_id "
                f"AND m.kind!='notice' AND m.status IN {history.SAID} "
                "WHERE s.character_id=? AND (s.last_dream_at IS NULL OR s.last_dream_at<?) "
                "GROUP BY s.user_id HAVING "
                f"MAX(CASE WHEN {history.TIDIED_AT} < ? AND {history.TIDIED_AT} >= COALESCE(s.last_dream_at, '') "
                "THEN 1 ELSE 0 END) = 1",
                (self.character_id, iso(last), iso(last)),
            ).fetchall()
        wakes = [upcoming]
        for row in due:
            quiet_at = quiet(row["latest"])
            wakes.append(quiet_at if quiet_at > now else self.dream_pair(row["user_id"]))
        return min(w for w in wakes if w is not None)

    def dream_pair(self, user_id: str) -> datetime | None:
        """Tidies one pair, in one write operation. When the pair has spoken again since it was found quiet, nothing
        is done and the time it will be quiet is returned."""
        harness, args = self.harness, self.harness.args
        with harness.store.connect() as db:
            now = harness.now_iso()
            said = history.said_messages(db, user_id, self.character_id)
            if said and quiet(history.said_at(said[-1])) > parse(now):
                return quiet(history.said_at(said[-1]))
            state = characters.state(db, user_id, self.character_id, now)
            since = state["last_dream_at"] or ""
            memory.cut(
                db,
                user_id,
                self.character_id,
                [m for m in said if since <= history.tidied_at(m) < now],
                now,
                extract=args.memory.online_extraction,
            )
            if args.memory.online_extraction:
                memory.queue(db, user_id, self.character_id, now)
            user = characters.get_user(db, user_id)
            library = harness.libraries.active(db, self.character_id)
            episodes = history.offline(library, user["contact_key"], now) + history.online(said)
            start = history.recent_start(
                episodes,
                now,
                harness.zone,
                args.prompt.history_before_min_chars,
                args.prompt.history_before_max_chars,
            )
            characters.update_state(
                db,
                user_id,
                self.character_id,
                {"last_dream_at": now, "state": {**state["state"], "recent_from": start}},
                now,
            )
        return None

    def run_jobs(self) -> datetime | None:
        """Runs the clone's jobs that are due, side by side on the background client; returns when the next waiting
        one is due. With online extraction off, jobs wait until it is on again."""
        harness = self.harness
        if not harness.args.memory.online_extraction:
            return None
        with harness.store.connect(write=False) as db:
            due = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM memory_jobs WHERE character_id=? AND status='pending' AND run_after<=? "
                    "ORDER BY run_after",
                    (self.character_id, harness.now_iso()),
                ).fetchall()
            ]
        if due:
            self.extract(due)
        with harness.store.connect(write=False) as db:
            later = db.execute(
                "SELECT MIN(run_after) FROM memory_jobs WHERE character_id=? AND status='pending'",
                (self.character_id,),
            ).fetchone()[0]
        return parse(later) if later else None

    def extract(self, due: list[dict]) -> None:
        """Sends the jobs' requests. A job is started, its attempt counted, only as its request goes out, so the jobs
        still waiting for a free worker when something goes wrong keep waiting as they were. At the account's usage
        limit all that are left wait longer."""
        harness = self.harness
        client = harness.dream_client()
        sent: list[memory.Extraction] = []
        settled, error = set(), "interrupted"

        def requests():
            for job in due:
                with harness.store.connect() as db:
                    extraction = memory.start(db, job, harness.zone, harness.now_iso())
                if extraction is not None:
                    sent.append(extraction)
                    yield extraction, extraction.request

        try:
            # Retried by the job, not here: a job's next attempt waits out an outage.
            for done in generate_each(client, requests(), memory.read, attempts=1):
                job = done.job
                if done.error and isinstance(client.stopped, UsageLimitReached):
                    continue
                with harness.store.connect() as db:
                    if done.error:
                        logger.warning(f"在线记忆抽取失败：{done.error}")
                        memory.fail(db, job.job, done.error, harness.now_iso(), self.later(JOB_RETRY_SECONDS))
                    else:
                        memory.store(db, job, done.result, harness.now_iso())
                # Only once written: a job whose result could not be stored fails with the others sent.
                settled.add(job.job["id"])
        except UsageLimitReached as exc:
            logger.warning(f"模型服务的用量到了上限，在线记忆过一会儿再抽取：{exc}")
            with harness.store.connect() as db:
                for job in due:
                    if job["id"] not in settled:
                        memory.postpone(db, job, str(exc), harness.now_iso(), self.later(LIMIT_RETRY_SECONDS))
            sent.clear()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            left = [job for job in sent if job.job["id"] not in settled]
            if left:
                with harness.store.connect() as db:
                    for job in left:
                        memory.fail(db, job.job, error, harness.now_iso(), self.later(JOB_RETRY_SECONDS))

    def later(self, seconds: float) -> str:
        return iso(self.harness.now() + timedelta(seconds=seconds))

    def next_dream(self) -> datetime:
        with self.harness.store.connect(write=False) as db:
            return moments(self.harness.now(), self.hour(db), self.harness.zone)[1]


def quiet(said_at: str) -> datetime:
    """When a pair that last spoke at `said_at` has been quiet for an episode gap: one second past it, so that a
    message after that starts an episode of its own."""
    return parse(said_at) + timedelta(seconds=SESSION_GAP_SECONDS + 1)


def recover(harness: Harness) -> None:
    """Run as the server starts, before any clock."""
    with harness.store.connect() as db:
        memory.recover(db, harness.now_iso())


async def run_clock(clock: BodyClock) -> None:
    while True:
        try:
            wake = await asyncio.to_thread(clock.tick)
        except Exception:
            logger.exception("生物钟出错，稍后再试")
            wake = clock.harness.now() + timedelta(seconds=MAX_SLEEP_SECONDS)
        delay = (wake - clock.harness.now()).total_seconds()
        await asyncio.sleep(min(max(delay, 0), MAX_SLEEP_SECONDS))


async def run_clocks(harness: Harness) -> None:
    """A clock for each clone, for as long as the server runs."""
    running: dict[str, asyncio.Task] = {}

    def character_ids() -> set[str]:
        with harness.store.connect(write=False) as db:
            return {c["id"] for c in characters.list_characters(db)}

    try:
        while True:
            try:
                ids = await asyncio.to_thread(character_ids)
            except Exception:
                logger.exception("读不到分身列表，稍后再试")
                ids = set(running)
            for character_id in ids - running.keys():
                running[character_id] = asyncio.create_task(run_clock(BodyClock(harness, character_id)))
            for character_id in running.keys() - ids:
                running.pop(character_id).cancel()
            await asyncio.sleep(MAX_SLEEP_SECONDS)
    finally:
        for task in running.values():
            task.cancel()
        await asyncio.gather(*running.values(), return_exceptions=True)
