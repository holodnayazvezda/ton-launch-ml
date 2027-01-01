"""UTC planning and release checks for a manual, bounded continuation of participant history."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from . import pulse_daily_data as d
from .core import END, HOME, digest, read, require, utc
from .live_protocol import DAY as LIVE
from .live_protocol import PLAN as LIVE_PLAN
from .verify import lines

ROOT = d.update.ROOT
FIRST = utc("2026-12-29")
DAY = 86400
HOUR = 3600
PROBE = "20261229T090000Z_20261229T160000Z"
RESERVED = frozenset((LIVE, PROBE))
LIVE_REPORT = HOME / "live_check/live/report.json"
FINAL_REPORT = HOME / "final_probe/report.json"
PREFERRED = (0, 2, 8, 9, 16, 24)
ORDINARY = (0, 6, 12, 18, 24)


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime(d.STAMP)


def name(lo, hi):
    return stamp(lo) + "_" + stamp(hi)


def mature(end, now_ns):
    return now_ns >= (end + END) * d.NS


def calendar(start, existing):
    """Reuse exact, non-overlapping archived intervals. Fill genuinely absent ranges only."""
    require(
        start >= FIRST and not start % DAY, "Expected a complete Factory day starting Dec 29 or later"
    )
    stop = start + DAY
    found = []
    for item in existing:
        if not d.update.ID.fullmatch(item):
            continue
        lo, hi = d.dates(item)
        if hi <= start or lo >= stop:
            continue
        require(start <= lo < hi <= stop, "An archive crosses the requested UTC day")
        found.append((lo, hi, item))
    found.sort()
    protected = {k for _, _, k in found} & RESERVED
    require(not protected or protected == RESERVED, "Incomplete pair of registered windows")
    hours = PREFERRED if protected else ORDINARY
    cuts = [start + h * HOUR for h in hours]
    slots = []

    def gap(a, b):
        for v in [*(t for t in cuts if a < t < b), b]:
            if a < v:
                slot = name(a, v)
                require(slot not in RESERVED, "Research windows can only be reused after release")
                slots.append(slot)
                a = v

    cursor = start
    for lo, hi, k in found:
        require(lo >= cursor, "Overlapping local archives. Supply one coherent UTC partition.")
        gap(cursor, lo)
        slots.append(k)
        cursor = hi
    gap(cursor, stop)
    return d.windows(slots, stop)


def present(start, now_ns):
    """Do not list the storage folder before the whole requested day has matured."""
    require(start >= FIRST and not start % DAY and mature(start + DAY, now_ns), "Day not yet mature")
    require(ROOT.resolve() == ROOT, "Redirected window inventory")
    # Read directory names only. Do not stat a protected archive before validating the close notices.
    prefixes = (stamp(start - DAY)[:8], stamp(start)[:8])
    return tuple(p.name for p in ROOT.iterdir() if p.name.startswith(prefixes)) if ROOT.exists() else ()


def checked(path):
    require(path.resolve() == path and path.is_file(), f"Missing or redirected file {path}")
    return path


@dataclass(frozen=True, slots=True)
class Release:
    live_results: str
    live_versions: str
    first_ns: int
    saved_ns: int
    probe_primary: str
    ended_ns: int


def closed(now_ns):
    """Verify both external close notices before any read of either experiment folder."""
    require(mature(FIRST + DAY, now_ns), "The two research periods are still protected")
    live = read(checked(LIVE_REPORT))
    final = read(checked(FINAL_REPORT))
    ref = live["reference"]
    first, saved, ended = ref["first_request_ns"], ref["saved_ns"], final["ended_ns"]
    require(
        live["execution_allowed"] is False
        and live["plan"] == LIVE_PLAN
        and ref["complete"] is True
        and final["execution_allowed"] is False
        and final["window"] == PROBE
        and all(type(t) is int for t in (first, saved, ended))
        and (d.dates(LIVE)[1] + END) * d.NS <= first <= saved <= now_ns
        and (d.dates(PROBE)[1] + END) * d.NS <= ended <= now_ns
        and all(d.pin(v) for v in (ref["results"], ref["versions_sha256"], final["primary"])),
        "Incomplete or inconsistent research close notices",
    )
    return Release(ref["results"], ref["versions_sha256"], first, saved, final["primary"], ended)


def binding(item, release):
    """Bind the final reports to the exact local ledgers. Never request or repair a registered window."""
    require(item in RESERVED and isinstance(release, Release), "No completed research release")
    folder = ROOT / item
    primary = checked(folder / "commitment.json")
    pin = digest(primary)
    when = read(primary)["sealed_utc_ns"]
    result = checked(folder / "results.json")
    require(
        d.integer(when, (d.dates(item)[1] + END) * d.NS) and read(result)["commitment_sha256"] == pin,
        "Incorrect primary seal or premature publication",
    )
    if item == LIVE:
        learner = checked(folder / "learner/commitment.json")
        first = lines(checked(folder / "first/requests.jsonl"))
        require(
            first
            and digest(result) == release.live_results
            and digest(learner) == release.live_versions
            and min(x["start_ns"] for x in first) == release.first_ns
            and release.first_ns <= when <= release.saved_ns == read(learner)["saved_ns"],
            "Live comparison does not match the recorded archive",
        )
    else:
        require(
            pin == release.probe_primary and when <= release.ended_ns,
            "Final comparison does not match the recorded archive",
        )
        late = folder / "late/requests.jsonl"
        if late.exists():
            require(
                all(x["finished_ns"] <= release.ended_ns for x in lines(checked(late))),
                "Final report predates an outcome request",
            )
    return pin


def inspect(start, now_ns):
    existing = present(start, now_ns)
    slots = calendar(start, existing)
    release = closed(now_ns) if RESERVED.intersection(slots) else None
    inventory = []
    for item in slots:
        protected = item in RESERVED
        pin = binding(item, release) if protected else None
        folder = ROOT / item
        require(folder.resolve() == folder and not folder.is_symlink(), "Redirected window")
        if item in existing:
            require(folder.is_dir(), "Window path is not a directory")
            ready = (folder / "results.json").is_file()
            if ready:
                checked(folder / "results.json")
                hash_ = digest(checked(folder / "commitment.json"))
                require(pin is None or pin == hash_, "Changed protected commitment")
                pin = hash_
            state = "replay" if ready else "resume"
        else:
            require(not protected and not folder.exists(), "Inventory changed during planning")
            state = "missing"
        require(not protected or state == "replay", "An experimental archive is incomplete")
        inventory.append(dict(window=item, operation=state, protected=protected, primary=pin))
    return inventory
