"""An immutable, incremental UTC calendar for the frozen participant models.

The day of a launch is determined by the Factory transaction. Inclusion in history
uses activation + END. These two clocks are deliberately kept separate.
"""

from __future__ import annotations

import gzip
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import domain
from . import pulse_daily_data as d
from . import pulse_memory as mem
from .core import END, digest, encode, iso, put, require
from .inference import decode

SCHEMA = "ton-pulse-daily-1"
# Frozen at domain.FINAL. All 14,329 activations are retained as duplicate keys.
INITIAL = {"active": 1528, "carry": 0, "seen": 14329}
LIMITS = {"active": 250000, "carry": 250000, "seen": 2000000}
DAY = mem.DAY


@dataclass(frozen=True, slots=True)
class State:
    cutoff: int
    active: tuple
    carry: tuple
    seen: frozenset
    tip: tuple

    def __post_init__(self):
        require(
            d.integer(self.cutoff, DAY)
            and not self.cutoff % DAY
            and isinstance(self.tip, tuple)
            and len(self.tip) == 2
            and d.integer(self.tip[0], 1)
            and d.pin(self.tip[1]),
            "Invalid state boundary",
        )
        rows = self.active + self.carry
        require(
            isinstance(self.seen, frozenset)
            and all(d.pin(k) for k in self.seen)
            and tuple(sorted(rows, key=d.Mark.key)) == rows
            and len({m.master for m in rows}) == len(rows)
            and all(m.factory < self.cutoff and m.master in self.seen for m in rows),
            "Repeated, unknown or future activation",
        )
        require(
            all(self.cutoff - mem.TRAIL <= m.t0 and m.t0 + END <= self.cutoff for m in self.active)
            and all(m.t0 + END > self.cutoff for m in self.carry),
            "Misplaced immature or expired activation",
        )

    def counts(self):
        return {key: len(getattr(self, key)) for key in LIMITS}


@dataclass(frozen=True, slots=True)
class Archive:
    chain: tuple
    state: State
    pin: str

    @property
    def issued_ns(self):
        return self.chain[-1]["issued_ns"] if self.chain else 0


def initial():
    rows, seen = d.baseline()
    state = State(
        domain.FINAL, tuple(m for m in rows if domain.FINAL - mem.TRAIL <= m.t0), (), seen, d.ORIGIN
    )
    require(state.counts() == INITIAL, "Baseline memory has changed")
    return Archive((), state, mem.SEAL)


def summaries(reports, cutoff, tip):
    names = [s["window"] for s in reports]
    require(d.windows(names, cutoff) == names, "Unordered daily records")
    for s in reports:
        start, end = d.dates(s["window"])
        require(
            (s["start"], s["end"]) == (start, end)
            and d.pin(s["commitment"])
            and d.pin(s["results"])
            and set(s["versions"]) == {"quote", "latest", "adaptive"}
            and all(d.pin(v) for v in s["versions"].values())
            and d.integer(s["available_at"], end)
            and iso(end) <= s["sealed_at"] <= iso(s["available_at"]),
            f"Bad provenance for {s['window']}",
        )
        counts = (
            "count",
            "deployments",
            "excluded",
            "unknown_inputs",
            "unknown_outcomes",
            "eligible",
            "unavailable",
            "limited",
            "failed_requests",
            "factory_transactions",
        )
        require(
            all(d.integer(s[k]) for k in counts)
            and s["unknown_inputs"] == s["unknown_outcomes"] == 0
            and s["ready"] is bool(s["count"])
            and s["count"] + s["excluded"] == s["deployments"]
            and s["deployments"] + s["failed_requests"] <= s["factory_transactions"]
            and s["eligible"] + s["unavailable"] + s["limited"] == s["count"],
            f"Incomplete inventory for {s['window']}",
        )
        tip = d.link(tip, s)
    return tip


def roll(previous, windows, cutoff):
    """Move exactly one UTC day, admitting yesterday's pending set exactly once."""
    require(previous.cutoff + DAY == cutoff, "Advance exactly one complete Factory day")
    tip = summaries([w.summary for w in windows], cutoff, previous.tip)
    seen = set(previous.seen)
    fresh = []
    for w in windows:
        s = w.summary
        require(
            len(w.seen) == s["count"]
            and seen.isdisjoint(w.seen)
            and len(w.rows) == s["eligible"]
            and all(r.master in w.seen and s["start"] <= r.factory < s["end"] for r in w.rows),
            f"Repeated, missing or misdated launch in {s['window']}",
        )
        seen.update(w.seen)
        fresh.extend(w.rows)
    remain = tuple(m for m in previous.active if m.t0 >= cutoff - mem.TRAIL)
    changed = sorted((*previous.carry, *fresh), key=d.Mark.key)
    active = remain + tuple(m for m in changed if m.t0 + END <= cutoff)
    carry = tuple(m for m in changed if m.t0 + END > cutoff)
    require(all(m.factory >= previous.cutoff for m in carry), "Pending activation failed to mature")
    return State(cutoff, active, carry, frozenset(seen), tip)


def movement(before, after):
    advanced = after.cutoff
    added = sum(m.factory >= before.cutoff for m in after.active)
    return dict(
        expired=sum(m.t0 < advanced - mem.TRAIL for m in before.active),
        carried_in=len(before.carry),
        new_mature=added,
        deferred=len(after.carry),
        crossing_midnight=sum(m.t0 >= advanced for m in after.carry),
    )


def rows(state, key):
    if key == "seen":
        for item in sorted(state.seen):
            yield encode(item)
    else:
        for record in getattr(state, key):
            yield encode(record.json())


def file_info(state, key, target=None):
    """Streaming checksums over canonical records, independent of zlib and Python version."""
    h = sha256()
    n = 0
    for raw in rows(state, key):
        h.update(raw)
        n += 1
        if target is not None:
            target.write(raw)
    require(n <= LIMITS[key], f"{key} exceeds snapshot size limit")
    return {"count": n, "sha256": h.hexdigest()}


def write_files(root, state):
    files = {}
    for key in LIMITS:
        path = root / (key + ".jsonl.gz")
        with (
            path.open("xb") as file,
            gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0) as stream,
        ):
            doc = file_info(state, key, stream)
        files[key] = dict(**doc, packed_sha256=digest(path))
    return files


def at(root, name):
    path = root / name
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 * 1024**2,
        f"Missing, redirected or oversized {name}",
    )
    return path


def read_files(root, key, info):
    path = at(root, key + ".jsonl.gz")
    require(digest(path) == info["packed_sha256"], "Changed " + path.name)
    h = sha256()
    with gzip.open(path, "rb") as stream:
        prior = None
        for i in range(info["count"]):
            line = stream.readline(16384)
            require(line.endswith(b"\n"), f"Invalid {key} row {i}")
            h.update(line)
            value = decode(line)
            require(encode(value) == line, "Noncanonical daily record")
            if key == "seen":
                require(d.pin(value) and (prior is None or prior < value), "Bad duplicate guard")
                prior = value
                yield value
            else:
                yield d.Mark.parse(value)
        require(not stream.read(1) and h.hexdigest() == info["sha256"], f"Bad {key} checksum or count")


def provenance():
    return dict(
        schema=SCHEMA,
        plan=mem.PLAN,
        release=mem.SEAL,
        origin=domain.FINAL,
        factory=d.FACTORY,
        origin_tip=list(d.ORIGIN),
        maturity=END,
        lookback=mem.TRAIL,
        recent=mem.RECENT,
        maximum_age=2 * DAY,
        offline_only=True,
        execution_allowed=False,
    )


def sha(doc):
    return sha256(encode(doc, pretty=True)).hexdigest()


def validate(chain):
    previous = mem.SEAL
    until = domain.FINAL
    tip = d.ORIGIN
    last_issue = 0
    before = INITIAL
    for item in chain:
        until += DAY
        require(
            item["recipe"] == provenance() and item["parent"] == previous and item["cutoff"] == until,
            "Noncontiguous state provenance",
        )
        reports = item["windows"]
        tip = summaries(reports, until, tip)
        eligible = sum(s["eligible"] for s in reports)
        count = sum(s["count"] for s in reports)
        earliest = max(until + END, max(s["available_at"] for s in reports)) * d.NS
        require(
            item["tip"] == list(tip)
            and d.integer(item["issued_ns"], earliest)
            and last_issue < item["issued_ns"],
            "Premature or unordered history publication",
        )
        last_issue = item["issued_ns"]
        files = item["files"]
        delta = item["movement"]
        require(
            set(files) == set(LIMITS)
            and all(
                d.pin(info["sha256"])
                and d.pin(info["packed_sha256"])
                and d.integer(info["count"])
                and info["count"] <= LIMITS[k]
                for k, info in files.items()
            ),
            "Bad participant snapshot inventory",
        )
        current = {key: value["count"] for key, value in files.items()}
        require(
            all(d.integer(v) for v in delta.values())
            and before["carry"] == delta["carried_in"]
            and delta["expired"] <= before["active"]
            and current["carry"] == delta["deferred"] == eligible - delta["new_mature"]
            and delta["crossing_midnight"] <= current["carry"]
            and current["active"]
            == before["active"] - delta["expired"] + before["carry"] + delta["new_mature"]
            and current["seen"] == before["seen"] + count,
            "Unbalanced activation counts",
        )
        previous = sha(item)
        before = current
    require(chain and last_issue <= time.time_ns(), "Missing or future history publication")
    return previous


def replay(chain, state):
    before = initial().state
    for item in chain:
        chunks = [d.collect(s["window"], s) for s in item["windows"]]
        after = roll(before, chunks, item["cutoff"])
        require(movement(before, after) == item["movement"], "Changed daily accounting")
        for key in LIMITS:
            require(
                file_info(after, key)["sha256"] == item["files"][key]["sha256"],
                "Historical replay mismatch",
            )
        before = after
    require(state == before, "Different recovered state")


def open_archive(path, expected=None, *, sources=False):
    root = Path(path).absolute()
    require(root.is_dir() and not root.is_symlink(), "Invalid state folder")
    marker = at(root, "manifest.sha256").read_bytes()
    body = at(root, "manifest.json").read_bytes()
    pin = sha256(body).hexdigest()
    require(
        marker == (pin + "\n").encode() and (expected is None or expected == pin),
        "Different daily snapshot",
    )
    receipt = decode(body)
    require(body == encode(receipt, pretty=True), "Noncanonical daily manifest")
    with at(root, "chain.jsonl").open("rb") as stream:
        chain = (*map(decode, stream), receipt)
    require(validate(chain) == pin, "Invalid daily hash chain")

    def load(key):
        return read_files(root, key, receipt["files"][key])

    state = State(
        receipt["cutoff"],
        tuple(load("active")),
        tuple(load("carry")),
        frozenset(load("seen")),
        tuple(receipt["tip"]),
    )
    require(
        sum(m.t0 >= state.cutoff for m in state.carry) == receipt["movement"]["crossing_midnight"],
        "Different midnight carry",
    )
    if sources:
        replay(chain, state)
    return Archive(chain, state, pin)


def publish(out, previous, items, cutoff):
    state = roll(previous.state, items, cutoff)
    folder = Path(out).absolute()
    require(not folder.exists() and not folder.is_symlink(), "Use a new snapshot folder")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".pulse-") as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir(mode=0o700)
        files = write_files(stage, state)
        put(stage / "chain.jsonl", b"".join(encode(r) for r in previous.chain))
        record = dict(
            recipe=provenance(),
            parent=previous.pin,
            cutoff=cutoff,
            tip=list(state.tip),
            movement=movement(previous.state, state),
            files=files,
            windows=[x.summary for x in items],
            issued_ns=time.time_ns(),
        )
        marker = sha(record)
        put(stage / "manifest.json", encode(record, pretty=True))
        put(stage / "manifest.sha256", (marker + "\n").encode())
        archive = open_archive(stage, marker)
        require(
            archive.state == state and not folder.exists() and not folder.is_symlink(),
            "Publication collision or readback mismatch",
        )
        stage.rename(folder)
    return archive


def build(*, cutoff, windows, out, previous=None, previous_sha256=None):
    ordered = d.windows(windows, cutoff)
    require(time.time_ns() >= (cutoff + END) * d.NS, "Wait for the day plus 1025 seconds")
    require((previous is None) == (cutoff == domain.FINAL + DAY), "Specify the preceding daily snapshot")
    require(previous is not None or previous_sha256 is None, "Unexpected previous pin for initial day")
    prior = initial() if previous is None else open_archive(previous, previous_sha256)
    require(prior.state.cutoff + DAY == cutoff, "Expected the immediately preceding UTC day")
    return publish(out, prior, [d.collect(name) for name in ordered], cutoff)


def summary(archive):
    state = archive.state
    record = archive.chain[-1]
    return dict(
        sha256=archive.pin,
        previous_sha256=record["parent"],
        history_utc=iso(state.cutoff),
        issued_ns=archive.issued_ns,
        windows=len(record["windows"]),
        days=len(archive.chain),
        warmup_excluded_days=max(
            0, min(state.cutoff, mem.BLIND[1]) - max(state.cutoff - mem.TRAIL, mem.BLIND[0])
        )
        // DAY,
        **state.counts(),
        **record["movement"],
        execution_allowed=False,
        offline_only=True,
    )
