"""Causal acquisition state for a bounded, observational Uranus v3.1 session.

Live and offline verification share the same parsing and scheduling logic.
No wallet transport, signing or external calls in this module.
"""

from __future__ import annotations

import base64
import collections
import dataclasses
import itertools
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import ton_r2_compare as models
import ton_r2_wire as wire
from tonml import lab_first15_probe as early
from tonml.core import DATA, digest, encode, read, require

io = early.probe
feed = io.feed
NS = io.NS
BASE = DATA / "ton_fleet/watch"
PLAN = "1faa9d38c253f73535d9104b4f95351e501748487780868f3ead941af3ffc999"
OFFSETS = (15, 17, 19)
REST_POLL = 5 * NS
DRIFT = 100_000_000
LIMIT = 128 * 1024**2
GRACE = 150_000_000
NETWORK_ERRORS = (408, 429, 500, 502, 503, 504)
MODELS = {"prefix": models.PREFIX, "pressure": models.PRESSURE, "boost": models.BOOST}
SAFE = {"execution_allowed": False, "delivery_verified": False, "shadow_only": True}
PARSE_ERRORS = (
    *feed.ERRORS,
    ArithmeticError,
    EOFError,
    OSError,
    RecursionError,
    AssertionError,
    wire.Stop,
)


def plan():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["models"] == MODELS and not doc["execution_allowed"] and doc["shadow_only"],
        "Clock study",
    )
    return doc


def version():
    return {
        f.name: digest(f)
        for f in (
            Path(__file__),
            Path(__file__).with_name("ton_watch.py"),
            Path(early.__file__),
            Path(io.__file__),
            Path(feed.__file__),
            Path(feed.idx.__file__),
            Path(models.__file__),
            Path(wire.__file__),
        )
    }


def stamp():
    return io.clock_sample(time)


def utc(clock):
    return clock["utc_ns"]


def mono(clock):
    return clock["mono_ns"]


def utc_mono(clock, opening):
    return utc(opening) + mono(clock) - mono(opening)


def timing(t0, first, asked, ack, stop_ns):
    """Both local clock scales must agree. Nothing here proves UTC sync."""
    stamps = (first, asked, ack)
    require(
        all(
            type(s[k]) is int and s[k] > 0
            for s in stamps
            for k in ("utc_ns", "mono_ns")
        ),
        "Clock data",
    )
    drift = max(abs(utc_mono(s, first) - utc(s)) for s in stamps)
    ordered = all(
        utc(b) >= utc(a) and mono(b) >= mono(a) for a, b in itertools.pairwise(stamps)
    )
    start = min(utc(asked), utc_mono(asked, first))
    finish = max(utc(ack), utc_mono(ack, first))
    return {
        "clock_drift_ns": drift,
        "clocks_ok": drift <= DRIFT and ordered,
        "timely": drift <= DRIFT
        and ordered
        and start >= (t0 + 15) * NS
        and finish < min(stop_ns, (t0 + 20) * NS),
        "after15_ms": round((finish - (t0 + 15) * NS) / 1e6, 4),
    }


def decode_frame(line):
    r = wire.decode(line)
    require(
        set(r) == wire.FIELDS
        and r["direction"] in ("in", "out")
        and all(
            type(r[k]) is int and r[k] > 0
            for k in ("seq", "connection", "utc_ns", "mono_ns")
        ),
        "Frame header",
    )
    payload = base64.b64decode(r["payload_b64"], validate=True)
    require(
        len(payload) <= wire.MAX_MESSAGE and io.sha(payload) == r["sha256"],
        "Frame hash",
    )
    body = wire.decode(payload)
    return r, body


def trigger(line):
    """Only final transactions from the pinned Factory can start a GET."""
    r, body = decode_frame(line)
    if r["direction"] != "in" or body.get("finality") != "finalized":
        return False
    return any(t.get("account") == feed.FACTORY for t in wire.transactions(body))


def factory(line):
    r, doc = decode_frame(line)
    require(
        r["direction"] == "in" and doc.get("finality") == "finalized",
        "Provisional envelope",
    )
    txs = [t for t in wire.transactions(doc) if t.get("account") == feed.FACTORY]
    require(txs, "Wrong account")
    # Trace snapshots are not necessarily contiguous on a busy account.
    candidates = {}
    for tx in txs:
        group = feed.factory_candidates(feed.idx.chain([tx], feed.FACTORY))
        require(candidates.keys().isdisjoint(group), "Conflicting discovery")
        candidates.update(group)
    return candidates


def backoff(r, failures):
    status = r.get("status")
    if status == 200 and r["wire_error"] is None:
        return 0, 0
    if status not in (None, 200, *NETWORK_ERRORS):
        return None, failures
    n = min(failures + 1, 7)
    retry = str(r.get("retry_after") or "").strip()
    extra = 0
    if retry:
        if retry.isascii() and retry.isdigit():
            extra = int(retry[:12]) * NS if len(retry) <= 12 else 10**12 * NS
        else:
            try:
                dt = parsedate_to_datetime(retry)
                if dt.tzinfo is not None:
                    extra = int(dt.timestamp()) * NS - utc(r["wire_finished"])
            except (ValueError, TypeError, OverflowError, OSError):
                pass
    return max(max(15 if status == 429 else 2, min(60, 2**n)) * NS, extra), n


@dataclasses.dataclass(frozen=True)
class Job:
    kind: str
    account: str
    due: int
    deadline: int
    offset: int = 0


class Schedule:
    def __init__(self, start, end, poll):
        self.start, self.end = start, end
        self.poll_due = start if poll else None
        self.found = {}
        self.activated = {}
        self.scored = {}
        self.pending = []
        self.expired = []
        self.delivered = collections.Counter()
        self.conflicts = set()
        self.errors = collections.Counter()

    def install(self, pairs, now):
        fresh = []
        for a, pair in pairs.items():
            f = pair[0]["factory_tx"]["chain_utc"]
            require(
                a == pair[0]["account"]
                and wire.FACTORY == feed.FACTORY
                and 0 < f * NS <= now + 3 * NS,
                "Bad Factory clock",
            )
            if a in self.found:
                require(pair[0] == self.found[a][0], "Inconsistent deployment")
            elif self.start - NS <= f * NS < self.end:
                fresh.append((a, f, pair))
        for a, f, pair in fresh:
            self.found[a] = pair
            self.pending.append(Job("activation", a, now, min(self.end, (f + 60) * NS)))
        return [r[0] for r in fresh]

    def activate(self, a, rows, now):
        info = feed.activation(self.found[a], rows)
        t0 = info["activation_utc"]
        require(
            a not in self.activated
            and t0 * NS >= self.start - NS
            and t0 * NS < self.end
            and t0 * NS <= now + 3 * NS,
            "Activation time",
        )
        self.activated[a] = t0
        for offset in OFFSETS:
            self.pending.append(
                Job(
                    "score",
                    a,
                    (t0 + offset) * NS,
                    min(self.end, (t0 + 20) * NS),
                    offset,
                )
            )
        return t0

    def expire(self, now):
        missed = [j for j in self.pending if now + GRACE >= j.deadline]
        self.expired.extend(missed)
        self.pending = [j for j in self.pending if now + GRACE < j.deadline]

    def choose(self, now):
        self.expire(now)
        ready = [j for j in self.pending if j.due <= now and j.kind == "score"]
        if ready:
            job = min(
                ready,
                key=lambda v: (
                    self.delivered[v.account] > 0,
                    v.deadline,
                    v.due,
                    v.account,
                ),
            )
            self.pending.remove(job)
            return job
        if any(j.kind == "score" and 0 < j.due - now < io.GAP for j in self.pending):
            return None
        due = [j for j in self.pending if j.due <= now]
        if due:
            job = min(due, key=lambda v: (v.deadline, v.due, v.account))
            self.pending.remove(job)
            return job
        if (
            self.poll_due is not None
            and now >= self.poll_due
            and self.end - now > GRACE
        ):
            job = Job("factory", feed.FACTORY, self.poll_due, self.end)
            self.poll_due = now + REST_POLL
            return job
        return None

    def bounds(self, j, now):
        require(j.due <= now < j.deadline, "Request outside interval")
        if j.kind == "factory":
            return max(self.start // NS - 1, now // NS - 90), now // NS + 1, 1000
        if j.kind == "activation":
            f = self.found[j.account][0]["factory_tx"]["chain_utc"]
            return f, max(f + 1, min(f + 60, now // NS + 1)), 1
        t0 = self.activated[j.account]
        require(
            j.kind == "score" and j.offset in OFFSETS and j.due == (t0 + j.offset) * NS,
            "Unexpected assignment",
        )
        return t0, t0 + 15, 1000

    def observe(self, job, r, raw, now):
        """Return the input without any score. Failures are part of coverage."""
        q = None
        summary = {}
        try:
            require(r["wire_error"] is None and r["status"] == 200, "HTTP")
            require(
                r["account"] == job.account and r["kind"] == job.kind,
                "Response mismatch",
            )
            rows = io.decode_body(raw, r)
            if job.kind == "factory":
                confirmed = [tx for tx in rows if tx.get("finality") == "finalized"]
                pairs = feed.factory_candidates(feed.idx.chain(confirmed, feed.FACTORY))
                summary["discovered"] = self.install(pairs, now)
            elif job.kind == "activation":
                summary["activation"] = self.activate(job.account, rows, now)
            else:
                t0 = self.activated[job.account]
                payload, ids = early.closed_prefix(self.found[job.account], rows, t0)
                ph = io.sha(encode(payload))
                h = io.sha(encode(ids))
                prior = self.scored.get(job.account)
                changed = prior is not None and prior != (ph, h)
                if changed:
                    self.conflicts.add(job.account)
                self.scored[job.account] = (ph, h)
                summary.update(prefix_sha256=ph, chain_sha256=h, changed=changed)
                q = {
                    "t0": t0,
                    "jetton": job.account,
                    "prefix": payload,
                    "ordered_transactions": ids,
                }
        except PARSE_ERRORS as exc:
            code = (
                "transport"
                if r["wire_error"] is not None or r["status"] != 200
                else type(exc).__name__
            )
            self.errors[code] += 1
            summary = {"error": code}
            if (
                job.kind == "activation"
                and now + 2 * NS + GRACE < job.deadline
                and str(exc) != "InitMeme activation aborted"
            ):
                self.pending.append(
                    Job(job.kind, job.account, now + 2 * NS, job.deadline)
                )
        return summary, q

    def progress(self):
        return {
            "factory": len(self.found),
            "activations": len(self.activated),
            "scored": len(self.scored),
            "changed": len(self.conflicts),
            "published": sum(self.delivered.values()),
            "skipped": len(self.expired),
            "pending": len(self.pending),
            "errors": dict(self.errors),
        }
