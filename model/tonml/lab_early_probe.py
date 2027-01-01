"""Finite read-only TON probe, with independent early snapshots and durable score receipts."""

from __future__ import annotations

import http.client
import os
import re
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

import ton_ml_latency as feed

from . import context_refresh_guard as guard
from . import earliness, lab_entry_model
from .core import digest, encode, require
from .inference import make_prefix
from .public_reader import exclusive_reader

NS = 1_000_000_000
GAP = 1_350_000_000
POLL = 5 * NS
RETRY = 2 * NS
HTTP_BUDGET = 2_400_000_000
CLOSE_MARGIN = NS // 2
MIN_BUDGET = NS // 5
START_EARLY_SECONDS, START_LATE_SECONDS = 45, 8
MAX_BODY = feed.MAX_BODY
MAX_REQUESTS = 600
MAX_TOTAL_BODY = 128 * 1024**2
MAX_DURATION_SECONDS = 900
SCHEMA = "ton-lab-early-probe-1"
OFFSETS = {
    "early30": (30, 30, 35),
    "early33": (30, 33, 35),
    "minute60": (60, 60, 65),
    "minute63": (60, 63, 65),
}


def sha(raw):
    return sha256(raw).hexdigest()


def bounds(start, stop, model_pin, max_requests):
    require(
        type(start) is type(stop) is int
        and 0 < stop - start <= MAX_DURATION_SECONDS
        and start >= lab_entry_model.CUTOFF
        and type(max_requests) is int
        and 1 <= max_requests <= MAX_REQUESTS
        and type(model_pin) is str
        and re.fullmatch(r"[a-f0-9]{64}", model_pin),
        "Expected a bounded UTC interval, request cap and pinned entry model",
    )
    require(
        all(stop <= a or b <= start for a, b in map(guard.d.dates, guard.RESERVED)),
        "The probe must not overlap the protected scanner or prediction intervals",
    )


def clock_sample(clock):
    return {"utc_ns": clock.time_ns(), "mono_ns": clock.monotonic_ns()}


def sync_folder(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_once(path, raw):
    """The timestamp taken after this returns is after a synced atomic publish."""
    require(
        path.parent == path.parent.resolve() and not path.is_symlink(),
        "Redirected output",
    )
    temp = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".staging-", delete=False
        ) as out:
            temp = Path(out.name)
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        os.link(temp, path, follow_symlinks=False)
        temp.unlink()
        temp = None
        sync_folder(path.parent)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def append(stream, row):
    stream.write(encode(row))
    stream.flush()
    os.fsync(stream.fileno())


@contextmanager
def http_alarm(seconds):
    """Bound the entire GET including a slow stream, not just each socket read."""
    require(
        signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
        "Another HTTP timer is active",
    )
    previous = signal.signal(signal.SIGALRM, feed.alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def http_transport(clock):
    opener = build_opener(ProxyHandler({}), feed.idx.NoRedirect)

    def get(url, budget_ns):
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "Cache-Control": "no-cache",
            "User-Agent": "TON-Early-Observation/1.0",
        }
        req = Request(url, headers=headers, method="GET")
        row, chunks = {}, []
        total = 0
        error = None
        try:
            with http_alarm(budget_ns / NS):
                row["get_started"] = clock_sample(clock)
                try:
                    response = opener.open(req, timeout=budget_ns / NS)
                except HTTPError as exc:
                    response = exc
                    error = "http_status"
                with response:
                    row.update(
                        headers=clock_sample(clock),
                        status=response.code,
                        encoding=response.headers.get(
                            "Content-Encoding", "identity"
                        ).lower(),
                        server_date=response.headers.get("Date"),
                        server_age=response.headers.get("Age"),
                        content_length=response.headers.get("Content-Length"),
                        retry_after=response.headers.get("Retry-After"),
                    )
                    while total <= MAX_BODY:
                        # read1 retains completed chunks if a later read times out.
                        chunk = response.read1(min(65_536, MAX_BODY + 1 - total))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    row["receipt"] = clock_sample(clock)
                    if total > MAX_BODY:
                        error = "response_size_limit"
                    length = row["content_length"]
                    if (
                        error is None
                        and length is not None
                        and (not length.isdecimal() or int(length) != total)
                    ):
                        error = "partial_http_body"
        except (OSError, EOFError, http.client.HTTPException) as exc:
            if isinstance(exc, http.client.IncompleteRead):
                chunks.append(exc.partial[: MAX_BODY + 1 - total])
            error = type(exc).__name__
        return row | {
            "wire_error": error,
            "wire_finished": clock_sample(clock),
        }, b"".join(chunks)

    return get


def request_url(account, begin, end, limit):
    require(
        feed.idx.address(account) == account
        and type(begin) is type(end) is int
        and 0 < begin < end
        and end - begin <= MAX_DURATION_SECONDS
        and limit in (1, 1000),
        "Invalid public query",
    )
    return (
        feed.API
        + "?"
        + urlencode(
            {
                "account": account,
                "start_utime": begin,
                "end_utime": end - 1,
                "sort": "asc",
                "limit": limit,
                "offset": 0,
            }
        )
    )


def decode_body(raw, row):
    require(
        row.get("status") == 200
        and row.get("encoding") in ("gzip", "identity")
        and 0 < len(raw) <= MAX_BODY,
        "Unsupported response body",
    )
    # The canonical reader rejects full pages, emulated rows, duplicates, foreign accounts and ages.
    return feed.transactions(
        raw,
        {
            "kind": row["kind"],
            "account": row["account"],
            "start": row["query_from"],
            "stop": row["query_to_exclusive"],
            "coding": row["encoding"],
        },
    )


def make_closed_prefix(pair, rows, t0, age):
    require(age in (30, 60), "Unsupported closed observation horizon")
    launch = feed.activation(pair, rows)
    require(launch["activation_utc"] == t0, "Activation changed between requests")
    ordered = feed.idx.chain(rows, launch["account"])
    state = (0, 0, False)
    events = []
    for tx in ordered:
        require(t0 <= tx["now"] < t0 + age, "Outside the requested observation horizon")
        item = feed.idx.transaction(tx, t0)
        event = feed.idx.trade(tx, item)
        if event is not None:
            state = feed.idx.curve_step(launch["parameters"], state, item, event)
            events.append(event)
    prefix = make_prefix(launch, events, feed.FACTORY)
    if age == 30:
        prefix.update(schema=earliness.EARLY, through_utc_exclusive=t0 + age)
    earliness._validated(prefix)
    identities = [
        (feed.idx.number(tx["lt"]), feed.idx.hexhash(tx["hash"])) for tx in ordered
    ]
    return prefix, identities


@dataclass(frozen=True)
class Job:
    kind: str
    account: str
    due: int
    deadline: int


class Observer:
    def __init__(
        self,
        root,
        start,
        stop,
        model,
        transport,
        clock,
        max_requests,
        request_log,
        jobs_log,
    ):
        self.root, self.start, self.stop = root, start, stop
        self.clock, self.model, self.get = clock, model, transport
        self.request_log, self.jobs_log = request_log, jobs_log
        self.max_requests, self.seq, self.total = max_requests, 0, 0
        self.ready_mono = 0
        self.read_until = stop * NS - CLOSE_MARGIN
        self.mono_end = clock.monotonic_ns() + self.read_until - clock.time_ns()
        self.poll_due = start * NS
        self.pending = []
        self.found, self.activated, self.delivery_pins, self.receipt_pins = (
            {},
            {},
            {},
            {},
        )
        self.halt = None

    def note(self, event, **info):
        append(
            self.jobs_log, {"event": event, "clock": clock_sample(self.clock), **info}
        )

    def expire(self, now):
        keep = []
        for job in self.pending:
            if job.deadline <= now:
                self.note(
                    "skipped",
                    kind=job.kind,
                    account=job.account,
                    due_ns=job.due,
                    reason="deadline",
                )
            else:
                keep.append(job)
        self.pending = keep

    def choose(self, now):
        self.expire(now)
        due = [j for j in self.pending if j.due <= now]
        ready = [j for j in due if j.kind in OFFSETS]
        early_due = min(
            (j.due for j in self.pending if j.due > now and j.kind.startswith("early")),
            default=self.read_until,
        )
        if ready:
            priority = min(
                ready, key=lambda j: (OFFSETS[j.kind][0], j.deadline, j.due, j.account)
            )
            if priority.kind.startswith("early") or early_due >= now + GAP:
                return priority
            return None
        nearby = min(
            (j.due for j in self.pending if j.kind in OFFSETS), default=self.read_until
        )
        if nearby < now + GAP:
            return None
        if due:
            return min(due, key=lambda j: (j.deadline, j.due, j.account))
        if self.poll_due <= now:
            return Job("factory", feed.FACTORY, self.poll_due, self.read_until)
        return None

    def pause(self, now):
        # If a due job was deferred to reserve a probe, advance to that probe instead of spinning.
        due = [j.due for j in self.pending if j.due > now]
        if self.poll_due > now:
            due.append(self.poll_due)
        wait = max(0, self.ready_mono - self.clock.monotonic_ns())
        if not wait:
            wait = min(due, default=self.read_until) - now
        self.clock.sleep(max(0.001, min(wait, self.read_until - now) / NS))

    def schedule(self, account, t0, activation_ready):
        for kind, (age, offset, cutoff) in OFFSETS.items():
            due, deadline = (t0 + offset) * NS, min((t0 + cutoff) * NS, self.read_until)
            if activation_ready >= (t0 + age) * NS or due + MIN_BUDGET > deadline:
                reason = (
                    "activation_after_prefix_boundary"
                    if activation_ready >= (t0 + age) * NS
                    else "clipped_by_window_close"
                )
                self.note(
                    "skipped", account=account, kind=kind, due_ns=due, reason=reason
                )
            else:
                self.pending.append(Job(kind, account, due, deadline))

    def query(self, job, now):
        if job.kind == "factory":
            return self.start, min(self.stop, now // NS + 1), 1000
        factory = self.found[job.account][0]["factory_tx"]["chain_utc"]
        if job.kind == "activation":
            return (
                factory,
                min(self.stop, factory + 60, max(factory + 1, now // NS + 1)),
                1,
            )
        t0 = self.activated[job.account]
        return t0, t0 + OFFSETS[job.kind][0], 1000

    def parse(self, job, r, raw):
        wire = decode_body(raw, r)
        a = job.account
        if job.kind == "factory":
            finalized = [tx for tx in wire if tx["finality"] == "finalized"]
            r["unfinalized_factory_rows"] = len(wire) - len(finalized)
            found = feed.factory_candidates(feed.idx.chain(finalized, a))
            require(
                all(
                    self.start <= p[0]["factory_tx"]["chain_utc"] < self.stop
                    for p in found.values()
                ),
                "Factory discovery outside registered window",
            )
            require(
                all(
                    k not in self.found or p[0] == self.found[k][0]
                    for k, p in found.items()
                ),
                "Factory identity changed after discovery",
            )
            r["parsed"] = clock_sample(self.clock)
            for name, pair in found.items():
                if name in self.found:
                    continue
                self.found[name] = pair
                f = pair[0]["factory_tx"]
                deadline = min(self.read_until, (f["chain_utc"] + 60) * NS)
                self.note("discovered", account=name, factory=f, request_seq=r["seq"])
                if r["parsed"]["utc_ns"] < deadline:
                    self.pending.append(
                        Job("activation", name, r["parsed"]["utc_ns"], deadline)
                    )
                else:
                    self.note(
                        "skipped",
                        kind="activation",
                        account=name,
                        reason="discovered_after_activation_window",
                    )
            return None
        if job.kind == "activation":
            result = feed.activation(self.found[a], wire)
            t0 = result["activation_utc"]
            require(
                self.start <= t0 < self.stop, "Activation outside registered window"
            )
            r["parsed"] = clock_sample(self.clock)
            self.activated[a] = t0
            self.note("activated", account=a, t0=t0, request_seq=r["seq"])
            self.schedule(a, t0, r["parsed"]["utc_ns"])
            return None
        age = OFFSETS[job.kind][0]
        prefix, identities = make_closed_prefix(
            self.found[a], wire, self.activated[a], age
        )
        r["parsed"] = clock_sample(self.clock)
        r["prefix_sha256"] = sha(encode(prefix))
        r["ordered_transactions_sha256"] = sha(encode(identities))
        forecast = lab_entry_model.forecast(prefix, self.model, age)
        r["scored"] = clock_sample(self.clock)
        require(
            forecast["prefix_sha256"] == r["prefix_sha256"]
            and forecast["execution_allowed"] is False
            and forecast["version"] == self.model.version
            and forecast["age"] == age
            and forecast["jetton"] == a
            and forecast["t0"] == self.activated[a],
            "Entry model returned a different probe",
        )
        return {
            "seq": r["seq"],
            "kind": job.kind,
            "prefix": prefix,
            "ordered_transactions": identities,
            "forecast": forecast,
            "index_frontier_independently_verified": False,
        }

    def attempt(self, job):
        stamp = clock_sample(self.clock)
        now = stamp["utc_ns"]
        reserved = min(
            (
                j.due - 20_000_000
                for j in self.pending
                if j.due > now and j.kind in ("early30", "early33")
            ),
            default=self.read_until,
        )
        limit = min(
            HTTP_BUDGET,
            self.read_until - now,
            self.mono_end - stamp["mono_ns"],
            job.deadline - now,
            reserved - now,
        )
        if limit < MIN_BUDGET:
            return False
        begin, end, page = self.query(job, now)
        url = request_url(job.account, begin, end, page)
        if job.kind == "factory":
            self.poll_due = (
                self.start * NS + ((now - self.start * NS) // POLL + 1) * POLL
            )
        else:
            self.pending.remove(job)
        self.seq += 1
        self.ready_mono = stamp["mono_ns"] + GAP
        r = {
            "seq": self.seq,
            "kind": job.kind,
            "account": job.account,
            "scheduled_utc_ns": job.due,
            "deadline_utc_ns": job.deadline,
            "query_from": begin,
            "query_to_exclusive": end,
            "limit": page,
            "url": url,
            "start": stamp,
            "budget_ns": limit,
        }
        details, raw = self.get(url, limit)
        r.update(details)
        started = r.get("get_started", stamp)
        self.ready_mono = max(self.ready_mono, started["mono_ns"] + GAP)
        self.total += len(raw)
        forecast = None
        receipt = r.get("receipt")
        r["error"] = r["wire_error"]
        if r["error"] is None and (
            receipt is None
            or not now
            <= started["utc_ns"]
            <= receipt["utc_ns"]
            < min(self.stop * NS, job.deadline)
            or not stamp["mono_ns"]
            <= started["mono_ns"]
            <= receipt["mono_ns"]
            <= stamp["mono_ns"] + limit
        ):
            r["error"] = "receipt_outside_timed_slot"
        if r["error"] is None:
            try:
                forecast = self.parse(job, r, raw)
            except (*feed.ERRORS, EOFError, OSError) as exc:
                r.update(error=type(exc).__name__, reason=str(exc)[:240])
        r["processing_finished"] = clock_sample(self.clock)
        if raw:
            filename = f"wire/{self.seq:05d}.bin"
            publish_once(self.root / filename, raw)
            r.update(raw_file=filename, raw_sha256=sha(raw), raw_bytes=len(raw))
        append(self.request_log, r)
        if forecast is not None:
            self.deliver(job, r, forecast)
        code = r.get("status")
        if (
            code is not None
            and code != 200
            and code not in (408, 429, 500, 502, 503, 504)
        ):
            self.halt = "http_access_or_protocol_refusal"
        if code in (408, 429, 500, 502, 503, 504):
            backoff = max(
                15 if code == 429 else 5, feed.idx.retry_seconds(r.get("retry_after"))
            )
            self.ready_mono = max(
                self.ready_mono, self.clock.monotonic_ns() + int(backoff * NS)
            )
        if (
            job.kind == "activation"
            and job.account not in self.activated
            and r.get("reason") != "InitMeme activation aborted"
        ):
            due = self.clock.time_ns() + RETRY
            if due + MIN_BUDGET < job.deadline:
                self.pending.append(Job(job.kind, job.account, due, job.deadline))
        return True

    def deliver(self, job, r, forecast):
        key = f"{r['seq']:05d}.json"
        raw = encode(forecast | {"raw_sha256": r.get("raw_sha256")}, pretty=True)
        publish_once(self.root / "deliveries" / key, raw)
        delivered = clock_sample(self.clock)
        after_inference = (
            r["scored"]["utc_ns"] <= delivered["utc_ns"]
            and r["scored"]["mono_ns"] <= delivered["mono_ns"]
        )
        entry_deadline = forecast["forecast"]["entry_utc"] * NS
        # The receipt is separate so this clock can truthfully follow durable delivery.
        receipt = encode(
            {
                "seq": r["seq"],
                "delivery_sha256": sha(raw),
                "delivered_utc_ns": delivered["utc_ns"],
                "delivered_monotonic_ns": delivered["mono_ns"],
                "local_delivery_cutoff_ns": job.deadline,
                "entry_deadline_utc_ns": entry_deadline,
                "before_deadline": after_inference
                and delivered["utc_ns"] < job.deadline,
                "before_entry_deadline": after_inference
                and delivered["utc_ns"] < entry_deadline,
                "consumer_read_verified": False,
            },
            pretty=True,
        )
        publish_once(self.root / "receipts" / key, receipt)
        self.delivery_pins[key], self.receipt_pins[key] = sha(raw), sha(receipt)

    def run(self):
        while (
            self.seq < self.max_requests
            and self.total + MAX_BODY + 1 <= MAX_TOTAL_BODY
            and self.halt is None
        ):
            now = self.clock.time_ns()
            if now >= self.read_until or self.clock.monotonic_ns() >= self.mono_end:
                break
            if self.clock.monotonic_ns() < self.ready_mono or now < self.start * NS:
                self.pause(now)
                continue
            job = self.choose(now)
            if job is None or not self.attempt(job):
                self.pause(now)
        reason = self.halt or (
            "request_budget"
            if self.seq >= self.max_requests
            else "wire_budget"
            if self.total + MAX_BODY + 1 > MAX_TOTAL_BODY
            else "window_closed"
        )
        for job in self.pending:
            self.note(
                "skipped",
                account=job.account,
                kind=job.kind,
                due_ns=job.due,
                reason=reason,
            )
        return {
            "requests": self.seq,
            "wire_bytes": self.total,
            "discoveries": len(self.found),
            "activations": len(self.activated),
            "deliveries": self.delivery_pins,
            "receipts": self.receipt_pins,
            "end_reason": reason,
        }


def run(
    root: Path, start_utc: int, stop_utc: int, model_pin: str, *, max_requests: int
):
    """Run one bounded public-read observation. No order transport or background work."""
    bounds(start_utc, stop_utc, model_pin, max_requests)
    requested = clock_sample(time)
    request_ns = requested["utc_ns"]
    require(
        request_ns < stop_utc * NS - CLOSE_MARGIN,
        "Observation window is already closed",
    )
    require(
        (start_utc - START_EARLY_SECONDS) * NS
        <= request_ns
        <= (start_utc + START_LATE_SECONDS) * NS,
        "Foreground probe start must be from 45 seconds before to 8 seconds after the window begins",
    )
    require(
        threading.current_thread() is threading.main_thread(),
        "Run the live probe in the foreground main thread",
    )
    require(
        signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
        "Another HTTP timer is active",
    )
    model = lab_entry_model.load(model_pin)
    require(model.version == model_pin, "Entry model differs from its pin")
    wait = (start_utc - 5) * NS - time.time_ns()
    if wait > 0:
        time.sleep(wait / NS)
    with exclusive_reader():
        after_lease = time.time_ns()
        require(
            after_lease < stop_utc * NS - CLOSE_MARGIN
            and after_lease <= (start_utc + START_LATE_SECONDS) * NS,
            "Reader lease arrived after probe admission",
        )
        return _capture(root, start_utc, stop_utc, model, max_requests, requested)


def _capture(root, start_utc, stop_utc, model, max_requests, requested):
    root = Path(root).absolute()
    require(root.resolve() == root, "Redirected observation root")
    root.mkdir(exist_ok=True, parents=True)
    plan = {
        "schema": SCHEMA,
        "start_utc": start_utc,
        "stop_utc_exclusive": stop_utc,
        "run_requested": requested,
        "admission_offsets_seconds": [-START_EARLY_SECONDS, START_LATE_SECONDS],
        "closure_margin_ns": CLOSE_MARGIN,
        "minimum_get_gap_ns": GAP,
        "factory_poll_ns": POLL,
        "offsets": OFFSETS,
        "model_sha256": model.version,
        "code_sha256": digest(__file__),
        "source_sha256": {
            m.__name__: digest(m.__file__)
            for m in (feed, feed.idx, earliness, lab_entry_model)
        },
        "max_requests": max_requests,
        "wire_byte_cap": MAX_TOTAL_BODY,
        "api": feed.API,
        "execution_allowed": False,
    }
    owned = (
        "probe_plan.json",
        "requests.jsonl",
        "jobs.jsonl",
        "probe_end.json",
        "wire",
        "deliveries",
        "receipts",
    )
    require(
        not any((root / n).exists() or (root / n).is_symlink() for n in owned),
        "Observation root already contains probe evidence",
    )
    publish_once(root / "probe_plan.json", encode(plan, pretty=True))
    for name in ("wire", "deliveries", "receipts"):
        (root / name).mkdir()
    with (
        (root / "requests.jsonl").open("xb") as requests,
        (root / "jobs.jsonl").open("xb") as jobs,
    ):
        started = clock_sample(time)
        probe = Observer(
            root,
            start_utc,
            stop_utc,
            model,
            http_transport(time),
            time,
            max_requests,
            requests,
            jobs,
        )
        out = probe.run()
    result = out | {
        "schema": SCHEMA,
        "plan_sha256": digest(root / "probe_plan.json"),
        "requests_sha256": digest(root / "requests.jsonl"),
        "jobs_sha256": digest(root / "jobs.jsonl"),
        "process_started": started,
        "process_finished": clock_sample(time),
        "execution_allowed": False,
    }
    publish_once(root / "probe_end.json", encode(result, pretty=True))
    return result
