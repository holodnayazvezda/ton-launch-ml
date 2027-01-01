"""Measure delivery of independent +15s TON prefixes and locally acknowledged forecasts."""

from __future__ import annotations

import argparse
import math
import re
import signal
import sys
import threading
import time
from collections import Counter
from importlib import import_module
from itertools import pairwise
from statistics import median

from . import lab_early_probe as probe
from . import lab_first15_live_source as source
from .core import END, HOME, ROOT, digest, encode, read, require, utc
from .inference import make_prefix
from .verify import lines

BASE = HOME / "lab_first15_probe"
PLAN = BASE / "plan.json"
SCHEMA = "ton-lab-first15-probe-v1"
REPORT_SCHEMA = "ton-lab-first15-probe-comparison-v1"
NS = probe.NS
AGE = 15
ENTRY = 20
SPAN = 900
LIMIT = 245
POLL_MS = 25
DRIFT_NS = 100_000_000
EARLY = {"early15": 15, "early17": 17}
FILES = ("open.json", "requests.jsonl", "jobs.jsonl", "acknowledgements.jsonl")
FOLDERS = ("wire", "deliveries", "receipts", "ack")
CODE = (
    "ton_ml_latency.py",
    "ton_ml_indexed.py",
    "ton_ml_window.py",
    "tonml/core.py",
    "tonml/inference.py",
    "tonml/earliness.py",
    "tonml/public_reader.py",
    "tonml/context_refresh_guard.py",
    "tonml/lab_early_probe.py",
    "tonml/lab_entry_forward.py",
    "tonml/lab_first15_live_source.py",
    "tonml/lab_first15_model.py",
    "tonml/lab_first15_forward.py",
    "tonml/lab_first15_probe.py",
)
SLOTS = (
    ("2335", "2026-12-29", 23, 35, 0),
    ("0130", "2026-12-30", 1, 30, 1),
    ("0330", "2026-12-30", 3, 30, 1),
    ("0730", "2026-12-30", 7, 30, 2),
    ("0930", "2026-12-30", 9, 30, 2),
    ("1115", "2026-12-30", 11, 15, 2),
)
PAIR_HEADS = ("adaptive", "fixed80")
MARKET_FIELDS = {
    "market_probabilities",
    "positive_cash_weight_share",
    "raw_mark_before_limits",
}
NAME = re.compile(r"[0-9]{5}\.json")


def _pin(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def schedule():
    output = {}
    for key, day, hour, minute, i in SLOTS:
        start = utc(day) + hour * 3600 + minute * 60
        stop = start + SPAN
        window = source.SUPPLEMENTAL[i]
        lo, hi = probe.guard.d.dates(window)
        require(lo <= start < stop <= hi, "Probe slot outside canonical archive")
        probe.bounds(start, stop, "0" * 64, LIMIT)
        output[key] = {"start": start, "stop": stop, "window": window}
    return output


def specification(model_pin, archive_plan_pin):
    require(
        _pin(model_pin) and _pin(archive_plan_pin),
        "Use exact model and archive plan SHA-256 values",
    )
    registered = _forward().issued(archive_plan_pin)
    require(
        registered["model"] == model_pin
        and set(registered["windows"]) == set(source.SUPPLEMENTAL)
        and registered["execution_allowed"] is registered["delivery_verified"] is False,
        "Probe model and windows differ from the original +15 publication",
    )
    return {
        "schema": SCHEMA,
        "slots": schedule(),
        "archive_registered_ns": registered["registered_ns"],
        "model": model_pin,
        "archive_plan": archive_plan_pin,
        "clock_seconds": [AGE, ENTRY],
        "poll_ages": EARLY,
        "max_reads_per_slot": LIMIT,
        "min_get_gap_ns": probe.GAP,
        "factory_poll_ns": probe.POLL,
        "wire_byte_cap": probe.MAX_TOTAL_BODY,
        "local_reader_poll_ms": POLL_MS,
        "clock_drift_cap_ns": DRIFT_NS,
        "startup_seconds": [-probe.START_EARLY_SECONDS, probe.START_LATE_SECONDS],
        "closure_margin_ns": probe.CLOSE_MARGIN,
        "api": probe.feed.API,
        "code": {relative: digest(ROOT / relative) for relative in CODE},
        "execution_allowed": False,
        "delivery_verified": False,
    }


def _output(path):
    require(
        path.is_absolute() and path.resolve() == path and not path.is_symlink(),
        "Redirected probe evidence",
    )
    return path


def publish(path, raw):
    """Reuse identical bytes without changing their original publication or any timestamp."""
    _output(path)
    try:
        probe.publish_once(path, raw)
    except FileExistsError:
        require(
            _output(path).read_bytes() == raw,
            "Immutable probe file differs: " + path.name,
        )
    return probe.sha(raw)


def register(model_pin, archive_plan_pin):
    """Explicit local registration, before the first slot. Never starts the probe."""
    spec = specification(model_pin, archive_plan_pin)
    if _output(PLAN).exists():
        old = digest(PLAN)
        require(
            check(old) == {**spec, "registered_ns": read(PLAN, old)["registered_ns"]},
            "Probe already registered differently",
        )
        return old
    now = time.time_ns()
    require(
        spec["archive_registered_ns"]
        <= now
        < min(s["start"] for s in spec["slots"].values()) * NS,
        "Registration is late or before the original archive registration",
    )
    BASE.mkdir(parents=True, exist_ok=True)
    return publish(PLAN, encode({**spec, "registered_ns": now}, pretty=True))


def check(pin):
    require(_pin(pin), "Supply the original probe plan SHA-256")
    plan = read(_output(PLAN), pin)
    expected = specification(plan["model"], plan["archive_plan"])
    stamp = plan["registered_ns"]
    require(
        type(stamp) is int
        and expected["archive_registered_ns"] <= stamp <= time.time_ns()
        and stamp < min(s["start"] for s in expected["slots"].values()) * NS
        and plan == {**expected, "registered_ns": stamp},
        "Different probe plan or late registration",
    )
    return plan


def _model():
    return import_module("tonml.lab_first15_model")


def _forward():
    return import_module("tonml.lab_first15_forward")


def slot_root(slot):
    require(slot in schedule(), "Unknown registered slot")
    return _output(BASE / "runs" / slot)


def item(root, folder, name):
    require(NAME.fullmatch(name) is not None, "Malformed delivery filename")
    return _output(root / folder / name)


def _ns(moment):
    require(
        type(moment) is dict
        and moment.keys() == {"utc_ns", "mono_ns"}
        and all(type(v) is int and v >= 0 for v in moment.values())
        and moment["utc_ns"] > 0,
        "Malformed paired clock sample",
    )
    return moment["utc_ns"], moment["mono_ns"]


def _clocks(stamps, origin):
    points = list(map(_ns, stamps))
    drift = max((abs(a - b - origin) for a, b in points), default=0)
    ordered = all(a <= c and b <= d for (a, b), (c, d) in pairwise(points))
    return drift, drift <= DRIFT_NS and ordered


def _admitted(stamp, start):
    return (
        (start - probe.START_EARLY_SECONDS) * NS
        <= stamp
        <= (start + probe.START_LATE_SECONDS) * NS
    )


def closed_prefix(pair, rows, t0):
    """Validate a half-open +15s response and use the exact archive CLIPPED schema."""
    feed = probe.feed
    launch = feed.activation(pair, rows)
    require(launch["activation_utc"] == t0, "Activation changed between timed reads")
    ordered = feed.idx.chain(rows, launch["account"])
    require(
        ordered
        and all(
            t0 <= tx["now"] < t0 + AGE and tx.get("finality") == "finalized"
            for tx in ordered
        ),
        "The +15s response contains a late, missing or unfinalized transaction",
    )
    state, events = (0, 0, False), []
    for tx in ordered:
        transaction = feed.idx.transaction(tx, t0)
        event = feed.idx.trade(tx, transaction)
        if event is not None:
            state = feed.idx.curve_step(launch["parameters"], state, transaction, event)
            events.append(event)
    payload = make_prefix(launch, events, feed.FACTORY)
    payload.update(schema=probe.earliness.CLIPPED, through_utc_exclusive=t0 + AGE)
    _, _, age = probe.earliness._validated(payload)
    require(age == AGE, "Changed closed wire schema or observation age")
    return payload, [_identity(tx) for tx in ordered]


def _identity(tx):
    return [probe.feed.idx.number(tx["lt"]), probe.feed.idx.hexhash(tx["hash"])]


def _prob(v):
    return type(v) in (float, int) and 0 <= v <= 1 and math.isfinite(v)


def forecast_fields(result, prefix):
    launch, _, age = probe.earliness._validated(prefix)
    require(
        age == AGE
        and prefix["schema"] == probe.earliness.CLIPPED
        and result["t0"] == launch["activation_utc"]
        and result["jetton"] == launch["account"].upper()
        and result["age"] == AGE
        and result["entry_utc"] == result["t0"] + ENTRY
        and result["through_utc_exclusive"] == result["t0"] + AGE
        and result["clock_seconds"]
        == {"adaptive": [AGE, ENTRY, 75, 80, 200], "fixed80": [AGE, ENTRY, 80]}
        and result["prefix_sha256"] == probe.sha(encode(prefix))
        and result["prefix_schema"] == prefix["schema"]
        and result["status"] in ("ok", "blocked", "unavailable", "before_publication")
        and type(result["history_status"]) is str
        and result["execution_allowed"] is result["delivery_verified"] is False,
        "Different launch, versioned prefix, clock or forecast status",
    )
    paused = result["status"] == "before_publication"
    require(
        _pin(result["version"]) or paused and result["version"] is None,
        "Forecast has no expected release identity",
    )
    require(
        (
            result["train_until"] is None
            if paused
            else type(result["train_until"]) is int
            and result["train_until"] < result["t0"]
        )
        and (
            result["history_until"] is None
            and result["history_sha256"] is None
            or type(result["history_until"]) is int
            and result["history_until"] < result["t0"]
            and _pin(result["history_sha256"])
        ),
        "Invalid model or participant history maturity",
    )
    for name in PAIR_HEADS:
        arm = result[name]
        if arm is None and (paused or result["status"] == "unavailable"):
            continue
        require(
            type(arm) is dict and arm.keys() == MARKET_FIELDS,
            "Incomplete adaptive or fixed forecast profile",
        )
        probabilities = arm["market_probabilities"]
        if probabilities is not None:
            require(
                type(probabilities) is dict
                and "up20_low" in probabilities
                and all(_prob(v) for v in probabilities.values()),
                "Invalid market probability in model delivery",
            )
        require(
            arm["positive_cash_weight_share"] is None
            or _prob(arm["positive_cash_weight_share"]),
            "Invalid signed cash share",
        )
        require(
            arm["raw_mark_before_limits"] is None
            or type(arm["raw_mark_before_limits"]) is bool,
            "Malformed signed cutoff",
        )
        if result["status"] == "ok":
            require(
                probabilities is not None,
                "An OK result needs probabilities in both branches",
            )


class Observer(probe.Observer):
    """Reuse the original public GET engine and reserve only the two +15 snapshot jobs."""

    def __init__(self, *args, scorer, **kwargs):
        super().__init__(*args, **kwargs)
        self.scorer = scorer

    def choose(self, now):
        self.expire(now)
        due = [job for job in self.pending if job.due <= now]
        early = [job for job in due if job.kind in EARLY]
        if early:
            return min(early, key=lambda job: (job.deadline, job.due, job.account))
        # Reserve enough time for a complete in-flight GET as well as rate spacing.
        near = min(
            (job.due for job in self.pending if job.kind in EARLY),
            default=None,
        )
        if near is not None and near < now + probe.HTTP_BUDGET + 20_000_000:
            return None
        if due:
            return min(due, key=lambda job: (job.deadline, job.due, job.account))
        if self.poll_due <= now:
            return probe.Job(
                "factory", probe.feed.FACTORY, self.poll_due, self.read_until
            )
        return None

    def schedule(self, account, t0, activation_ready):
        for kind, offset in EARLY.items():
            due = (t0 + offset) * NS
            deadline = min(self.read_until, (t0 + ENTRY) * NS)
            if activation_ready >= due or due + probe.MIN_BUDGET > deadline:
                self.note(
                    "skipped",
                    account=account,
                    kind=kind,
                    due_ns=due,
                    reason="activation_after_scheduled_poll"
                    if activation_ready >= due
                    else "clipped_by_window_close",
                )
            else:
                self.pending.append(probe.Job(kind, account, due, deadline))

    def query(self, job, now):
        if job.kind not in EARLY:
            return super().query(job, now)
        t0 = self.activated[job.account]
        return t0, t0 + AGE, 1000

    def parse(self, job, record, wire):
        if job.kind not in EARLY:
            return super().parse(job, record, wire)
        transactions = probe.decode_body(wire, record)
        account = job.account
        prefix, keys = closed_prefix(
            self.found[account], transactions, self.activated[account]
        )
        record["parsed"] = probe.clock_sample(self.clock)
        record["prefix_sha256"] = probe.sha(encode(prefix))
        record["chain_sha256"] = probe.sha(encode(keys))
        model_result = self.scorer(prefix, self.model)
        record["scored"] = probe.clock_sample(self.clock)
        forecast_fields(model_result, prefix)
        require(
            model_result["version"] == self.model.version,
            "Loaded probe model pin changed",
        )
        return {
            "seq": record["seq"],
            "kind": job.kind,
            "prefix": prefix,
            "ids": keys,
            "forecast": model_result,
        }

    def deliver(self, job, record, result):
        name = f"{record['seq']:05d}.json"
        data = encode({**result, "raw_sha256": record["raw_sha256"]}, pretty=True)
        probe.publish_once(item(self.root, "deliveries", name), data)
        receipt = {
            "seq": record["seq"],
            "delivery_sha256": probe.sha(data),
            "saved": probe.clock_sample(self.clock),
            "deadline_ns": job.deadline,
            "entry_ns": (result["forecast"]["t0"] + ENTRY) * NS,
        }
        raw_receipt = encode(receipt, pretty=True)
        probe.publish_once(item(self.root, "receipts", name), raw_receipt)
        self.delivery_pins[name], self.receipt_pins[name] = (
            probe.sha(data),
            probe.sha(raw_receipt),
        )


def _receipt(root, name, pin=None):
    raw = item(root, "receipts", name).read_bytes()
    receipt_sha = probe.sha(raw)
    require(pin is None or pin == receipt_sha, "Publication receipt hash changed")
    receipt = probe.feed.idx.decode(raw)
    delivery = read(item(root, "deliveries", name), receipt["delivery_sha256"])
    require(
        receipt["seq"] == delivery["seq"] == int(name[:-5])
        and delivery["kind"] in EARLY
        and _pin(delivery["raw_sha256"])
        and type(receipt["deadline_ns"]) is int
        and receipt["deadline_ns"] <= receipt["entry_ns"]
        and receipt["entry_ns"] == (delivery["forecast"]["t0"] + ENTRY) * NS,
        "Detached local publication receipt",
    )
    _ns(receipt["saved"])
    forecast_fields(delivery["forecast"], delivery["prefix"])
    return receipt, receipt_sha, delivery


def acknowledge(root, name, clock):
    receipt, pin, _ = _receipt(root, name)
    body = {
        "seq": receipt["seq"],
        "receipt_sha256": pin,
        "delivery_sha256": receipt["delivery_sha256"],
        "read": probe.clock_sample(clock),
    }
    raw = encode(body, pretty=True)
    probe.publish_once(item(root, "ack", name), raw)
    return {
        "seq": body["seq"],
        "ack_sha256": probe.sha(raw),
        "ack_saved": probe.clock_sample(clock),
    }


def listen(root, stop, errors, clock):
    try:
        seen = set()
        with _output(root / "acknowledgements.jsonl").open("xb") as target:
            while True:
                ending = stop.is_set()
                for path in sorted(_output(root / "receipts").iterdir()):
                    # A hidden same-directory staging file may exist during atomic publication.
                    if NAME.fullmatch(path.name) is None:
                        require(
                            path.name.startswith(".staging-"),
                            "Unexpected local receipt",
                        )
                        continue
                    if path.name not in seen:
                        probe.append(target, acknowledge(root, path.name, clock))
                        seen.add(path.name)
                if ending:
                    return
                stop.wait(POLL_MS / 1000)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        errors.append(exc)


def _opening(pin, slot, plan, stamp):
    return {
        "schema": SCHEMA,
        "plan": pin,
        "slot": slot,
        "window": plan["slots"][slot]["window"],
        "model": plan["model"],
        "open": stamp,
        "execution_allowed": False,
        "delivery_verified": False,
    }


def _capture(root, pin, slot, plan, model, kit, *, transport, clock):
    span = plan["slots"][slot]
    start, stop = span["start"], span["stop"]
    opened = probe.clock_sample(clock)
    require(
        plan["registered_ns"] <= opened["utc_ns"]
        and _admitted(opened["utc_ns"], start),
        "The public reader became available after the registered admission deadline",
    )
    root.mkdir(exist_ok=False, parents=True)
    probe.publish_once(
        root / "open.json", encode(_opening(pin, slot, plan, opened), pretty=True)
    )
    for name in FOLDERS:
        (root / name).mkdir()
    stopping, failures = threading.Event(), []
    reader = threading.Thread(
        target=listen,
        args=(root, stopping, failures, clock),
        name="first15-disk-reader",
    )
    reader.start()
    try:
        with (
            (root / "requests.jsonl").open("xb") as request_log,
            (root / "jobs.jsonl").open("xb") as jobs,
        ):
            started = probe.clock_sample(clock)
            observer = Observer(
                root,
                start,
                stop,
                kit,
                transport,
                clock,
                LIMIT,
                request_log,
                jobs,
                scorer=model.forecast,
            )
            summary = observer.run()
            finished = probe.clock_sample(clock)
    finally:
        stopping.set()
        reader.join(timeout=10)
    require(
        not failures and not reader.is_alive(),
        "Separate local reader failed and this slot remains partial",
    )
    by_sequence = _ack_index(root)
    require(
        set(summary["deliveries"])
        == set(summary["receipts"])
        == {f"{i:05d}.json" for i in by_sequence},
        "A model delivery did not receive a durable local acknowledgement",
    )
    closure = {
        "schema": SCHEMA,
        "plan": pin,
        "slot": slot,
        "model": plan["model"],
        "files": {name: digest(_output(root / name)) for name in FILES},
        "started": started,
        "finished": finished,
        "closed": probe.clock_sample(clock),
        "summary": summary,
        "execution_allowed": False,
        "delivery_verified": False,
    }
    return _finished(
        slot, publish(root / "closure.json", encode(closure, pretty=True)), closure
    )


def _finished(slot, pin, closure):
    return {
        "slot": slot,
        "receipt": pin,
        "requests": closure["summary"]["requests"],
        "acknowledged": len(closure["summary"]["receipts"]),
        "end_reason": closure["summary"]["end_reason"],
        "execution_allowed": False,
        "delivery_verified": False,
    }


def sample(plan_pin, slot):
    """Explicit capture. Never restarts a missed or partly published slot."""
    plan = check(plan_pin)
    root = slot_root(slot)
    if root.exists():
        path = _output(root / "closure.json")
        require(
            path.is_file(), "Partial slot retained. The capture cannot be restarted."
        )
        external = digest(path)
        verified = local_evidence(plan_pin, slot, external, plan=plan)
        return _finished(slot, external, verified["closure"])
    span = plan["slots"][slot]
    start = span["start"]
    require(
        _admitted(time.time_ns(), start), "Capture outside the registered start range"
    )
    require(
        threading.current_thread() is threading.main_thread()
        and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0),
        "Use an unused foreground public reader",
    )
    model = _model()
    kit = model.load(expected=plan["model"])
    require(kit.version == plan["model"], "Loaded probe model pin changed")
    wait = (start - 5) * NS - time.time_ns()
    if wait > 0:
        time.sleep(wait / NS)
    with probe.exclusive_reader():
        return _capture(
            root,
            plan_pin,
            slot,
            plan,
            model,
            kit,
            transport=probe.http_transport(time),
            clock=time,
        )


def _ack_index(root):
    records = lines(_output(root / "acknowledgements.jsonl"))
    by_seq = {}
    for row in records:
        seq = row["seq"]
        require(
            row.keys() == {"seq", "ack_sha256", "ack_saved"}
            and type(seq) is int
            and 0 < seq <= LIMIT
            and seq not in by_seq
            and _pin(row["ack_sha256"]),
            "Incorrect local acknowledgement index",
        )
        _ns(row["ack_saved"])
        by_seq[seq] = row
    return by_seq


def _raw_response(root, seq, record):
    if "raw_file" not in record:
        require(
            "raw_sha256" not in record and "raw_bytes" not in record,
            "Detached raw request digest",
        )
        return b"", None
    filename = f"{seq:05d}.bin"
    require(record["raw_file"] == "wire/" + filename, "Different raw request filename")
    raw = _output(root / "wire" / filename).read_bytes()
    require(
        0 < len(raw) == record["raw_bytes"] <= probe.MAX_BODY + 1
        and probe.sha(raw) == record["raw_sha256"],
        "Raw request bytes changed",
    )
    return raw, filename


def _request(record, seq, limits, previous):
    start, stop = limits["start"], limits["stop"]
    label = record["kind"]
    ready = record.get("get_started", record["start"])
    first, _ = _ns(record["start"])
    sent, sent_mono = _ns(ready)
    left, right = record["query_from"], record["query_to_exclusive"]
    require(
        seq == record["seq"]
        and label in ("factory", "activation", *EARLY)
        and (label == "factory") == (record["account"] == probe.feed.FACTORY)
        and start * NS <= first <= sent < stop * NS
        and (previous is None or sent_mono >= previous + probe.GAP)
        and start <= left < right <= stop
        and record["limit"] == (1 if label == "activation" else 1000)
        and record["url"]
        == probe.request_url(record["account"], left, right, record["limit"])
        and record["scheduled_utc_ns"] <= first
        and probe.MIN_BUDGET <= record["budget_ns"] <= probe.HTTP_BUDGET
        and first + record["budget_ns"]
        <= record["deadline_utc_ns"]
        <= stop * NS - probe.CLOSE_MARGIN,
        "Invalid public request schedule, URL, budget or spacing",
    )
    return sent_mono


def _check_success(record, wire):
    require(
        wire
        and record["status"] == 200
        and record["wire_error"] is None
        and "parsed" in record
        and "get_started" in record
        and _ns(record["receipt"])[0] < record["deadline_utc_ns"]
        and _ns(record["start"])[1]
        <= _ns(record["get_started"])[1]
        <= _ns(record["receipt"])[1]
        <= _ns(record["start"])[1] + record["budget_ns"]
        and "wire_finished" in record,
        "Successful request lacks a complete and timely raw response",
    )
    return probe.decode_body(wire, record)


def _verify_delivery(
    root, record, closure, acknowledged, pair, transactions, t0, origin, model, kit
):
    seq = record["seq"]
    name = f"{seq:05d}.json"
    pins = closure["summary"]
    receipt, pin, body = _receipt(root, name, pins["receipts"][name])
    local = read(item(root, "ack", name), acknowledged["ack_sha256"])
    prefix, keys = closed_prefix(pair, transactions, t0)
    forecast = model.forecast(prefix, kit)
    forecast_fields(forecast, prefix)
    results = (
        record["start"],
        record["get_started"],
        record["headers"],
        record["receipt"],
        record["wire_finished"],
        record["parsed"],
        record["scored"],
        record["processing_finished"],
        receipt["saved"],
        local["read"],
        acknowledged["ack_saved"],
    )
    stop = receipt["deadline_ns"]
    drift, consistent = _clocks(results, origin)
    ack_utc, ack_mono = _ns(acknowledged["ack_saved"])
    require(
        pins["deliveries"][name] == receipt["delivery_sha256"]
        and local.keys() == {"seq", "receipt_sha256", "delivery_sha256", "read"}
        and local["seq"] == acknowledged["seq"] == seq
        and local["receipt_sha256"] == pin
        and local["delivery_sha256"] == receipt["delivery_sha256"]
        and body["kind"] == record["kind"]
        and body["raw_sha256"] == record["raw_sha256"]
        and body["prefix"] == prefix
        and body["ids"] == keys
        and body["forecast"] == forecast
        and record["prefix_sha256"] == forecast["prefix_sha256"]
        and record["chain_sha256"] == probe.sha(encode(keys))
        and stop == record["deadline_utc_ns"]
        and receipt["entry_ns"] == (t0 + ENTRY) * NS
        and _ns(record["get_started"])[0] >= (t0 + AGE) * NS
        and ack_utc <= _ns(closure["closed"])[0]
        and ack_mono <= _ns(closure["closed"])[1],
        "Stored forecast, raw prefix, acknowledgement, or deadline changed",
    )
    require(
        forecast["version"] == closure["model"] == kit.version,
        "Model release pin changed",
    )
    return {
        "seq": seq,
        "kind": record["kind"],
        "account": forecast["jetton"],
        "t0": t0,
        "transactions": len(keys),
        "prefix_sha256": forecast["prefix_sha256"],
        "chain_sha256": record["chain_sha256"],
        "forecast": forecast,
        "clock_drift_ns": drift,
        "clocks_usable": consistent,
        "locally_acknowledged_on_time": consistent
        and ack_utc < stop
        and ack_mono < stop - origin,
        "get_after_boundary_ms": (_ns(record["get_started"])[0] - (t0 + AGE) * NS)
        / 1e6,
        "receipt_after_boundary_ms": (_ns(record["receipt"])[0] - (t0 + AGE) * NS)
        / 1e6,
        "parsed_after_boundary_ms": (_ns(record["parsed"])[0] - (t0 + AGE) * NS) / 1e6,
        "inference_ms": (_ns(record["scored"])[1] - _ns(record["parsed"])[1]) / 1e6,
        "ack_after_boundary_ms": (ack_utc - (t0 + AGE) * NS) / 1e6,
    }


def _verified_local(root, limits, closure, opening, model, kit):
    records = lines(_output(root / "requests.jsonl"))
    notes = lines(_output(root / "jobs.jsonl"))
    acknowledgements = _ack_index(root)
    summary = closure["summary"]
    require(len(records) == summary["requests"] <= LIMIT, "Exceeded public request cap")
    opened_utc, opened_mono = _ns(opening["open"])
    start_utc, start_mono = _ns(closure["started"])
    origin = start_utc - start_mono
    worst, valid = _clocks(
        [opening["open"], closure["started"], closure["finished"], closure["closed"]],
        origin,
    )
    require(
        opened_utc <= start_utc
        and opened_mono <= start_mono
        and _ns(closure["closed"])[0] <= time.time_ns(),
        "Local closure timestamps changed",
    )
    keys = {f"{i:05d}.json" for i in acknowledgements}
    require(
        keys == set(summary["deliveries"]) == set(summary["receipts"]),
        "Unmatched published local receipts",
    )
    for folder in ("deliveries", "receipts", "ack"):
        require(
            keys == {p.name for p in _output(root / folder).iterdir()},
            "Missing or orphaned delivery artifacts",
        )
    file_keys, held = set(), []
    found, active, discovery, activated = {}, {}, {}, {}
    factory_polls = []
    bytes_seen = 0
    last_request = None
    attempted = set()
    for seq, request in enumerate(records, start=1):
        last_request = _request(request, seq, limits, last_request)
        raw, name = _raw_response(root, seq, request)
        if name is not None:
            file_keys.add(name)
            bytes_seen += len(raw)
        marks = [
            request[k]
            for k in (
                "start",
                "get_started",
                "headers",
                "receipt",
                "wire_finished",
                "parsed",
                "scored",
                "processing_finished",
            )
            if k in request
        ]
        drift, right = _clocks(marks, origin)
        worst = max(worst, drift)
        valid = valid and right
        require(
            _ns(request["start"])[0] >= start_utc
            and _ns(request["processing_finished"])[0] <= _ns(closure["finished"])[0],
            "A logged public request falls outside the collector run",
        )
        label, account = request["kind"], request["account"]
        left, right_boundary = request["query_from"], request["query_to_exclusive"]
        if label == "factory":
            require(
                left == limits["start"]
                and right_boundary <= _ns(request["start"])[0] // NS + 1,
                "Factory GET extends beyond the real poll second",
            )
        elif label == "activation":
            require(
                account in found and account not in active,
                "Activation read has no pending Factory deployment",
            )
            require(
                left == found[account][0]["factory_tx"]["chain_utc"]
                and right_boundary
                <= min(left + 60, _ns(request["start"])[0] // NS + 1),
                "Activation GET extends beyond its schedule",
            )
        else:
            require(
                account in active and (account, label) not in attempted,
                "Unbound or duplicated independent early GET",
            )
            t0 = active[account]
            require(
                left == t0
                and right_boundary == t0 + AGE
                and request["deadline_utc_ns"]
                == min((t0 + ENTRY) * NS, limits["stop"] * NS - probe.CLOSE_MARGIN)
                and request["scheduled_utc_ns"] == (t0 + EARLY[label]) * NS
                and activated[account][1] < request["scheduled_utc_ns"],
                "Early observation does not match its original scheduled snapshot",
            )
            attempted.add((account, label))
        if request["error"] is not None:
            require(
                seq not in acknowledgements, "An errored HTTP response was acknowledged"
            )
            continue
        txs = _check_success(request, raw)
        if label == "factory":
            stamp = _ns(request["parsed"])[0]
            finalized = [tx for tx in txs if tx["finality"] == "finalized"]
            require(
                len(txs) - len(finalized) == request["unfinalized_factory_rows"],
                "Changed Factory finality accounting",
            )
            for key, pair in probe.feed.factory_candidates(
                probe.feed.idx.chain(finalized, account)
            ).items():
                require(
                    key not in found or pair[0] == found[key][0],
                    "Conflicting Factory deployment",
                )
                found.setdefault(key, pair)
                discovery.setdefault(key, (seq, stamp))
            factory_polls.append(stamp)
        elif label == "activation":
            t0 = probe.feed.activation(found[account], txs)["activation_utc"]
            require(
                limits["start"] <= t0 < limits["stop"],
                "Activation falls outside its slot",
            )
            active[account] = t0
            activated[account] = (seq, _ns(request["parsed"])[0])
        else:
            require(
                seq in acknowledgements,
                "No independent local reader acknowledgement for a valid result",
            )
            row = _verify_delivery(
                root,
                request,
                closure,
                acknowledgements[seq],
                found[account],
                txs,
                active[account],
                origin,
                model,
                kit,
            )
            worst = max(worst, row["clock_drift_ns"])
            valid = valid and row["clocks_usable"]
            held.append(row)
    bumps, event_ok = _clocks([job["clock"] for job in notes], origin)
    worst = max(worst, bumps)
    valid = valid and event_ok
    require(
        file_keys == {p.name for p in _output(root / "wire").iterdir()}
        and bytes_seen == summary["wire_bytes"] <= probe.MAX_TOTAL_BODY
        and len(held) == len(acknowledgements)
        and len(found) == summary["discoveries"]
        and len(active) == summary["activations"]
        and {
            (row["account"], row["request_seq"])
            for row in notes
            if row["event"] == "discovered"
        }
        == {(key, event[0]) for key, event in discovery.items()}
        and {
            (row["account"], row["request_seq"], row["t0"])
            for row in notes
            if row["event"] == "activated"
        }
        == {(key, event[0], active[key]) for key, event in activated.items()}
        and all(
            row["event"] in ("discovered", "activated", "skipped") for row in notes
        ),
        "Incomplete wire inventory, observation counts or discovery/activation audit",
    )
    times = [limits["start"] * NS, *factory_polls, limits["stop"] * NS]
    return {
        "closure": closure,
        "clocks_usable": valid,
        "max_clock_drift_ns": worst,
        "max_factory_poll_gap_ms": max((b - a for a, b in pairwise(times)), default=0)
        / 1e6,
        "observed": held,
        "found": {
            name: {
                "factory": pair[0]["factory_tx"],
                "discovered_ns": discovery[name][1],
                "t0": active.get(name),
                "ready_ns": activated.get(name, (None, None))[1],
            }
            for name, pair in found.items()
        },
        "requests": [
            {
                "seq": r["seq"],
                "kind": r["kind"],
                "account": r["account"],
                "error": r["error"],
                "status": r.get("status"),
            }
            for r in records
        ],
        "skips": [job for job in notes if job["event"] == "skipped"],
        "execution_allowed": False,
        "delivery_verified": False,
    }


def local_evidence(pin, slot, receipt, *, plan=None):
    """Verify local evidence from immutable raw bytes and the original model pin."""
    expected = check(pin) if plan is None else plan
    require(
        _pin(receipt) and _pin(pin),
        "Supply the original local closure and registration SHA-256",
    )
    root = slot_root(slot)
    closure = read(_output(root / "closure.json"), receipt)
    opening = read(_output(root / "open.json"), closure["files"]["open.json"])
    require(
        closure["schema"] == SCHEMA
        and closure["plan"] == pin
        and closure["slot"] == slot
        and closure["model"] == expected["model"]
        and closure["execution_allowed"] is closure["delivery_verified"] is False
        and closure["files"] == {name: digest(_output(root / name)) for name in FILES}
        and opening == _opening(pin, slot, expected, opening["open"])
        and expected["registered_ns"] <= _ns(opening["open"])[0]
        and _admitted(_ns(opening["open"])[0], expected["slots"][slot]["start"]),
        "Different probe receipt, opening, publication, or immutable local evidence",
    )
    model = _model()
    kit = model.load(expected=expected["model"])
    require(kit.version == expected["model"], "Loaded probe model pin changed")
    return _verified_local(root, expected["slots"][slot], closure, opening, model, kit)


def reference(window, archive_plan, release_pin, model_pin):
    """Only open the first-minute archive after both independent forward release checks."""
    require(
        window in source.SUPPLEMENTAL and _pin(release_pin) and _pin(archive_plan),
        "Invalid archival release selection",
    )
    require(
        (probe.guard.d.dates(window)[1] + END) * NS <= time.time_ns(),
        "The archive is not mature",
    )
    forward = _forward()
    receipt = forward.release_document(window, archive_plan, release_pin)
    edge = receipt["boundary"]
    pins, ended = source.boundary(window, lambda _: edge, time.time_ns())
    require(
        edge["window"] == window
        and receipt["plan"] == archive_plan
        and receipt["execution_allowed"] is edge["execution_allowed"] is False
        and edge["complete"] is True
        and ended == edge["ended_ns"],
        "Released +15 archive does not match the probe publication",
    )
    predictions = forward.load_forecasts(window, archive_plan, release_pin)
    forecast = {row["jetton"]: row for row in predictions}
    require(len(forecast) == len(predictions), "Duplicate archive forecast")

    import ton_ml_window as archive

    from .lab_entry_forward import _archive_lock

    root = archive.directory(window)
    accepted = {}
    with _archive_lock(archive, root):
        data, committed = archive.verified_seal(root, pins["commitment"])
        require(
            committed["window"] == window
            and data.summary["unknown"] == 0
            and len(data.observations) == committed["count"] == len(forecast),
            "Incomplete first-stage archive",
        )
        cache = archive.Cache(root, "first", budget=None)
        for obs, minute in zip(data.observations, data.prefixes, strict=True):
            account, t0 = obs["jetton"], obs["activation_utc"]
            entry = forecast.pop(account)
            require(
                t0 == entry["t0"] == minute["launch"]["activation_utc"]
                and account == minute["launch"]["account"] == entry["jetton"]
                and entry["window"] == window
                and probe.sha(encode(minute))
                == obs["prefix_sha256"]
                == entry["minute_sha256"]
                and entry["forecast"]["version"] == model_pin,
                "Archive forecast uses a different model or minute",
            )
            chain = archive.idx.chain(
                cache.history(archive.Query("minute", account, t0, t0 + 60)), account
            )
            clipped = probe.earliness.truncate(minute, AGE)
            keys = [_identity(tx) for tx in chain if tx["now"] < t0 + AGE]
            forecast_fields(entry["forecast"], clipped)
            require(
                keys
                and len(chain) == obs["minute_transactions"]
                and probe.sha(encode(clipped)) == entry["prefix_sha256"]
                and entry["creator"] == entry["forecast"]["creator"]
                and account not in accepted,
                "Archived rate and transaction membership do not bind",
            )
            accepted[account] = {
                "t0": t0,
                "factory": data.pairs[account][0]["factory_tx"],
                "prefix_sha256": entry["prefix_sha256"],
                "chain_sha256": probe.sha(encode(keys)),
                "transactions": len(keys),
                "forecast": entry["forecast"],
            }
        excluded_rows = lines(archive.safe(root / "exclusions.jsonl"))
        excluded = {row["jetton"]: row for row in excluded_rows}
        factory = lines(archive.safe(root / "factory.jsonl"))
        require(
            not forecast
            and len(excluded) == len(excluded_rows)
            and not accepted.keys() & excluded.keys()
            and accepted.keys() | excluded.keys() == data.pairs.keys()
            and len(factory) == data.summary["factory_transactions"]
            and all(
                digest(archive.safe(root / (key + ".json"))) == pins[key]
                for key in source.early.PINS
            ),
            "Minute inventory or external release changed during verification",
        )
    return (
        accepted,
        excluded,
        factory,
        {
            "window": window,
            "plan": archive_plan,
            "release": release_pin,
            "commitment": pins["commitment"],
            "first15_receipt": receipt["first15_receipt"],
            "external_native_pin": pins.get("native_audit"),
        },
    )


def _row_case(account, archive, local, limits, state):
    t0 = archive["t0"]
    found = local["found"].get(account, {})
    matched_factory = found.get("factory") == archive["factory"]
    matched_activation = matched_factory and found.get("t0") == t0
    uncensored = t0 + ENTRY < limits["stop"]
    attempts = sorted(
        (row for row in local["observed"] if row["account"] == account),
        key=lambda x: x["seq"],
    )
    requests = [r for r in local["requests"] if r["account"] == account]
    skips = [r for r in local["skips"] if r["account"] == account]
    require(
        len(attempts) == len({row["kind"] for row in attempts}) <= len(EARLY),
        "Duplicate early probe observation",
    )
    details = []
    for row in attempts:
        same = (
            matched_activation
            and row["t0"] == t0
            and all(
                row[k] == archive[k]
                for k in ("prefix_sha256", "chain_sha256", "transactions")
            )
        )
        result = same and row["forecast"] == archive["forecast"]
        timely = (
            uncensored
            and state == "recorded"
            and local["clocks_usable"]
            and row["locally_acknowledged_on_time"]
        )
        details.append(
            {
                "sequence": row["seq"],
                "kind": row["kind"],
                "same_prefix_and_transactions": same,
                "canonical_forecast_match": result,
                "prefix_acknowledged_on_time": same and timely,
                "forecast_reply_acknowledged_on_time": result and timely,
                "scoreable_acknowledged_on_time": result
                and timely
                and row["forecast"]["status"] == "ok",
                "model_status": row["forecast"]["status"],
                "get_after_boundary_ms": row["get_after_boundary_ms"],
                "receipt_after_boundary_ms": row["receipt_after_boundary_ms"],
                "parsed_after_boundary_ms": row["parsed_after_boundary_ms"],
                "inference_ms": row["inference_ms"],
                "ack_after_boundary_ms": row["ack_after_boundary_ms"],
            }
        )
    confirmed = [row for row in details if row["forecast_reply_acknowledged_on_time"]]
    waited = any(row["kind"] in EARLY for row in requests)
    if not uncensored:
        reason = "right_censored"
    elif state != "recorded":
        reason = state + "_capture"
    elif not local["clocks_usable"]:
        reason = "unusable_local_clocks"
    elif not matched_factory:
        reason = "factory_not_matched"
    elif not matched_activation:
        reason = "activation_not_matched"
    elif not waited:
        reason = "no_early_get"
    elif not details:
        reason = "early_response_failed_or_unpublished"
    elif not any(row["same_prefix_and_transactions"] for row in details):
        reason = "archived_prefix_or_transaction_mismatch"
    elif not any(row["canonical_forecast_match"] for row in details):
        reason = "archived_forecast_mismatch"
    elif not confirmed:
        reason = "ack_late_or_unverified"
    else:
        reason = "confirmed"
    appearance, ready = found.get("discovered_ns"), found.get("ready_ns")
    return {
        "t0": t0,
        "jetton": account,
        "factory_utc": archive["factory"]["chain_utc"],
        "uncensored": uncensored,
        "factory_match": matched_factory,
        "activation_match": matched_activation,
        "discovered_by_plus15": matched_factory
        and appearance is not None
        and appearance < (t0 + AGE) * NS,
        "activation_by_plus15": matched_activation
        and ready is not None
        and ready < (t0 + AGE) * NS,
        "discovery_after_t0_ms": (appearance - t0 * NS) / 1e6
        if matched_factory and appearance is not None
        else None,
        "activation_after_t0_ms": (ready - t0 * NS) / 1e6
        if matched_activation and ready is not None
        else None,
        "archived_transactions": archive["transactions"],
        "model_status": archive["forecast"]["status"],
        "delivery_status": reason,
        "attempts": details,
        "requests": requests,
        "scheduler_skips": skips,
        "initial_request_on_time": any(row["kind"] == "early15" for row in confirmed),
        "retry_only_on_time": bool(confirmed)
        and all(row["kind"] == "early17" for row in confirmed),
        "first_verified_ack_ms_after_plus15": min(
            (row["ack_after_boundary_ms"] for row in confirmed), default=None
        ),
    }


def _coverage(rows):
    n = len(rows)

    def count(label):
        return sum(any(attempt[label] for attempt in row["attempts"]) for row in rows)

    punctual = count("forecast_reply_acknowledged_on_time")
    delays = [
        row["first_verified_ack_ms_after_plus15"]
        for row in rows
        if row["first_verified_ack_ms_after_plus15"] is not None
    ]
    return {
        "activations": n,
        "initial_request_on_time": sum(row["initial_request_on_time"] for row in rows),
        "retry_only_on_time": sum(row["retry_only_on_time"] for row in rows),
        "matching_prefix_on_time": count("prefix_acknowledged_on_time"),
        "matching_forecast_reply_on_time": punctual,
        "matching_forecast_reply_rate": punctual / n if n else None,
        "scoreable_on_time": count("scoreable_acknowledged_on_time"),
        "no_delivery_attempt": sum(not row["attempts"] for row in rows),
        "delivery_status": dict(Counter(row["delivery_status"] for row in rows)),
        "median_ack_ms_after_plus15": median(delays) if delays else None,
        "max_ack_ms_after_plus15": max(delays, default=None),
    }


def _slot_report(slot, limits, plan, plan_pin, receipt_pin, table):
    root = slot_root(slot)
    closure = _output(root / "closure.json")
    local = {
        "found": {},
        "observed": [],
        "requests": [],
        "skips": [],
        "clocks_usable": False,
    }
    if closure.exists():
        require(
            _pin(receipt_pin),
            "A recorded slot requires the original printed local receipt: " + slot,
        )
        local = local_evidence(plan_pin, slot, receipt_pin, plan=plan)
        state = "recorded"
    else:
        require(receipt_pin is None, "A supplied local closure is missing: " + slot)
        state = "partial" if root.exists() else "missing"
    accepted, excluded, factory, _ = table
    lo, hi = limits["start"], limits["stop"]
    activity = Counter(row["status"] for row in factory if lo <= row["created_at"] < hi)
    rejects = {
        a: row["status"]
        for a, row in excluded.items()
        if lo <= row["factory_tx"]["chain_utc"] < hi
    }
    selected = {
        a: row for a, row in accepted.items() if lo <= row["factory"]["chain_utc"] < hi
    }
    require(
        activity["deployed"] == len(rejects) + len(selected),
        "Factory slots do not reconcile",
    )
    cases = [
        _row_case(a, row, local, limits, state) for a, row in sorted(selected.items())
    ]
    eligible = [row for row in cases if row["uncensored"]]
    return {
        "capture_state": state,
        "receipt": receipt_pin,
        "factory_counts": dict(activity),
        "excluded_activations": rejects,
        "activation_count": len(cases),
        "right_censored": len(cases) - len(eligible),
        "capture_end_reason": local.get("closure", {})
        .get("summary", {})
        .get("end_reason"),
        "requests": len(local["requests"]) if state == "recorded" else None,
        "public_read_failures": sum(r["error"] is not None for r in local["requests"])
        if state == "recorded"
        else None,
        "clocks_usable": local["clocks_usable"] if state == "recorded" else None,
        "max_clock_drift_ns": local.get("max_clock_drift_ns"),
        "max_factory_poll_gap_ms": local.get("max_factory_poll_gap_ms"),
        "local_deployments_without_reference": len(
            set(local["found"]) - selected.keys() - rejects.keys()
        )
        if state == "recorded"
        else None,
        "all_activations": _coverage(cases),
        "uncensored": _coverage(eligible),
        "uncensored_with_post_genesis_transactions": _coverage(
            [row for row in eligible if row["archived_transactions"] > 1]
        ),
        "cases": cases,
    }


def close(window, plan_pin, release_pin, receipt_pins, *, expected=None):
    """Publish a stable per-window comparison, retaining any absent or partial slots."""
    plan = check(plan_pin)
    selected = {
        name: limits
        for name, limits in plan["slots"].items()
        if limits["window"] == window
    }
    require(
        selected
        and _pin(release_pin)
        and type(receipt_pins) is dict
        and receipt_pins.keys() <= selected.keys()
        and all(_pin(value) for value in receipt_pins.values())
        and (expected is None or _pin(expected)),
        "Use an original released archive and its exact local slot receipts",
    )
    table = reference(window, plan["archive_plan"], release_pin, plan["model"])
    results = {
        label: _slot_report(
            label, limits, plan, plan_pin, receipt_pins.get(label), table
        )
        for label, limits in selected.items()
    }
    combined = [case for result in results.values() for case in result["cases"]]
    require(
        len(combined) == len({row["jetton"] for row in combined}),
        "Probe slots overlap in reference population",
    )
    eligible = [row for row in combined if row["uncensored"]]
    report = {
        "schema": REPORT_SCHEMA,
        "plan": plan_pin,
        "window": window,
        "model": plan["model"],
        "reference": table[-1],
        "execution_allowed": False,
        "delivery_verified": False,
        "external_clock_synchronization_verified": False,
        "all_slots_recorded": all(
            slot["capture_state"] == "recorded" for slot in results.values()
        ),
        "uncensored": _coverage(eligible),
        "all_activations": _coverage(combined),
        "slots": results,
    }
    raw = encode(report, pretty=True)
    seal = {
        "schema": REPORT_SCHEMA,
        "plan": plan_pin,
        "model": plan["model"],
        "window": window,
        "code": digest(__file__),
        "report": probe.sha(raw),
        "release": release_pin,
        "slots": receipt_pins,
        "execution_allowed": False,
        "delivery_verified": False,
    }
    output = _output(BASE / "by_window" / window)
    paths = output / "report.json", output / "seal.json"
    if expected is None:
        output.mkdir(parents=True, exist_ok=True)
        publish(paths[0], raw)
        expected = publish(paths[1], encode(seal, pretty=True))
    require(
        read(_output(paths[1]), expected) == seal
        and _output(paths[0]).read_bytes() == raw,
        "Changed sealed first15 probe comparison",
    )
    return report, expected


def _receipt_args(values):
    output = {}
    for value in values:
        key, separator, pin = value.partition("=")
        require(
            separator and key in schedule() and key not in output and _pin(pin),
            "Use SLOT=SHA256 once per slot",
        )
        output[key] = pin
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    reg = cmds.add_parser("register")
    reg.add_argument("--model", required=True)
    reg.add_argument("--archive-plan", required=True)
    for action in ("check", "sample", "local-verify", "close", "replay"):
        cmd = cmds.add_parser(action)
        cmd.add_argument("--sha256", required=True)
        if action in ("sample", "local-verify"):
            cmd.add_argument("--slot", choices=tuple(schedule()), required=True)
        if action == "sample":
            cmd.add_argument("--toncenter", action="store_true", required=True)
        if action == "local-verify":
            cmd.add_argument("--receipt", required=True)
        if action in ("close", "replay"):
            cmd.add_argument("--window", choices=source.SUPPLEMENTAL, required=True)
            cmd.add_argument("--archive-release", required=True)
            cmd.add_argument("--slot-receipt", action="append", default=[])
        if action == "replay":
            cmd.add_argument("--seal", required=True)
    args = cli.parse_args()
    if args.action == "register":
        print(register(args.model, args.archive_plan))
        return
    if args.action == "check":
        result = check(args.sha256)
    elif args.action == "sample":
        result = sample(args.sha256, args.slot)
    elif args.action == "local-verify":
        detail = local_evidence(args.sha256, args.slot, args.receipt)
        result = {
            "slot": args.slot,
            "receipt": args.receipt,
            "clocks_usable": detail["clocks_usable"],
            "locally_acknowledged_on_time": sum(
                row["locally_acknowledged_on_time"] and detail["clocks_usable"]
                for row in detail["observed"]
            ),
            "archive_match_established": False,
            "execution_allowed": False,
            "delivery_verified": False,
        }
    else:
        report, seal = close(
            args.window,
            args.sha256,
            args.archive_release,
            _receipt_args(args.slot_receipt),
            expected=args.seal if args.action == "replay" else None,
        )
        result = {
            "window": args.window,
            "seal": seal,
            "uncensored": report["uncensored"],
        }
    sys.stdout.buffer.write(encode(result, pretty=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Проверка остановлена. {exc}")
