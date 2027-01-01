"""Read-only TON Center WebSocket observer. This module never signs or sends transactions.

A joinable stream is provisional. The activation and the full window must be
checked against indexed, canonical history before they can be used as evidence.
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import fcntl
import getpass
import json
import os
import re
import resource
import signal
import socket
import ssl
import sys
import time
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "data/ton_fleet/wire_measure"
PIN = "6935c47d151bb9cd3e675889adf571d59f759b370968fa0ca8a337055d406f48"
TX_ONLY = "4e087f1312327e6b83c602d05bc71aa21a7c6fa6f265759f645cb9a91617dac5"
HOST = "toncenter.com"
TARGET = "/api/streaming/v2/ws"
FACTORY = "0:2691DE0F77FC60516E1BF4C2EBCA07F448E7D1D845156BF882B555869D807684"
NS = 10**9
MAX_BYTES = 128 * 1024**2
MAX_MESSAGE = 4 * 1024**2
MAX_RECENT = 50
TTL = 120
FIELDS = {
    "seq",
    "connection",
    "direction",
    "utc_ns",
    "mono_ns",
    "sha256",
    "payload_b64",
}


class Stop(Exception):
    """Only locally defined, constant reasons may be emitted."""


class Retry(Exception):
    pass


def check(ok, code):
    if not ok:
        raise Stop(code)


def clock():
    return time.time_ns(), time.monotonic_ns()


def unique(pairs):
    out = {}
    for k, v in pairs:
        check(k not in out, "duplicate_field")
        out[k] = v
    return out


def invalid(_):
    raise Stop("invalid_number")


def decode(raw):
    try:
        data = json.loads(
            raw.decode("utf8"), object_pairs_hook=unique, parse_constant=invalid
        )
        check(type(data) is dict, "invalid_object")
        return data
    except (ValueError, RecursionError):
        raise Stop("invalid_json") from None


def encode(doc):
    return json.dumps(
        doc, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def transactions(doc):
    if doc.get("type") != "transactions":
        return []
    rows = doc.get("transactions")
    check(type(rows) is list and all(type(t) is dict for t in rows), "schema")
    return rows


def candidates(doc):
    # Discovery only. A candidate is never proof of a launch or a complete prefix.
    for tx in transactions(doc):
        if str(tx.get("account", "")).upper() != FACTORY:
            continue
        for m in tx.get("out_msgs") or ():
            if type(m) is not dict:
                continue
            dst = str(m.get("destination", "")).upper()
            op = m.get("opcode")
            if (
                (op == 0x796F5A0C or str(op).lower() == "0x796f5a0c")
                and re.fullmatch("0:26[0-9A-F]{62}", dst)
                and dst != FACTORY
            ):
                yield dst


class Watch:
    def __init__(self):
        self.recent = {}
        self.overflow = 0
        self.added = 0

    def current(self, now):
        self.recent = {a: end for a, end in self.recent.items() if end > now}
        return (FACTORY, *sorted(self.recent))

    def observe(self, doc, now):
        self.current(now)
        for a in candidates(doc):
            if a in self.recent:
                continue
            if len(self.recent) >= MAX_RECENT:
                self.overflow += 1
                continue
            self.recent[a] = now + TTL * NS
            self.added += 1


def subscribe(rid, addresses):
    return {
        "operation": "subscribe",
        "id": rid,
        "addresses": list(addresses),
        "types": ["transactions"],
        "min_finality": "pending",
        "include_address_book": False,
        "include_metadata": False,
    }


def kind(doc):
    for k, options in (
        ("operation", ("subscribe", "ping")),
        ("status", ("subscribed", "pong")),
        ("type", ("transactions", "trace_invalidated")),
    ):
        if doc.get(k) in options:
            return doc[k]
    return "unknown"


class Tape:
    def __init__(self, fh, secret):
        self.fh = fh
        self.ignore = secret.lower()
        self.pin = sha256()
        self.count = 0
        self.size = 0
        self.conn = 0
        self.counts = collections.Counter()
        self.faults = []
        self.first_ack = None
        self.start = clock()
        self.watch = Watch()
        self.last = self.start
        self.skew = 0

    def record(self, direction, raw, stamp):
        utc, mono = stamp
        check(len(raw) <= MAX_MESSAGE, "message_size")
        check(
            self.ignore not in raw.lower() and b"x-api-key" not in raw.lower(),
            "sensitive",
        )
        doc = decode(raw)
        check(self.ignore not in encode(doc).lower(), "sensitive")
        check(mono >= self.last[1], "monotonic_clock")
        self.skew = max(self.skew, abs((utc - self.start[0]) - (mono - self.start[1])))
        line = (
            encode(
                {
                    "seq": self.count + 1,
                    "connection": self.conn,
                    "direction": direction,
                    "utc_ns": utc,
                    "mono_ns": mono,
                    "payload_b64": base64.b64encode(raw).decode("ascii"),
                    "sha256": sha256(raw).hexdigest(),
                }
            )
            + b"\n"
        )
        check(self.size + len(line) <= MAX_BYTES, "capacity")
        check(self.fh.write(line) == len(line), "short_write")
        self.fh.flush()
        self.pin.update(line)
        self.count += 1
        self.size += len(line)
        self.counts[kind(doc)] += 1
        self.last = stamp
        return doc

    def summary(self, seconds, reason, stamp):
        stop, stop_m = stamp
        start = self.first_ack // NS + 1 if self.first_ack is not None else None
        complete = (
            reason == "deadline"
            and start is not None
            and stop // NS > start
            and stop_m - self.start[1] >= seconds * NS
        )
        skew = max(self.skew, abs(stop - self.start[0] - (stop_m - self.start[1])))
        return {
            "schema": "ton-wire-1",
            "plan_sha256": TX_ONLY,
            "frames_sha256": self.pin.hexdigest(),
            "observer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "started_utc_ns": self.start[0],
            "stopped_utc_ns": stop,
            "started_mono_ns": self.start[1],
            "stopped_mono_ns": stop_m,
            "start_utc": start if complete else None,
            "stop_utc_exclusive": stop // NS if complete else None,
            "seconds": seconds,
            "first_ack_utc_ns": self.first_ack,
            "max_clock_drift_ns": skew,
            "connections": self.conn,
            "failures": len(self.faults),
            "interruptions": self.faults,
            "frames": self.count,
            "bytes": self.size,
            "counts": dict(self.counts),
            "complete": complete,
            "reason": reason,
            "candidate_additions": self.watch.added,
            "capacity_drops": self.watch.overflow,
            "execution_allowed": False,
            "proves_completeness": False,
        }


def refusal(status):
    if status in (401, 403, 429) or 300 <= status < 500:
        raise Stop(f"http_{status}")
    raise Retry("upstream")


def dependencies():
    location = str(HERE / ".wire_deps")
    if location not in sys.path:
        sys.path.insert(0, location)
    import h11
    import wsproto
    from wsproto import events

    check(wsproto.__version__ == "1.2.0" and h11.__version__ == "0.16.0", "environment")
    return wsproto, events


def open_tls():
    context = ssl.create_default_context()
    with contextlib.ExitStack() as stack:
        raw = stack.enter_context(socket.create_connection((HOST, 443), timeout=7))
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return context.wrap_socket(raw, server_hostname=HOST)


def exchange(stream, tape, secret, end):
    ws, ev = dependencies()
    proto = ws.WSConnection(ws.ConnectionType.CLIENT)
    stream.sendall(
        proto.send(
            ev.Request(host=HOST, target=TARGET, extra_headers=[(b"X-API-Key", secret)])
        )
    )
    active = False
    pending = {}
    subscribed = ()
    assembled = bytearray()
    last_sub = 0
    ping_at = end
    handshake_by = time.monotonic_ns() + 8 * NS

    def send(doc):
        raw = encode(doc)
        data = proto.send(ev.TextMessage(data=raw.decode("ascii")))
        stamp = clock()
        stream.settimeout(4)
        stream.sendall(data)
        tape.record("out", raw, stamp)
        pending[doc["id"]] = (doc, stamp[1] + 10 * NS)

    while (now := time.monotonic_ns()) < end:
        if active:
            if any(d <= now for _, d in pending.values()):
                raise Retry("ack_timeout")
            wanted = tape.watch.current(now)
            if (
                wanted != subscribed
                and (last_sub == 0 or now - last_sub >= NS)
                and not any(k.startswith("s") for k in pending)
            ):
                send(subscribe("s" + str(tape.count + 1), wanted))
                last_sub = now
            if now >= ping_at:
                send({"operation": "ping", "id": "p" + str(tape.count + 1)})
                ping_at = now + 15 * NS
        elif now >= handshake_by:
            raise Retry("upgrade_timeout")
        stream.settimeout(min(0.25, max(0.005, (end - now) / NS)))
        try:
            block = stream.recv(65536)
        except TimeoutError:
            continue
        if not block:
            raise Retry("eof")
        proto.receive_data(block)
        for event in proto.events():
            if isinstance(event, ev.RejectConnection):
                refusal(event.status_code)
            if isinstance(event, ev.AcceptConnection):
                check(not active and not event.extensions, "upgrade")
                active = True
                tape.conn += 1
                ping_at = time.monotonic_ns() + 15 * NS
            elif isinstance(event, ev.CloseConnection):
                if event.code in (1008, 4001, 4003, 4401, 4403, 4429):
                    raise Stop("policy_close")
                raise Retry("close")
            elif isinstance(event, ev.Ping):
                stream.sendall(proto.send(event.response()))
            elif isinstance(event, ev.TextMessage):
                assembled.extend(event.data.encode("utf8"))
                check(len(assembled) <= MAX_MESSAGE, "message_size")
                if not event.message_finished:
                    continue
                stamp = clock()
                doc = tape.record("in", bytes(assembled), stamp)
                assembled.clear()
                what = kind(doc)
                if "error" in doc or doc.get("status") == "error":
                    raise Stop("api_error")
                if what in ("pong", "subscribed"):
                    rid = doc.get("id")
                    check(type(rid) is str and rid in pending, "unmatched_ack")
                    request, _ = pending.pop(rid)
                    if what == "pong":
                        check(request["operation"] == "ping", "wrong_ack")
                    else:
                        check(request["operation"] == "subscribe", "wrong_ack")
                        subscribed = tuple(request["addresses"])
                        if tape.first_ack is None:
                            tape.first_ack = stamp[0]
                            print(
                                "Subscribed to Factory. Observations only.", flush=True
                            )
                elif what == "transactions":
                    tape.watch.observe(doc, stamp[1])
                elif what != "trace_invalidated":
                    raise Stop("unknown_message")
            elif not isinstance(event, ev.Pong):
                raise Stop("non_text")
    return "deadline" if subscribed else "no_ack"


def capture(tape, secret, seconds):
    end = tape.start[1] + seconds * NS
    attempt = 0
    while time.monotonic_ns() < end:
        before = time.monotonic_ns()
        try:
            with open_tls() as stream:
                return exchange(stream, tape, secret, end)
        except ssl.SSLCertVerificationError:
            raise Stop("tls_certificate") from None
        except (Retry, OSError) as exc:
            if time.monotonic_ns() - before > 60 * NS:
                attempt = 0
            reason = str(exc) if isinstance(exc, Retry) else "connection"
            now = clock()
            delay = min(60, 5 * (2 ** min(attempt, 4)))
            attempt += 1
            tape.faults.append(
                {
                    "utc_ns": now[0],
                    "mono_ns": now[1],
                    "reason": reason,
                    "connection": tape.conn,
                    "retry_s": delay,
                }
            )
            print("Interrupted", reason, "backoff", delay, flush=True)
            time.sleep(min(delay, max(0, (end - now[1]) / NS)))
    return "ended_offline"


def listener(path, seconds):
    check(15 <= seconds <= 7200, "duration")
    check(sys.stdin.isatty(), "terminal")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    dependencies()
    with (BASE / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not path.exists(), "already_exists")
        secret = getpass.getpass("TON Center private input (no echo): ").encode("ascii")
        check(re.fullmatch(b"[a-fA-F0-9]{64}", secret), "bad_key_format")
        path.mkdir(mode=0o700)
        with (path / "frames.jsonl").open("xb") as fh:
            tape = Tape(fh, secret)
            try:
                reason = capture(tape, secret, seconds)
            except Stop as exc:
                reason = str(exc)
            except KeyboardInterrupt:
                reason = "interrupt"
            except Exception as exc:  # noqa: BLE001 - always seal a partial tape, never print the handshake
                reason = "unexpected_" + type(exc).__name__
            doc = tape.summary(seconds, reason, clock())
            os.fsync(fh.fileno())
        raw = encode(doc) + b"\n"
        with (path / "seal.json").open("xb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        print(encode(doc).decode(), flush=True)
        print("seal", sha256(raw).hexdigest(), flush=True)
        return 0 if doc["complete"] else 2


def validate(path, pin):
    check(re.fullmatch("[0-9a-f]{64}", pin or ""), "pin")
    raw = (path / "seal.json").read_bytes()
    check(sha256(raw).hexdigest() == pin, "seal")
    doc = decode(raw)
    check(
        doc["schema"] == "ton-wire-1"
        and doc["plan_sha256"] in (PIN, TX_ONLY)
        and doc["execution_allowed"] is False
        and doc["proves_completeness"] is False,
        "schema",
    )
    n = size = 0
    digest = sha256()
    prev_m, prev_conn = doc["started_mono_ns"], 0
    counts = collections.Counter()
    first = None
    with (path / "frames.jsonl").open("rb") as fh:
        for line in fh:
            size += len(line)
            digest.update(line)
            n += 1
            r = decode(line)
            check(
                size <= MAX_BYTES and set(r) == FIELDS and encode(r) + b"\n" == line,
                "shape",
            )
            check(r["seq"] == n and r["direction"] in ("in", "out"), "sequence")
            check(
                type(r["connection"]) is int
                and max(1, prev_conn) <= r["connection"] <= doc["connections"],
                "connection",
            )
            check(
                type(r["mono_ns"]) is int
                and prev_m <= r["mono_ns"] <= doc["stopped_mono_ns"],
                "time",
            )
            err = (r["utc_ns"] - doc["started_utc_ns"]) - (
                r["mono_ns"] - doc["started_mono_ns"]
            )
            check(abs(err) <= doc["max_clock_drift_ns"], "clock_drift")
            prev_conn, prev_m = r["connection"], r["mono_ns"]
            payload = base64.b64decode(r["payload_b64"], validate=True)
            check(
                len(payload) <= MAX_MESSAGE
                and sha256(payload).hexdigest() == r["sha256"],
                "payload",
            )
            obj = decode(payload)
            name = kind(obj)
            counts[name] += 1
            if r["direction"] == "out":
                if name == "subscribe":
                    a = obj["addresses"]
                    check(
                        a[0] == FACTORY
                        and len(a) == len(set(a)) <= MAX_RECENT + 1
                        and all(re.fullmatch("0:26[0-9A-F]{62}", v) for v in a),
                        "address",
                    )
                    expected = subscribe("s" + str(n), a)
                    if doc["plan_sha256"] == PIN:
                        expected["types"].append("trace_invalidated")
                    check(obj == expected, "subscription")
                else:
                    check(obj == {"operation": "ping", "id": "p" + str(n)}, "outbound")
            elif name == "subscribed" and first is None:
                first = r["utc_ns"]
    check(
        doc["bytes"] == size
        and doc["frames"] == n
        and digest.hexdigest() == doc["frames_sha256"]
        and dict(counts) == doc["counts"],
        "file",
    )
    check(doc["failures"] == len(doc["interruptions"]), "failure_count")
    if doc["complete"]:
        check(
            doc["reason"] == "deadline"
            and first is not None
            and doc["first_ack_utc_ns"] == first,
            "deadline",
        )
        check(
            doc["start_utc"] == first // NS + 1
            and doc["stop_utc_exclusive"]
            == doc["stopped_utc_ns"] // NS
            > doc["start_utc"],
            "bounds",
        )
        check(
            doc["stopped_mono_ns"] - doc["started_mono_ns"] >= doc["seconds"] * NS,
            "duration",
        )
    else:
        check(doc["start_utc"] is None and doc["stop_utc_exclusive"] is None, "partial")
    return doc


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--listen", action="store_true")
    mode.add_argument("--verify", metavar="SEAL_SHA256")
    parser.add_argument("--run", required=True)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    check(re.fullmatch("[a-z0-9][a-z0-9_-]{1,39}", args.run), "name")
    path = BASE / args.run
    check(
        path.resolve() == path
        and sha256((BASE / "plan.json").read_bytes()).hexdigest() == PIN
        and sha256((BASE / "tx_only/plan.json").read_bytes()).hexdigest() == TX_ONLY,
        "plan",
    )
    if args.listen:
        signal.signal(signal.SIGTERM, interrupt)
        check(args.seconds is not None, "seconds")
        return listener(path, args.seconds)
    doc = validate(path, args.verify)
    print(
        "Validated",
        args.run,
        doc["frames"],
        doc["frames_sha256"],
        "complete",
        doc["complete"],
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as exc:
        print("Observer stopped:", str(exc))
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001 - omit all exception text at the terminal boundary
        print("Observer stopped:", type(exc).__name__)
        sys.exit(2)
