"""Local TON Prefix + Pressure on the same closed JSONL input. No execution."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
import time

import ton_prefix as prefix
import ton_pressure as pressure
from tonml.core import digest, encode, iso, read, require
from tonml.inference import decode
from tonml.serving import MAX_RECORD

PREFIX = "e3e1ae4868db09f517f384aa430d55d38bc95ef960d5bbc56654b4422a1c103e"
PRESSURE = "6cd72bfab495a6de3107ae0aed41e35af654cf1918922d6680ce2a1b9d51aedd"
BOOST = "c741c98284d4580615fea9474a4945bfa3f2a26ea1ae2458755a6d13d90e76a2"
SALE = "2b7b0e1b2cbb93c69937feb725306b2dce0f00aba7c7224caa5a9c65018f0799"
STAKES = ("100000000", "500000000", "1000000000", "2000000000")
NS = 10**9
SAFE = dict(schema="ton-compare-v1", execution_allowed=False, delivery_verified=False,
            shadow_only=True, network_requests=0)
SPEED = {
    "ton_r2_speed.py": "7e521fa505bfc27c06490b65c39ca2ea96786f800755f58c4c5208ede8a46d03",
    "ton_r2_speed_native.py": "f7906bf76470cf9dcacca610c2ef2648f6f60279e658b2eafc983748c9d17bcc",
    "ton_r2_speed_prefix.py": "0fc1b350533209dac5d3e38dddce24e539abdcd5c0ae7c743d613fb13c59260b",
}


class CompareError(RuntimeError):
    """A local installation or output invariant failed. Stop without predictions."""


def trusted(ok):
    if not ok:
        raise CompareError("Несовместимая версия, профиль или время выпуска модели")


def sample():
    file = prefix.BASE / "SYNTHETIC.jsonl"
    raw = file.read_bytes()
    trusted(sha256(raw).hexdigest() == read(prefix.BASE / "release.json", PREFIX)["sample"])
    return raw


def snapshot_reason(t0, now, expiry):
    # Both original clocks use integer UTC seconds and an inclusive expiration.
    if t0 > expiry:
        return "snapshot_expired_at_activation"
    if now > expiry:
        return "snapshot_expired_now"
    return None


def check_response(answer, first, t0):
    trusted(answer.get("schema") == ("ton-prefix-response-v1" if first else "ton-pressure-v1")
            and answer.get("t0") == t0 and answer.get("clock_seconds") == [15, 20, 80]
            and answer.get("execution_allowed") is answer.get("delivery_verified") is False
            and answer.get("shadow_only") is answer.get("conditional_payout") is True
            and set(answer.get("profiles", {})) == set(STAKES))
    if first:
        trusted(answer.get("model") == PREFIX and answer.get("requires_wallet_snapshot") is False)
        fields = ("p_confirmed_up20", "market", "transfer")
    else:
        trusted(answer.get("release") == PRESSURE and answer.get("boost_release") == BOOST
                and answer.get("lower_net_threshold_pct") == 20)
        fields = ("pressure", "boost", "market_ablation")
    for key, card in answer["profiles"].items():
        trusted(type(card.get("stake_nanoton")) is int and card["stake_nanoton"] == int(key)
                and set(fields).issubset(card))
        state = card["status"]
        values = [card[k] for k in fields]
        if state == "ok":
            trusted(all(type(v) in (float, int) and 0 <= v <= 1 for v in values))
        elif state == "blocked":
            trusted(all(type(v) in (float, int) and v == 0 for v in values))
        elif not first and state == "expired_owner_snapshot":
            trusted(card["pressure"] is card["market_ablation"] is None)
        else:
            trusted((state == "unavailable" or
                     (not first and state in ("no_valid_snapshot", "before_publication")))
                    and all(v is None for v in values))


@dataclass(frozen=True)
class Engine:
    head: dict
    shadow: pressure.Model
    accelerator: object = None

    def forecast(self, row):
        shadow = self.shadow
        kit = getattr(shadow.baseline, "kit", shadow.baseline)
        owners = shadow.owners
        trusted(self.head["id"] == PREFIX and shadow.release == PRESSURE
                and kit.version == BOOST and owners["release"] == SALE)
        stamp = kit.original.anchor.entry.ledgers[-1]
        trusted(stamp["cutoff"] == owners["cut"] == self.head["until"])
        issued = {"prefix": self.head["issued_ns"], "pressure": shadow.published_ns,
                  "boost": kit.issued_ns, "sale": owners["published_ns"],
                  "history": stamp["published_ns"]}
        trusted(all(type(value) is int and value > 0 for value in issued.values()))
        # Reject immediately if any release is later than the actual activation.
        launch = row.get("launch") if type(row) is dict else None
        t0 = launch.get("activation_utc") if type(launch) is dict else None
        require(type(t0) is int, "Invalid activation")
        require(t0 * NS >= max(issued.values()), "Launch predates publication")
        a = (self.accelerator.forecast(row) if self.accelerator is not None
             else prefix.forecast(row, self.head))
        check_response(a, True, t0)
        expiry = owners["expiry"]
        reason = snapshot_reason(t0, time.time_ns() // NS, expiry)
        b = None
        if reason is None:
            # Pressure itself invokes Boost once and validates its canonical prefix.
            b = pressure.forecast(row, shadow)
            check_response(b, False, t0)
            trusted(a["token_sha256"] == b["token_sha256"]
                    and a["prefix_sha256"] == b["prefix_sha256"])
            for key, item in b["profiles"].items():
                state = item["status"]
                require(state != "before_publication", "Launch predates publication")
                if state in ("no_valid_snapshot", "expired_owner_snapshot"):
                    reason = state
                else:
                    trusted(state == a["profiles"][key]["status"])
        # A long-lived stream, or a request started just before expiry, can cross the cutoff.
        now = time.time_ns() // NS
        reason = snapshot_reason(t0, now, expiry) or reason
        return {
            **SAFE, "status": "prefix_only" if reason else "compared", "reason": reason,
            "published_ns": issued, "snapshot_current": now <= expiry,
            "snapshot_valid_through_utc": iso(expiry), "prefix": a,
            "pressure": None if reason else b,
        }


def load(*, fast=False, native=False):
    require(not (fast and native), "Choose only one accelerator")
    for folder, pin in ((prefix.BASE, PREFIX), (pressure.BASE, PRESSURE),
                        (pressure.ton_sale.BASE, SALE)):
        trusted((folder / "release.sha256").read_text().strip() == pin)
    if fast or native:
        for name, pin in SPEED.items():
            if native or name == "ton_r2_speed.py":
                trusted(digest(Path(__file__).with_name(name)) == pin)
    if native:
        diagnostic = ("--native требует macOS, /usr/bin/clang, xcrun и macOS SDK. "
                      "Для запуска на Python уберите --native.")
        if sys.platform != "darwin" or not all(
            os.access(path, os.X_OK) for path in ("/usr/bin/clang", "/usr/bin/xcrun")
        ):
            raise CompareError(diagnostic)
        try:
            import ton_r2_speed_prefix
            engine = ton_r2_speed_prefix.Engine(PREFIX)
            shadow = pressure.load(PRESSURE, native=True)
        except (OSError, ValueError, ImportError) as err:
            raise CompareError("Не удалось проверить ускорители или модели. " + diagnostic) from err
        return Engine(engine.model, shadow, engine)
    return Engine(prefix.load(PREFIX), pressure.load(PRESSURE, fast=fast))


def lines(stream):
    """One bounded read per line. Discard the remainder of an oversized record."""
    while raw := stream.readline(MAX_RECORD + 1):
        if len(raw) <= MAX_RECORD:
            yield raw
            continue
        while raw and not raw.endswith(b"\n"):
            raw = stream.readline(MAX_RECORD + 1)
        yield None


def run(stream, output, engine):
    rejected = False
    count = 0
    for count, raw in enumerate(lines(stream), 1):
        try:
            if raw is None:
                raise ValueError("Oversized JSONL row")
            value = engine.forecast(decode(raw))
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, RecursionError) as err:
            rejected = True
            reason = {"Launch predates publication": "before_publication",
                      "Oversized JSONL row": "oversized",
                      "Need a closed +15 prefix": "incomplete_prefix",
                      "Observation minute is still open": "still_open"}.get(str(err), "invalid_input")
            value = {**SAFE, "status": "rejected", "reason": reason, "line": count,
                     "prefix": None, "pressure": None}
        output.write(encode(value))
        output.flush()
    if count == 0:
        raise CompareError("Пустой поток JSONL")
    return 3 if rejected else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Synthetic Prefix sample")
    source.add_argument("--input", metavar="PATH", help="JSONL file or - for stdin")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="One-pass Boost in pure Python")
    mode.add_argument("--native", action="store_true", help="Local Apple clang acceleration")
    opts = cli.parse_args()
    try:
        engine = load(fast=opts.fast, native=opts.native)
        if opts.demo:
            stream = BytesIO(sample())
        elif opts.input == "-":
            stream = contextlib.nullcontext(sys.stdin.buffer)
        else:
            stream = open(opts.input, "rb")
        with stream as src:
            return run(src, sys.stdout.buffer, engine)
    except CompareError as err:
        print("TON Compare.", err, file=sys.stderr)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
            RecursionError, ImportError) as err:
        print("TON Compare. Ошибка файла или модели.", type(err).__name__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
