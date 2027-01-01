"""Evaluate the frozen +15 TON model and an independent shadow estimate of +20%."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import re
import sys
import time
from hashlib import sha256

import ton_boost as boost
import ton_pressure_features as pf
import ton_sale
import ton_sale_features as sf
from tonml.core import DATA, digest, encode, iso, read, require
from tonml.inference import decode
from tonml.serving import records

BASE = DATA / "ton_fleet" / "shadow"
PIN = "bfb387537a7cac4d7a2f18767ccfce967e9985e57dd7032c564b120e63673159"
ARMS = ("pressure_pool", "market_pool")
NAMES = {"pressure_pool": "pressure", "market_pool": "market_ablation"}


@dataclasses.dataclass(frozen=True)
class Model:
    release: str
    published_ns: int
    weights: dict
    owners: dict
    baseline: object
    run_boost: object


def load(pin=None, *, fast=False, native=False):
    if pin is None:
        pin = (BASE / "release.sha256").read_text().strip()
    require(bool(re.fullmatch("[0-9a-f]{64}", pin)), "Expected a release SHA-256")
    seal = read(BASE / "release.json", pin)
    spec = read(BASE / "plan.json", PIN)
    owners = ton_sale.load(spec["sale"])
    weights = read(BASE / "weights.json", seal["weights"])
    require(
        seal["schema"] == "ton-pressure-shadow-1"
        and seal["plan"] == PIN
        and seal["source"] == spec["source"]
        and seal["inference"] == digest(__file__)
        and seal["features"] == digest(pf.__file__)
        and seal["boost"] == boost.VERSION
        and seal["sale"] == spec["sale"]
        and seal["execution_allowed"] is False
        and seal["delivery_verified"] is False
        and type(seal["published_ns"]) is int
        and owners["published_ns"] <= seal["published_ns"] <= time.time_ns()
        and set(weights) == set(ARMS)
        and spec["cut"] == owners["cut"]
        and all(
            len(v) == 23 and all(type(x) is float and math.isfinite(x) for x in v)
            for v in weights.values()
        ),
        "Incompatible release or clock",
    )
    if fast or native:
        import ton_r2_speed

        engine = ton_r2_speed.load(native=native)
        run = ton_r2_speed.predict
    else:
        engine = boost.load()
        run = boost.predict
    return Model(pin, seal["published_ns"], weights, owners, engine, run)


def active_inputs(card):
    joint = card["boost"]
    return pf.terms(
        joint["p_confirmed_up20"],
        card["tree_up20"],
        card["positive_cash_weight_share"],
        joint["p_possible_up20"],
        joint["p_refusal"],
        joint["p_confirmed_down20"],
    )


def people(launch, events, owners):
    out = []

    def pair(head, vec, key):
        r = sf.predict(owners["heads"][head], vec, key, usable=True)
        return r["market"], r["with_owner"]

    for item in sf.features(launch, events):
        a = pair("early", item.early, item.owner)
        b = (
            pair("remaining", item.remaining, item.owner)
            if item.remaining is not None
            else None
        )
        out.append((item, a, b))
    return out


def forecast(payload, model):
    prefix, launch, events = sf.closed(payload)
    t0 = launch["activation_utc"]
    require(t0 * 10**9 >= model.published_ns, "Launch predates the shadow release")
    raw = model.run_boost(prefix, model.baseline)
    require(
        raw["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and t0 == raw["t0"]
        and raw["version"] == boost.VERSION,
        "Mismatched Boost input",
    )
    expired = t0 > model.owners["expiry"]
    profile = {}
    extra = None
    for j, k in enumerate(pf.STAKE):
        card = raw["profiles"][k]
        old = card["boost"]["p_confirmed_up20"]
        status = card["boost_status"]
        current = {
            "boost": old,
            "pressure": None,
            "market_ablation": None,
            "status": status,
            "stake_nanoton": int(k),
        }
        if status == "blocked":
            require(old == 0.0, "Inconsistent blocked quote")
            current.update(pressure=0.0, market_ablation=0.0)
        elif status == "ok":
            if expired:
                current["status"] = "expired_owner_snapshot"
            else:
                require(
                    raw["boost_train_until"] == model.owners["cut"]
                    and raw["history_until"] == model.owners["cut"],
                    "History clock changed",
                )
                if extra is None:
                    buyers = people(launch, events, model.owners)
                    extra = {
                        arm: pf.project(
                            launch, events, buyers, use_owner=arm == "pressure_pool"
                        )
                        for arm in ARMS
                    }
                g = active_inputs(card)
                for arm in ARMS:
                    current[NAMES[arm]] = pf.adjust(
                        old, (*g, *extra[arm][j]), model.weights[arm]
                    )
        else:
            require(
                status in ("unavailable", "no_valid_snapshot", "before_publication")
                and old is None,
                "Unexpected Boost status",
            )
        profile[k] = current
    return {
        "schema": "ton-pressure-v1",
        "release": model.release,
        "boost_release": boost.VERSION,
        "t0": t0,
        "token_sha256": sf.tag(launch["account"]),
        "prefix_sha256": raw["prefix_sha256"],
        "clock_seconds": [15, 20, 80],
        "lower_net_threshold_pct": 20,
        "conditional_payout": True,
        "delivery_verified": False,
        "execution_allowed": False,
        "shadow_only": True,
        "profiles": profile,
    }


def status(model):
    return {
        "release": model.release,
        "published_utc": iso(model.published_ns // 10**9),
        "owner_snapshot_through_utc": iso(model.owners["expiry"]),
        "snapshot_current": time.time_ns() // 10**9 <= model.owners["expiry"],
        "execution_allowed": False,
        "delivery_verified": False,
        "network_requests": 0,
        "shadow_only": True,
        "arms": ["boost", "pressure", "market_ablation"],
    }


def render(r):
    for cell in r["profiles"].values():

        def pct(v):
            return "—" if v is None else f"{100 * v:8.4f}%"

        yield f"{r['token_sha256'][:12]}  {cell['stake_nanoton'] / 1e9:3g} TON  {pct(cell['boost'])}  {pct(cell['pressure'])}  {pct(cell['market_ablation'])}  {cell['status']}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--input", help="JSONL prefixes, '-' for stdin")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--sha256", help="Use an independent release fingerprint")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--fast",
        action="store_true",
        help="Optional optimized pure Python Boost engine",
    )
    mode.add_argument(
        "--native", action="store_true", help="Optional locally compiled Boost engine"
    )
    opt = ap.parse_args()
    row = 0
    try:
        model = load(opt.sha256, fast=opt.fast, native=opt.native)
        if opt.check:
            sys.stdout.buffer.write(encode(status(model), pretty=True))
            return 0
        with (
            contextlib.nullcontext(sys.stdin.buffer)
            if opt.input == "-"
            else open(opt.input, "rb") as src
        ):
            for row, raw in enumerate(records(src, True), 1):
                result = forecast(decode(raw), model)
                if opt.table:
                    if row == 1:
                        print(
                            "Token hash     Size         Boost    Pressure    Market   Status"
                        )
                    for line in render(result):
                        print(line, flush=True)
                else:
                    sys.stdout.buffer.write(encode(result))
                    sys.stdout.buffer.flush()
        require(row > 0, "Empty input")
        return 0
    except (
        ValueError,
        ArithmeticError,
        OSError,
        ImportError,
        KeyError,
        TypeError,
        RecursionError,
    ) as err:
        msg = str(err) if type(err) is ValueError else type(err).__name__
        print(f"Input {row}. {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
