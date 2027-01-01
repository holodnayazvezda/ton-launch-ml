"""TON Prefix. CPU-only marginal +20% forecast from a closed 15-second prefix."""

from __future__ import annotations

import argparse
import contextlib
import math
import operator
import re
import sys
import time
from hashlib import sha256

import ton_independent_features as numeric
import ton_sale_features as sf
from tonml import lab_first15_quotes as quotes
from tonml import lab_first15_shift as shift
from tonml.core import DATA, TON, digest, encode, iso, read, require
from tonml.inference import decode
from tonml.serving import records

BASE = DATA / "ton_fleet" / "prefix"
PIN = "fc5bc4d5ead9e563055ac11ac520b0731fdb276b42af83a8e1f4be21e8cacaa9"
STAKES = tuple(quotes.KEYS)
ONE = str(TON)
net = shift.api.net


def load(pin=None):
    if pin is None:
        pin = (BASE / "release.sha256").read_text().strip()
    require(bool(re.fullmatch("[0-9a-f]{64}", pin)), "Bad release pin")
    seal = read(BASE / "release.json", pin)
    plan = read(BASE / "plan.json", PIN)
    require(
        seal["schema"] == "ton-prefix-v1"
        and seal["plan"] == PIN
        and seal["historical"] == plan["result"]
        and seal["execution_allowed"] is False
        and seal["delivery_verified"] is False
        and seal["until"] == plan["cut"]
        and type(seal["issued_ns"]) is int
        and plan["cut"] * 10**9 < seal["issued_ns"] <= time.time_ns()
        and seal["runtime"] == runtime_pins(),
        "Incorrect model, version or clock",
    )
    w = read(BASE / "model.json", seal["model"])
    require(
        set(w) == {"adaptive", "fixed", "adjustment", "tree", "sales", "coefs"}
        and all(
            len(w[k]["center"]) == len(w[k]["scale"]) == d
            and all(x > 0 for x in w[k]["scale"])
            and len(w[k]["nets"]) == len(net.SEEDS)
            for k, d in [("adaptive", 40), ("fixed", 44)]
        )
        and set(w["sales"]) == set(sf.HEADS)
        and all(len(w["sales"][k]) == sf.WIDTH[k] for k in sf.HEADS)
        and len(w["coefs"]) == 24
        and len(w["tree"]["trees"]) == 80,
        "Bad parameter dimensions",
    )
    return {
        "id": pin,
        "issued_ns": seal["issued_ns"],
        "weights": w,
        "until": seal["until"],
    }


def runtime_pins():
    parts = [
        __file__,
        numeric.__file__,
        sf.__file__,
        numeric.pf.__file__,
        quotes.__file__,
        quotes.q.__file__,
        shift.__file__,
        net.__file__,
        net.v.__file__,
        sf.earliness.__file__,
        sf.earliness.wire.__file__,
        quotes.q.ENGINE.__file__,
    ]
    return [digest(path) for path in parts]


def status(model):
    return {
        "release": model["id"],
        "published_utc": iso(model["issued_ns"] // 10**9),
        "training_cut_utc": iso(model["until"]),
        "requires_wallet_snapshot": False,
        "training_age_days": round((time.time() - model["until"]) / 86400, 2),
        "target": "simulated lower return >= 20% given conditional settlement",
        "age_entry_exit_s": [15, 20, 80],
        "stakes_ton": [0.1, 0.5, 1, 2],
        "network_requests": 0,
        "execution_allowed": False,
        "delivery_verified": False,
        "shadow_only": True,
    }


def dot(x, y):
    require(len(x) == len(y), "Wrong layer size")
    return math.fsum(map(operator.mul, x, y))


def ensemble(values, model):
    v = tuple(
        max(-5.0, min(5.0, (a - b) / d))
        for a, b, d in zip(values, model["center"], model["scale"], strict=True)
    )
    require(all(map(math.isfinite, values)), "Non-finite features")
    outputs = []
    for member in model["nets"]:
        h = [
            math.tanh(dot(w, v) + b)
            for w, b in zip(member["hidden"], member["bias"], strict=True)
        ]
        z = [
            dot(w, h) + dot(s, v) + b
            for w, s, b in zip(
                member["out"], member["skip"], member["offset"], strict=True
            )
        ]
        outputs.append(net.joint("tree", z))
    return net.v.valid(
        tuple(math.fsum(a) / len(outputs) for a in zip(*outputs, strict=True))
    )


def evaluate_tree(x, tree):
    value = tree["intercept"]
    for nodes in tree["trees"]:
        node = nodes[0]
        for _ in range(4):
            if len(node) == 1:
                value += node[0]
                break
            j, t, l, r = node
            node = nodes[l if x[j] <= t else r]
        else:
            raise ValueError("Bad tree depth")
    return net.sigmoid(value)


def markets(cells, w):
    """Only the 40 unpadded +15 and 44 unpadded market and quote coordinates."""
    anchor = cells[ONE]
    require(
        set(cells) == set(STAKES)
        and all((v is None) == (anchor is None) for v in cells.values()),
        "Different stake panels",
    )
    if anchor is None:
        return {}
    dist = {}
    coords = {}
    for z in STAKES:
        cell = cells[z]
        if not cell["blocked"]:
            coords[z] = (*cell["raw"], *cell["pricing"])
            dist[z] = ensemble(coords[z], w["fixed"])
    delta = 0.0
    if not anchor["blocked"]:
        adaptive = ensemble(anchor["raw"], w["adaptive"])
        delta = shift.difference(
            net.v.summarize(adaptive)["up20_low"],
            net.v.summarize(dist[ONE])["up20_low"],
            False,
        )
    offset = shift.adjustment(delta, w["adjustment"])
    estimates = {}
    for z, prior in dist.items():
        transfer = shift.transform(prior, offset)
        q = net.v.summarize(transfer)
        tree = evaluate_tree(coords[z], w["tree"])
        tilt = 0.25 * shift.difference(tree, q["up20_low"], False)
        base = net.v.summarize(shift.transform(transfer, tilt))["up20_low"]
        ref = {
            "network": q["up20_low"],
            "positive": q["positive_low"],
            "possible": q["up20_high"],
            "severe": q["down20_low"],
            "refused": q["miss"],
            "unsupported": q["unsupported"],
        }
        estimates[z] = (ref, base)
    return estimates


def forecast(payload, model):
    prefix, launch, events = sf.closed(payload)
    t0 = launch["activation_utc"]
    require(t0 * 10**9 >= model["issued_ns"], "Launch predates model publication")
    w = model["weights"]
    cells = quotes.project(launch, events)
    estimates = markets(cells, w)
    stress = numeric.stress(launch, events, w["sales"]) if estimates else None
    answers = {}
    for j, z in enumerate(STAKES):
        cell = cells[z]
        ans = {
            "status": "unavailable",
            "stake_nanoton": int(z),
            "transfer": None,
            "market": None,
            "p_confirmed_up20": None,
            "min_out_raw": None,
            "quoted_out_raw": None,
        }
        if cell is not None:
            ans.update(
                quoted_out_raw=str(cell["quoted_out"]), min_out_raw=str(cell["min_out"])
            )
            if cell["blocked"]:
                ans.update(
                    status="blocked", transfer=0.0, market=0.0, p_confirmed_up20=0.0
                )
            else:
                ref, base = estimates[z]
                v = (*numeric.terms(ref, base), *stress[j])
                prob = numeric.update(base, v, w["coefs"])
                ans.update(
                    status="ok",
                    transfer=ref["network"],
                    market=base,
                    p_confirmed_up20=prob,
                )
        answers[z] = ans
    return {
        "schema": "ton-prefix-response-v1",
        "model": model["id"],
        "token_sha256": sf.tag(launch["account"]),
        "t0": t0,
        "prefix_sha256": sha256(encode(prefix)).hexdigest(),
        "clock_seconds": [15, 20, 80],
        "profiles": answers,
        "training_until": model["until"],
        "training_age_seconds": t0 - model["until"],
        "conditional_payout": True,
        "requires_wallet_snapshot": False,
        "execution_allowed": False,
        "delivery_verified": False,
        "shadow_only": True,
    }


def display(r):
    for v in r["profiles"].values():

        def pct(x):
            return "—" if x is None else f"{100 * x:8.4f}%"

        yield f"{r['token_sha256'][:12]}  {v['stake_nanoton'] / TON:3g} TON  {pct(v['transfer'])}  {pct(v['market'])}  {pct(v['p_confirmed_up20'])}  {v['status']}"


def main():
    app = argparse.ArgumentParser(description=__doc__)
    mode = app.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--input", help="File of JSONL prefixes, '-' for stdin")
    mode.add_argument(
        "--demo", action="store_true", help="Run the synthetic example in table mode"
    )
    mode.add_argument(
        "--sample", action="store_true", help="Print a synthetic test input"
    )
    app.add_argument("--table", action="store_true")
    app.add_argument("--sha256")
    app.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Emit a rejection record for each malformed line",
    )
    args = app.parse_args()
    i = errors = 0
    try:
        model = load(args.sha256)
        if args.check:
            sys.stdout.buffer.write(encode(status(model), pretty=True))
            return 0
        if args.sample or args.demo:
            path = BASE / "SYNTHETIC.jsonl"
            require(
                digest(path) == read(BASE / "release.json", model["id"])["sample"],
                "Different demo",
            )
            if args.sample:
                sys.stdout.buffer.write(path.read_bytes())
                return 0
            args.input = path
            args.table = True
        if args.table:
            print(
                "Token hash    Size       Transfer     Market     Prefix   Status",
                flush=True,
            )
        with (
            contextlib.nullcontext(sys.stdin.buffer)
            if args.input == "-"
            else open(args.input, "rb") as stream
        ):
            for i, raw in enumerate(records(stream, True), 1):
                try:
                    r = forecast(decode(raw), model)
                except (
                    ValueError,
                    TypeError,
                    ArithmeticError,
                    KeyError,
                    RecursionError,
                    IndexError,
                ) as exc:
                    if not args.continue_on_error:
                        raise
                    errors += 1
                    r = {
                        "status": "rejected",
                        "row": i,
                        "reason": type(exc).__name__,
                        "execution_allowed": False,
                    }
                if args.table:
                    if r.get("status") == "rejected":
                        print("Rejected row", i, flush=True)
                    else:
                        for line in display(r):
                            print(line, flush=True)
                else:
                    sys.stdout.buffer.write(encode(r))
                    sys.stdout.buffer.flush()
        require(i > 0, "Empty input")
        return 3 if errors else 0
    except (
        ValueError,
        TypeError,
        OSError,
        ArithmeticError,
        KeyError,
        RecursionError,
        IndexError,
    ) as exc:
        msg = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(f"Input {i}. {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
