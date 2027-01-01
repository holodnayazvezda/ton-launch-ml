"""Integer TON curve scenarios. No signing, transport, model or wallet fills.

rows() loads released states. decision(prefix, size_nanoton) uses only [0,60).
from_events(launch, events) builds a new post-observation row for evaluate().
The strict transaction replay in scenario_tape is a separate sensitivity audit.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256

from .core import HOME, TON, encode, put, read, require
from .mark_plan import COST

OUT = HOME / "scenario_curve"
TAPE = OUT / "states.jsonl.gz"
PLAN_SHA = "f04a1e9ed896278a4d55f02a9c8d5702524feae5a7333941384ee351cf750112"
TAPE_SHA = "14164b3867e2e96752d547da48b465ec0b904741626a11454917970e01eba9c1"
STRICT_SHA = "2cf8e8e3f2ad77104b66943d9d160a17a5c215ae368a72e15c3ab5775d38b7f1"
REPORT_SHA = "efa5873298139dfbb98545da3895bdbd52ac5467d23154ba59748b2f23f5446a"
LIMIT = 16_000_000
MIN_SIZE, MAX_SIZE = 10_000_000, 25 * TON
GRID = (
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
    TON,
    2 * TON,
    5 * TON,
    10 * TON,
    25 * TON,
)
SIZES = (MIN_SIZE, *GRID)
DECISION, ENTRY, EXIT = 60, 65, 245
BPS = 10_000
PARAMS = ("alpha", "beta", "on_sell_supply", "raising_funds", "base_fee_bps")
STATES = (
    "jetton",
    "t0",
    "split",
    "source",
    "parameters",
    "max_supply_raw",
    "s0",
    "r0",
    "s60",
    "r60",
    "graduated_60s",
    "s65",
    "r65",
    "s245",
    "r245",
    "peak_supply",
    "peak_raised",
    "reason_before",
    "reason_during",
    "active",
    "entry_tie",
    "exit_tie",
)
COLUMNS = ("jetton", "t0", "source", "split", "active", "entry_tie", "exit_tie")
OLD = (100_000_000, 250_000_000, 500_000_000, TON)


def _uint(v, minimum=0):
    return type(v) is int and v >= minimum


def _check_size(size, cost):
    require(
        type(size) is int and MIN_SIZE <= size <= MAX_SIZE and _uint(cost),
        "Use 0.01 to 25 TON in integer nanoton and nonnegative integer overhead",
    )


def _params(p, max_supply_raw):
    require(
        isinstance(p, dict)
        and all(_uint(p.get(k), 1) for k in PARAMS[:-1])
        and p["alpha"] > p["on_sell_supply"]
        and _uint(p.get("base_fee_bps"))
        and p["base_fee_bps"] < BPS,
        "Bad curve parameters",
    )
    require(
        max_supply_raw is None or _uint(max_supply_raw, p["on_sell_supply"]),
        "Issued allocation exceeds supplied total",
    )
    return {k: p[k] for k in PARAMS}


def _reserved(p, s, r):
    return s >= p["on_sell_supply"] or r >= p["raising_funds"]


def _buy(p, s, r, stake):
    credit = stake * BPS // (BPS + p["base_fee_bps"])
    units = (p["alpha"] - s) * credit // (p["beta"] + r + credit)
    if units <= 0:
        return None, None, "entry_rounds_to_zero"
    if _reserved(p, s + units, r + credit):
        return None, None, "entry_reaches_reserved_region"
    return units, credit, None


def _sell(p, s, r, units):
    if s < units:
        return None, None, "exit_supply_below_position"
    gross = (p["beta"] + r) * units // (p["alpha"] - s + units)
    if gross > r:
        return None, None, "insufficient_raised_funds"
    proceeds = gross * BPS // (BPS + p["base_fee_bps"])
    if not proceeds:
        return None, None, "exit_rounds_to_zero"
    return proceeds, gross - proceeds, None


def eligible(row, size_nanoton):
    """Uses the decision state only, without invoking future event tests."""
    _check_size(size_nanoton, 0)
    return (
        not row["graduated_60s"]
        and _buy(row["parameters"], row["s60"], row["r60"], size_nanoton)[2] is None
    )


def _trade(p, s, r, e):
    q, u = e["quote_nanoton"], e["jetton_raw"]
    side = e["side"]
    done = e["graduated"]
    require(
        _uint(q, 1)
        and _uint(u, 1)
        and _uint(e["circulating_supply_raw"])
        and _uint(e["raised_funds_nanoton"])
        and _uint(e["amount_in"], 1)
        and _uint(e["amount_out"], 1),
        "Bad raw units",
    )
    x, y = p["alpha"] - s, p["beta"] + r
    if side == "buy":
        require(
            type(done) is bool
            and (e["amount_in"], e["amount_out"]) == (q, u)
            and (done or u == x * q // (y + q)),
            "Invalid buy",
        )
        s += u
        r += q
        require(
            not done or s == p["on_sell_supply"] or r == p["raising_funds"],
            "Unexpected graduation",
        )
    else:
        gross = y * u // (x + u)
        require(
            side == "sell"
            and done is None
            and (e["amount_in"], e["amount_out"]) == (u, q)
            and u <= s
            and q <= gross <= r,
            "Invalid sell",
        )
        s -= u
        r -= gross
    require(
        (s, r) == (e["circulating_supply_raw"], e["raised_funds_nanoton"])
        and s < p["alpha"],
        "Reserve history differs from trade",
    )
    return s, r


def from_events(
    launch, events, *, split="external", source="external", max_supply_raw=None
):
    """Compact *post*-observation state from a verified launch and full ordered events.

    Coverage in seconds is exclusive. A trade at 65 follows our hypothetical
    entry. A trade at 245 follows our exit and only contributes the ambiguity
    flag. Do not feed this row, which can contain future information, to a model.
    """
    a, t0, coverage = (
        launch["account"],
        launch["activation_utc"],
        launch["covered_seconds"],
    )
    require(
        isinstance(a, str) and a and _uint(t0, 1) and _uint(coverage, DECISION),
        "Bad identity or missing minute",
    )
    p = _params(launch["parameters"], max_supply_raw)
    initial = launch.get("initial_buy_nanoton")
    require(initial is None or _uint(initial), "Bad initial buy")
    prior_age = prior_lt = -1
    seen = set()
    active = 0 if coverage >= EXIT else None
    entry_tie = 0 if coverage > ENTRY else None
    exit_tie = 0 if coverage > EXIT else None
    s0 = r0 = s60 = r60 = s65 = r65 = s = r = peak_s = peak_r = 0
    before = "missing_entry_coverage" if coverage < ENTRY else None
    during = "missing_exit_coverage" if coverage < EXIT else None
    graduated = graduated_60s = False
    opening = False
    for e in events:
        age = e["age_seconds"]
        require(_uint(age), "Invalid trade age")
        if age > EXIT:
            continue
        lt, key = e["transaction_lt"], e["transaction_hash"]
        require(
            e["account"] == a
            and e["project"] == "uranus"
            and e["event_utc"] == t0 + age
            and age < coverage
            and age >= prior_age
            and _uint(lt, 1)
            and lt > prior_lt
            and isinstance(key, str)
            and key
            and key not in seen,
            "Invalid event identity, coverage or LT order",
        )
        prior_age, prior_lt = age, lt
        seen.add(key)
        if age == EXIT:
            exit_tie = 1
            continue
        if age == ENTRY:
            entry_tie = 1
        require(not graduated, "Unexpected curve trade after migration")
        first = e.get("origin") == "factory_initial_buy"
        if first:
            require(
                age == 0
                and len(seen) == 1
                and e["side"] == "buy"
                and initial != 0
                and (
                    not initial
                    or e["graduated"]
                    or e["amount_in"] == initial * BPS // (BPS + p["base_fee_bps"])
                ),
                "Wrong activation purchase",
            )
            opening = True
        s, r = _trade(p, s, r, e)
        if first:
            s0, r0 = s, r
        graduated = bool(e["graduated"])
        if age < DECISION:
            s60, r60, graduated_60s = s, r, graduated
        if age < ENTRY:
            s65, r65 = s, r
            if coverage >= ENTRY:
                if graduated:
                    before = "migration_before_entry"
                elif _reserved(p, s, r):
                    before = "reserved_region_before_entry"
        else:
            active = 1
            peak_s = max(peak_s, s)
            peak_r = max(peak_r, r)
            if coverage >= EXIT:
                if graduated:
                    during = "migration_during_hold"
                elif _reserved(p, s, r):
                    during = "reserved_region_during_hold"
    require(not initial or opening, "Missing initial buy")
    row = {
        "jetton": a,
        "t0": t0,
        "split": split,
        "source": source,
        "parameters": p,
        "max_supply_raw": max_supply_raw,
        "s0": s0,
        "r0": r0,
        "s60": s60,
        "r60": r60,
        "graduated_60s": int(graduated_60s),
        "s65": s65 if coverage >= ENTRY else None,
        "r65": r65 if coverage >= ENTRY else None,
        "s245": s if coverage >= EXIT else None,
        "r245": r if coverage >= EXIT else None,
        "peak_supply": max(s65, peak_s) if coverage >= EXIT else None,
        "peak_raised": max(r65, peak_r) if coverage >= EXIT else None,
        "reason_before": before,
        "reason_during": during,
        "active": active,
        "entry_tie": entry_tie,
        "exit_tie": exit_tie,
    }
    return row


def _net(row, size, cost):
    # Under frozen historical deltas, own units and own credit are constant.
    # A crossing at ANY trade, not just at the last one, invalidates the mark.
    if row["reason_before"] or row["reason_during"]:
        return None
    p = row["parameters"]
    fee = BPS + p["base_fee_bps"]
    credit = size * BPS // fee
    units = (p["alpha"] - row["s65"]) * credit // (p["beta"] + row["r65"] + credit)
    if (
        units <= 0
        or row["peak_supply"] + units >= p["on_sell_supply"]
        or row["peak_raised"] + credit >= p["raising_funds"]
    ):
        return None
    raised = row["r245"] + credit
    # Sell denominator is (alpha - exit_supply - units) + units.
    gross = (p["beta"] + raised) * units // (p["alpha"] - row["s245"])
    proceeds = gross * BPS // fee
    if gross > raised or proceeds <= 0:
        return None
    return proceeds - size - cost


def net(row, size_nanoton, *, cost=COST):
    """Net nanoton or None, irrespective of entry eligibility at age 60."""
    _check_size(size_nanoton, cost)
    return _net(row, size_nanoton, cost)


def batch(row, sizes=GRID, *, cost=COST):
    """List of net nanoton / None in caller's stake order."""
    return [net(row, size, cost=cost) for size in sizes]


def _scale(decimals):
    d = 9 if decimals is None else decimals
    require(_uint(d) and d <= 255, "Invalid jetton decimals")
    return d, "assumed_9" if decimals is None else "caller_supplied"


def _price(q, u, d):
    return q * (10 ** (d + 6)) / (u * TON)


def _spot(p, s, r, d, maximum):
    x, y = p["alpha"] - s, p["beta"] + r
    return (
        _price(y, x, d),
        y * s / (x * TON),
        y * maximum / (x * TON) if maximum is not None else None,
    )


def _minute(row, size, cost, decimals):
    from .market import breakeven

    _check_size(size, cost)
    p = row["parameters"]
    d, basis = _scale(decimals)
    s, r, maximum = row["s60"], row["r60"], row["max_supply_raw"]
    initial, initial_cap, initial_fdv = _spot(p, row["s0"], row["r0"], d, maximum)
    decision_spot, cap, fdv = (
        (None, None, None)
        if row["graduated_60s"] or _reserved(p, s, r)
        else _spot(p, s, r, d, maximum)
    )
    now, pressure = breakeven(p, s, r, stake=size, cost=cost)
    allow = now is not None and not row["graduated_60s"]
    units, credit, reason = _buy(p, s, r, size)
    if row["graduated_60s"]:
        reason = "migration_before_decision"
    require(allow == (reason is None), "Inconsistent minute eligibility")
    return {
        "jetton": row["jetton"],
        "t0": row["t0"],
        "size_nanoton": size,
        "extra_cost_nanoton": cost,
        "base_fee_bps": p["base_fee_bps"],
        "eligible": int(allow),
        "immediate_nanoton": now if allow else None,
        "credit_nanoton": pressure if allow else None,
        "decision_reason": reason,
        "decision_units_raw": units if allow else None,
        "decision_buy_credit_nanoton": credit if allow else None,
        "decision_price_ton_per_million": _price(size, units, d) if allow else None,
        "decision_marginal_ton_per_million": decision_spot,
        "decision_cap_ton": cap,
        "decision_fdv_ton": fdv,
        "launch_marginal_ton_per_million": initial,
        "launch_cap_ton": initial_cap,
        "launch_fdv_ton": initial_fdv,
        "max_supply_raw": maximum,
        "decimals": d,
        "decimals_basis": basis,
    }


def decision(prefix, size_nanoton, *, cost=COST, max_supply_raw=None, decimals=None):
    """Wire prefix only. The existing public validator rejects trades at age >=60."""
    from .market import market_inputs

    market_inputs(prefix)
    launch = prefix["launch"]
    p = _params(launch["parameters"], max_supply_raw)
    events = prefix["events"]
    initial = events[0] if launch["initial_buy_nanoton"] else {}
    last = events[-1] if events else {}
    row = {
        "jetton": launch["account"],
        "t0": launch["activation_utc"],
        "parameters": p,
        "max_supply_raw": max_supply_raw,
        "s0": initial.get("circulating_supply_raw", 0),
        "r0": initial.get("raised_funds_nanoton", 0),
        "s60": last.get("circulating_supply_raw", 0),
        "r60": last.get("raised_funds_nanoton", 0),
        "graduated_60s": int(last.get("graduated", False)),
    }
    return _minute(row, size_nanoton, cost, decimals)


def evaluate(row, size_nanoton, *, cost=COST, decimals=None):
    """Detailed mark. Prices exclude overhead, net and return_pct include it."""
    out = _minute(row, size_nanoton, cost, decimals)
    p, d, maximum = row["parameters"], out["decimals"], row["max_supply_raw"]
    out.update({k: row[k] for k in ("active", "entry_tie", "exit_tie")})
    out.update(
        dict.fromkeys(
            (
                "units_raw",
                "entry_credit_nanoton",
                "entry_fee_nanoton",
                "exit_fee_nanoton",
                "proceeds_nanoton",
                "net_main",
                "return_pct",
                "entry_marginal_ton_per_million",
                "entry_price_ton_per_million",
                "exit_marginal_ton_per_million",
                "exit_price_ton_per_million",
                "exit_cap_ton",
                "exit_fdv_ton",
                "reason",
            )
        )
    )
    reason = row["reason_before"]
    if not reason:
        s, r = row["s65"], row["r65"]
        out["entry_marginal_ton_per_million"] = _spot(p, s, r, d, maximum)[0]
        units, credit, reason = _buy(p, s, r, size_nanoton)
        if not reason:
            out.update(
                units_raw=units,
                entry_credit_nanoton=credit,
                entry_fee_nanoton=size_nanoton - credit,
                entry_price_ton_per_million=_price(size_nanoton, units, d),
            )
            reason = row["reason_during"]
            if not reason and _reserved(
                p, row["peak_supply"] + units, row["peak_raised"] + credit
            ):
                reason = "impact_reaches_reserved_region"
            if not reason:
                s, r = row["s245"] + units, row["r245"] + credit
                price, cap, fdv = _spot(p, s, r, d, maximum)
                out.update(
                    exit_marginal_ton_per_million=price,
                    exit_cap_ton=cap,
                    exit_fdv_ton=fdv,
                )
                proceeds, fee, reason = _sell(p, s, r, units)
                if not reason:
                    amount = proceeds - size_nanoton - cost
                    out.update(
                        proceeds_nanoton=proceeds,
                        exit_fee_nanoton=fee,
                        net_main=amount,
                        return_pct=100 * amount / size_nanoton,
                        exit_price_ton_per_million=_price(proceeds, units, d),
                    )
    out["reason"] = reason
    require(
        out["net_main"] == _net(row, size_nanoton, cost)
        and (out["net_main"] is None) == bool(reason),
        "Detailed mark differs from integer fast path",
    )
    return out


def _pack(records):
    return b"".join(
        encode(
            [
                ([r[k][name] for name in PARAMS] if k == "parameters" else r[k])
                for k in STATES
            ]
        )
        for r in records
    )


def rows():
    """Fresh dictionaries in the exact reference order, with no external data dependencies."""
    read(OUT / "plan.json", PLAN_SHA)
    require(not TAPE.is_symlink() and 0 < TAPE.stat().st_size <= LIMIT, "Bad tape")
    with gzip.open(TAPE, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    require(
        len(raw) <= LIMIT and sha256(raw).hexdigest() == TAPE_SHA,
        "Different state tape",
    )
    result = []
    for line in raw.splitlines():
        r = dict(zip(STATES, json.loads(line), strict=True))
        r["parameters"] = dict(zip(PARAMS, r["parameters"], strict=True))
        result.append(r)
    require(
        len(result) == len({r["jetton"] for r in result}) == 14329,
        "Missing or duplicate activation",
    )
    return result


def _plan():
    spec = read(OUT / "plan.json", PLAN_SHA)
    require(
        spec["clock"] == [DECISION, ENTRY, EXIT]
        and tuple(spec["grid_nanoton"]) == SIZES
        and spec["range_nanoton"] == [MIN_SIZE, MAX_SIZE]
        and COST == spec["cost"],
        "Changed scenario protocol",
    )
    return spec


def reconcile(states):
    """Complete portable parity against every released scenario, in original order."""
    from . import sizes

    require(
        sizes.SIZES == OLD and sizes.COST == COST, "Changed reference sizes or cost"
    )
    reference = sizes.load_rows()
    ledger = Counter()
    hashes = sha256()
    for row, r in zip((x for x in states for _ in OLD), reference, strict=True):
        amount = r["size_nanoton"]
        q = evaluate(row, amount)
        require(
            all(row[k] == r[k] for k in COLUMNS)
            and all(
                q[k] == r[k]
                for k in (
                    "eligible",
                    "immediate_nanoton",
                    "credit_nanoton",
                    "net_main",
                    "reason",
                )
            )
            and eligible(row, amount) == bool(r["eligible"]),
            "Changed minute terms, timing flags, quote or unavailable reason",
        )
        hashes.update(
            encode(
                [
                    row["jetton"],
                    amount,
                    q["net_main"],
                    q["reason"],
                    q["eligible"],
                    q["immediate_nanoton"],
                    q["credit_nanoton"],
                ]
            )
        )
        ledger[amount] += 1
    require(all(ledger[s] == 14329 for s in OLD), "Reference sizes missing")
    return {
        "size_labels_sha256": sizes.LABELS_SHA,
        "rows": len(reference),
        "compared_sha256": hashes.hexdigest(),
    }


def _summarize(states, strict):
    require(
        strict["plan_sha256"] == PLAN_SHA
        and strict["oracle_mark_rows"] == len(states) * len(SIZES)
        and strict["matched_strict_rows"] == len(states) * len(OLD)
        and Counter(str(r["max_supply_raw"]) for r in states)
        == strict["max_supply_raw"]
        and sum(strict["metadata"].values()) == len(states),
        "Inconsistent raw replay",
    )
    result = {}
    for size in SIZES:
        n = [net(r, size) for r in states]
        eligible_count = sum(eligible(r, size) for r in states)
        positive = sum(int(v > 0) for v in n if v is not None)
        unavailable = Counter(
            evaluate(r, size)["reason"]
            for r, v in zip(states, n, strict=True)
            if v is None
        )
        observed = strict["strict"][str(size)]
        require(
            positive == observed["positive_marks"]
            and observed["all"] == len(states)
            and observed["known"] + sum(observed["unresolved_reasons"].values())
            == len(states)
            and 0
            <= observed["positive_marks_confirmed"]
            <= observed["positive_marks_checkable"]
            <= positive,
            "Invalid strict comparison",
        )
        result[str(size)] = {
            "eligible": eligible_count,
            "known": len(states) - sum(unavailable.values()),
            "unknown_by_reason": dict(unavailable),
            "positive_marks": positive,
            "strict_known": observed["known"],
            "positive_marks_strict_known": observed["positive_marks_checkable"],
            "positive_marks_strict_positive": observed["positive_marks_confirmed"],
            "strict_changed_other_minimum": observed["unresolved_reasons"].get(
                "the simulated entry changes the slippage outcome of an observed request",
                0,
            ),
        }
    return {
        "schema": _plan()["schema"],
        "tape_sha256": TAPE_SHA,
        "plan_sha256": PLAN_SHA,
        "strict_sha256": STRICT_SHA,
        "launches": len(states),
        "reconciliation": reconcile(states),
        "by_size_nanoton": result,
        "grid": list(GRID),
        "cost_nanoton": COST,
    }


def _restore(path, raw):
    require(not path.is_symlink() and path.resolve() == path, "Redirected artifact")
    if not path.exists():
        put(path, raw)
    require(path.read_bytes() == raw, "Refusing to overwrite an existing artifact")


def verify(*, sources=False, rebuild=False):
    """Recalculate all integer marks. Optional extra audit needs original local archives."""
    _plan()
    if sources or rebuild:
        from .scenario_tape import reconstruct

        raw, detail = reconstruct()
        blob = encode(detail, pretty=True)
        require(
            sha256(raw).hexdigest() == TAPE_SHA
            and sha256(blob).hexdigest() == STRICT_SHA,
            "Original contract evidence no longer reproduces the projection",
        )
        if rebuild:
            if not TAPE.exists():
                _restore(TAPE, gzip.compress(raw, compresslevel=6, mtime=0))
            _restore(OUT / "strict.json", blob)
    strict = read(OUT / "strict.json", STRICT_SHA)
    result = _summarize(rows(), strict)
    summary = encode(result, pretty=True)
    require(sha256(summary).hexdigest() == REPORT_SHA, "Changed scenario summary")
    if rebuild:
        _restore(OUT / "summary.json", summary)
    require(
        (OUT / "summary.json").read_bytes() == summary,
        "Published summary does not match",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sources",
        action="store_true",
        help="compare to the full offline source archives",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="restore missing pinned artifacts from local sources",
    )
    mode.add_argument("--jetton", help="show a single historical mark, not a forecast")
    parser.add_argument("--size-nanoton", type=int, default=TON)
    parser.add_argument(
        "--decimals",
        type=int,
        help="verified decimals if known. Default is an explicit assumption of 9",
    )
    args = parser.parse_args()
    if args.jetton:
        row = next((x for x in rows() if x["jetton"] == args.jetton.upper()), None)
        if row is None:
            parser.error("Unknown jetton")
        result = evaluate(row, args.size_nanoton, decimals=args.decimals)
    else:
        result = verify(sources=args.sources, rebuild=args.rebuild)
    print(encode(result, pretty=True).decode(), end="")


if __name__ == "__main__":
    main()
