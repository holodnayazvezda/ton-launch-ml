# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["duckdb==2.0.1"]
# ///
"""Two integer-only Uranus v3.1 curve marks for research labels.

mark_curve(launch, events) needs only Python and accepts the records returned
by tonml.datasets.native_files. Quotes use the contract's base fee and zero
partner/referrer fees. Both versions freeze every other trader's actual fill.
Neither establishes that a trade could have been placed or settled.

uv run --offline ton_ml_curve_marks.py --build    # write marks.json
uv run --offline ton_ml_curve_marks.py            # verify it
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "data"
OUT = ROOT / "ton_ml/native_costs"
OLD = ROOT / "ton_ml/uranus_development"
DEC = ROOT / "ton_uranus_more"
OLD_SHA = "2dc81309426ed81a557bac486682e76e957b81c8c2ddacce6dc74af322ed602b"
DEC_SHA = "5352fd85a310c076b21751b995920355a4096257a89a95eaa00a72f923c663f6"
STRICT_SHA = "c0bf1b6ad263290cd022ade5a406b798d0b1d3712832ff55e93e18f22ceead2b"
VARIANTS = ("plain", "impact")
BPS = 10_000


class Unavailable(ValueError):
    """A missing or unsupported observation has no numeric outcome."""


def check(condition, reason):
    if not condition:
        raise Unavailable(reason)


def integer(n, minimum=0):
    return type(n) is int and n >= minimum


def parameters(launch):
    p = launch.get("parameters")
    check(p is not None, "missing_parameters")
    check(isinstance(p, dict) and all(integer(p.get(k), 1) for k in (
        "alpha", "beta", "raising_funds", "on_sell_supply")) and p["alpha"] > p["on_sell_supply"]
        and integer(p.get("base_fee_bps")) and p["base_fee_bps"] < BPS, "invalid_parameters")
    return p


def reserved(p, supply, raised):
    return supply >= p["on_sell_supply"] or raised >= p["raising_funds"]


def step(p, supply, raised, event):
    """Replay only the observed reserve deltas, preserving historical affiliate terms."""
    side, qty, amount = event.get("side"), event.get("jetton_raw"), event.get("quote_nanoton")
    check(side in ("buy", "sell") and integer(qty, 1) and integer(amount, 1)
          and integer(event.get("circulating_supply_raw")) and integer(event.get("raised_funds_nanoton"))
          and integer(event.get("amount_in"), 1) and integer(event.get("amount_out"), 1),
          "invalid_event_amounts")
    jettons, ton = p["alpha"] - supply, p["beta"] + raised
    legs = event["amount_in"], event["amount_out"]
    if side == "buy":
        check(event.get("graduated") is False and legs == (amount, qty)
              and qty == jettons * amount // (ton + amount), "invalid_buy_transition")
        supply, raised = supply + qty, raised + amount
    else:
        gross = ton * qty // (jettons + qty)
        check(event.get("graduated") is None and legs == (qty, amount) and qty <= supply
              and amount <= gross <= raised, "invalid_sell_transition")
        supply, raised = supply - qty, raised - gross
    check((supply, raised) == (event["circulating_supply_raw"], event["raised_funds_nanoton"]),
          "inconsistent_event_reserves")
    return supply, raised


def buy(p, supply, raised, size):
    credit = size * BPS // (BPS + p["base_fee_bps"])
    units = (p["alpha"] - supply) * credit // (p["beta"] + raised + credit)
    check(units > 0, "entry_rounds_to_zero")
    check(not reserved(p, supply + units, raised + credit), "entry_reaches_reserved_region")
    return units, credit


def sell(p, supply, raised, units):
    check(supply >= units, "exit_supply_below_position")
    gross = (p["beta"] + raised) * units // (p["alpha"] - supply + units)
    check(gross <= raised, "insufficient_raised_funds")
    proceeds = gross * BPS // (BPS + p["base_fee_bps"])
    check(proceeds > 0, "exit_rounds_to_zero")
    return proceeds, gross - proceeds


def split_events(launch, events, entry, exit_, out):
    """An event at entry follows our buy. An event at exit follows our sale."""
    before, during = [], []
    covered = launch.get("covered_seconds")
    check(integer(covered), "invalid_coverage")
    out["entry_same_second"] = False if covered > entry else None
    out["exit_same_second"] = False if covered > exit_ else None
    for event in events:
        check(isinstance(event, dict) and integer(event.get("age_seconds")), "invalid_event_time")
        age = event["age_seconds"]
        if age > exit_:
            continue
        if age == entry:
            out["entry_same_second"] = True
        if age == exit_:
            if age < covered:
                out["exit_same_second"] = True
            continue
        (before if age < entry else during).append(event)
    check(covered >= entry, "missing_entry_coverage")
    return before, during


def verify_events(launch, events):
    seen, previous_age, previous_lt = set(), -1, -1
    for event in events:
        age = event["age_seconds"]
        check(event.get("account") == launch["account"] and event.get("project") == "uranus",
              "wrong_contract_or_project")
        check(age < launch["covered_seconds"] and integer(event.get("event_utc"))
              and event["event_utc"] == launch["activation_utc"] + age, "invalid_event_time")
        lt, key = event.get("transaction_lt"), event.get("transaction_hash")
        check(integer(lt) and lt > previous_lt and age >= previous_age
              and isinstance(key, str) and key and key not in seen, "event_order_or_duplicate")
        seen.add(key)
        previous_age, previous_lt = age, lt


def mark_curve(launch, events, *, decision=60, lag=5, hold=180, size=100_000_000, extra_cost=6_967_256):
    """Compare two virtual sales before the planned exit second, in integer nanoton.

    All time parameters are seconds relative to activation or the preceding
    action. Input events must be ordered by transaction_lt. Coverage means
    ages [0, covered_seconds). The exit-second flag is unknown if the prefix
    stops immediately before that second. Unknown marks are None with a reason.
    No comparison to an observed execution or to a model score is used here.
    """
    if not (integer(decision) and integer(lag) and integer(hold, 1) and integer(size, 1) and integer(extra_cost)):
        raise ValueError("use nonnegative integer clocks and cost, positive integer hold and size")
    entry, exit_ = decision + lag, decision + lag + hold
    t0 = launch.get("activation_utc")
    out = dict(account=launch.get("account"), activation_utc=t0, decision_utc=None, entry_utc=None,
               exit_utc=None, entry_same_second=None, exit_same_second=None, position_nanoton=size,
               extra_cost_nanoton=extra_cost, units_raw=None, credit_nanoton=None, base_fee_bps=None,
               entry_fee_nanoton=None)
    for mode in VARIANTS:
        for field in ("net", "reason", "proceeds", "exit_fee"):
            out[f"{field}_{mode}"] = None
    try:
        check(integer(t0) and isinstance(out["account"], str) and out["account"], "invalid_launch")
        out.update(decision_utc=t0 + decision, entry_utc=t0 + entry, exit_utc=t0 + exit_)
        check(entry > 0, "entry_not_after_activation")
        before, during = split_events(launch, events, entry, exit_, out)
        p = parameters(launch)
        out["base_fee_bps"] = p["base_fee_bps"]
        verify_events(launch, before)
        check(not any(e.get("graduated") is True for e in before), "migration_before_entry")
        initial = launch.get("initial_buy_nanoton")
        if initial is not None:
            check(integer(initial), "invalid_initial_buy")
            if initial:
                check(before and before[0].get("origin") == "factory_initial_buy" and before[0]["age_seconds"] == 0
                      and before[0].get("amount_in") == initial * BPS // (BPS + p["base_fee_bps"]),
                      "initial_buy_unverified")
            check(all(e.get("origin") != "factory_initial_buy" for e in before[int(initial > 0):]),
                  "unexpected_initial_buy")
        supply = raised = 0
        for event in before:
            supply, raised = step(p, supply, raised, event)
            check(not reserved(p, supply, raised), "reserved_region_before_entry")
        units, credit = buy(p, supply, raised, size)
        out.update(units_raw=units, credit_nanoton=credit, entry_fee_nanoton=size - credit)
        check(launch["covered_seconds"] >= exit_, "missing_exit_coverage")
        verify_events(launch, before + during)
        check(all(e.get("origin") != "factory_initial_buy" for e in during), "unexpected_initial_buy")
        check(not any(e.get("graduated") is True for e in during), "migration_during_hold")
        impact_blocked = False
        for event in during:
            supply, raised = step(p, supply, raised, event)
            check(not reserved(p, supply, raised), "reserved_region_during_hold")
            impact_blocked |= reserved(p, supply + units, raised + credit)
    except Unavailable as exc:
        out["reason_plain"] = out["reason_impact"] = str(exc)
        return out
    for mode, s, r in (("plain", supply, raised), ("impact", supply + units, raised + credit)):
        try:
            check(mode != "impact" or not impact_blocked, "impact_reaches_reserved_region")
            proceeds, fee = sell(p, s, r, units)
            out[f"proceeds_{mode}"] = proceeds
            out[f"exit_fee_{mode}"] = fee
            out[f"net_{mode}"] = proceeds - size - extra_cost
        except Unavailable as exc:
            out[f"reason_{mode}"] = str(exc)
    return out


def quantiles(values):
    v = sorted(values)
    if not v:
        return None
    return {f"p{q}": v[max(0, (len(v) * q + 99) // 100 - 1)] for q in (0, 10, 25, 50, 75, 90, 95, 99, 100)}


def compare(marks, strict, hold, mode):
    """Compare only overlapping numeric marks. Count all unmatched cases separately."""
    missing, unverified_positive, differences = Counter(), Counter(), []
    mark_values = []
    reference_known = reference_only = mark_only = false_positive = false_negative = 0
    for m in marks:
        ref = strict[m["account"]]
        check((m["entry_utc"], m["exit_utc"], m["position_nanoton"], m["extra_cost_nanoton"], m["base_fee_bps"])
              == (ref["entry_utc"], ref[f"exit_utc_{hold}"], ref["position_nanoton"],
                  ref["extra_cost_nanoton"], ref["base_fee_bps"]), "different_reference_contract")
        value, exact = m[f"net_{mode}"], ref[f"net_{hold}"]
        reference_known += exact is not None
        if value is None:
            check(bool(m[f"reason_{mode}"]), "unexplained_missing_mark")
            missing[m[f"reason_{mode}"]] += 1
            reference_only += exact is not None
            continue
        mark_values.append(value)
        if exact is None:
            mark_only += 1
            if value > 0:
                reason = ref[f"reason_{hold}"]
                unverified_positive[reason.split(" at ")[0] if reason.startswith("unmodelled operation") else reason] += 1
            continue
        differences.append(value - exact)
        false_positive += value > 0 >= exact
        false_negative += value <= 0 < exact
    absolute = [abs(v) for v in differences]
    return {
        "known": len(mark_values), "net_gt_zero": sum(v > 0 for v in mark_values),
        "null_reasons": dict(missing), "mark_net_nanoton": quantiles(mark_values),
        "strict_known": reference_known, "strict_only": reference_only, "mark_only": mark_only,
        "positive_without_strict_reference": sum(unverified_positive.values()),
        "positive_without_strict_reference_by_reason": dict(unverified_positive),
        "paired": {
            "n": len(differences), "identical": differences.count(0),
            "delta_nanoton": quantiles(differences), "absolute_delta_nanoton": quantiles(absolute),
            "sum_absolute_delta_nanoton": sum(absolute), "sum_delta_nanoton": sum(differences),
            "sign_changes": false_positive + false_negative,
            "mark_positive_strict_nonpositive": false_positive,
            "mark_nonpositive_strict_positive": false_negative,
        },
    }


def survey():
    from tonml.core import digest
    from tonml.datasets import native_files
    check(digest(OLD / "manifest.json") == OLD_SHA and digest(DEC / "manifest.json") == DEC_SHA,
          "unrecognized_development_cohort")
    data = (OUT / "development.jsonl").read_bytes()
    check(sha256(data).hexdigest() == STRICT_SHA, "unknown_reference")
    strict = {r["account"]: r for r in map(json.loads, data.splitlines())}
    files = [pair for root in (OLD, DEC) for pair in native_files(root)]
    check(len(files) == len(strict) == 651 and [l["account"] for l, events in files] == list(strict),
          "reference_population_mismatch")
    results = {}
    for hold in (180, 900):
        # All launches are evaluated before any comparison with strict reference outcomes.
        marks = [mark_curve(launch, flow, hold=hold) for launch, flow in files]
        results[str(hold)] = {
            "launches": len(marks),
            "entry_same_second": sum(m["entry_same_second"] is True for m in marks),
            "exit_same_second": sum(m["exit_same_second"] is True for m in marks),
            "either_same_second": sum(bool(m["entry_same_second"] or m["exit_same_second"]) for m in marks),
            **{mode: compare(marks, strict, hold, mode) for mode in VARIANTS},
            "marks": marks,
        }
    return {
        "schema_version": 1, "scope": "Development only. Historical movement proxies, no execution claim.",
        "source_sha256": {"old_manifest": OLD_SHA, "december_manifest": DEC_SHA, "strict_outcomes": STRICT_SHA},
        "assumptions": [
            "Decision at activation +60 seconds. Buy +65. Two independent exits +245 and +965.",
            "Each state uses emitted trades strictly before the chosen second in logical-time order.",
            "A fill on the entry second follows the virtual buy. A fill on the exit second follows the virtual sale. "
            "Boundary flags describe emitted trades only. Rejected requests and message arrival times are unavailable.",
            "Buy gross 100000000 nanoton. Zero partner/referrer fee. The activation base fee applies to each leg. "
            "Credit = floor(size * 10000 / (10000 + fee_bps)).",
            "Let J = alpha - circulating_supply and T = beta + raised_funds. "
            "Buy units = floor(J * credit / (T + credit)).",
            "Plain sale uses the unaltered historical exit state. It is undefined when supply is below the position.",
            "Impact adds our credit to raised funds and our units to issued supply without repricing any actual fill. "
            "If this reaches the reserved graduation region at any intermediate state the impact quote is undefined.",
            "Sale gross = floor(T * units / (J + units)). Proceeds = floor(gross * 10000 / (10000 + fee_bps)). "
            "Net mark = proceeds - size - 6967256 nanoton. No second charge for curve fees.",
            "Delta = proxy net minus strict net, only for numeric pairs. Success means > 0. Empirical nearest ranks.",
        ],
        "limits": [
            "Quotes omit changed limits, trader inventories, message order, failed swaps and wallet settlement. "
            "The strict simulator is also a scenario, not an observed return.",
            "Errors on overlapping cases cannot establish accuracy on unverified cases. "
            "Never filter model inputs by future availability, boundary flags or strict resolution.",
        ],
        "by_hold_seconds": results,
    }


def main():
    from tonml.core import encode, put
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Write instead of checking marks.json")
    args = parser.parse_args()
    result = survey()
    path = OUT / "marks.json"
    payload = encode(result, pretty=True)
    if args.build:
        put(path, payload)
    else:
        check(path.read_bytes() == payload, "marks_replay_differs")
    for hold, group in result["by_hold_seconds"].items():
        print(json.dumps({"hold": hold, **{k: v for k, v in group.items() if k != "marks"}}, sort_keys=True))


if __name__ == "__main__":
    main()
