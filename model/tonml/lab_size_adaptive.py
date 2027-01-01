"""Paired offline size labels for one trigger and two fixed exit clocks."""

from __future__ import annotations

import argparse
import csv
import io
from collections import Counter
from hashlib import sha256

from . import entry_model, payout_grid
from . import exit_trigger_audit as oracle
from . import exit_trigger_forward as portable
from . import exit_trigger_payout as trigger
from . import response_bounds as rb
from . import response_grid as grid
from . import scenario_curve as curve
from . import trigger_net as r1
from .core import HOME, TON, encode, read, require
from .inference import decode
from .price_assess import unzip
from .rb_fresh_engine import FreshPath

BASE = HOME / "lab_size_adaptive"
PLAN = "b15725ece1d58e5e13533a15188e3dc82e678ef50569229514947e05543e0193"
MODES = ("adaptive", "early125", "late245")
FOLDS = ("2026-07-11", "2026-07-25", "2026-08-15", "2026-09-01", "later")
SIZES = (TON // 10, TON // 2, TON, 2 * TON)
BUDGET = 8192
ENTRY, TRIGGER, EARLY, LATE = (65, 120, 125, 245)


def plan():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["r1"] == r1.SEAL
        and spec["adaptive_anchor"] == trigger.SEAL
        and spec["fixed_grid_anchor"] == payout_grid.SEAL
        and spec["trade_tape"] == rb.TAPE_SHA
        and spec["state_tape"] == curve.TAPE_SHA
        and spec["clock"] == list(r1.AGE) == [60, ENTRY, TRIGGER, EARLY, LATE]
        and spec["sizes_nanoton"] == list(SIZES)
        and set(SIZES) <= set(grid.SIZES)
        and spec["cap_bps"] == rb.CAP == 500
        and spec["pair_cost_nanoton"] == rb.COST == 6_967_256
        and spec["execution_allowed"] is False,
        "Changed stake pilot controls or archive",
    )
    return spec


def roster():
    root, seal = r1.release()
    raw = unzip(root / "scores.csv.gz", 15_000_000)
    require(sha256(raw).hexdigest() == seal["scores"], "Changed held keys")
    cohorts = {f: [] for f in FOLDS}
    for r in csv.DictReader(io.StringIO(raw.decode())):
        fold = r["period"]
        if fold in cohorts:
            t0 = int(r["t0"])
            require(rb.allowed(t0) and int(r["cutoff"]) <= t0, "Outside authorized historical sample")
            cohorts[fold].append(dict(key=r["key"], t0=t0, fold=fold))
    sample = []
    for rows in cohorts.values():
        sample.extend(
            sorted(
                rows, key=lambda x: sha256(("size-adaptive-pilot-v1:" + x["key"]).encode()).hexdigest()
            )[:12]
        )
    require(len(sample) == len({r["key"] for r in sample}) == 60, "Incomplete unique launch sample")
    return sorted(sample, key=lambda x: (x["t0"], x["key"]))


def virtual(path, state):
    supply, cash = state
    return path.p["alpha"] - supply, path.p["beta"] + cash


def entry(path, index, size, minimum):
    if index >= len(path.states):
        return "open_entry", None
    quote = oracle.move(path.p, virtual(path, path.states[index]), True, size)
    if quote is None:
        return "open_entry", None
    units, reserve = quote
    return ("miss", None) if units < minimum else ("accept", (units, reserve))


def routes(path, index, units, reserve, size, expiry, claim, early_tie, remaining):
    """Exact optional whole-order states, with no bound from an incomplete search."""
    p = path.p
    calls = path.calls
    last_verified_boundary = path.tail[0] if path.tail else None
    stack = [(index, reserve, False, frozenset(), expiry)]
    visited = set()
    cash, actions, opened = [], set(), set()
    conditional = False
    while stack:
        scene = stack.pop()
        if scene in visited:
            continue
        if len(visited) >= remaining:
            opened.add("budget")
            break
        visited.add(scene)
        i, uv, optional, smaller, horizon = scene
        o = calls[i] if i < len(calls) else None
        next_age = o.age if o is not None else last_verified_boundary
        if horizon is None and (next_age is None or next_age >= TRIGGER):
            quote = oracle.move(p, uv, False, units)
            if quote is None:
                opened.add("unsupported_trigger_quote")
                continue
            horizon = EARLY if 5 * (quote[0] - size - rb.COST) >= size else LATE
        if horizon is not None:
            actions.add(horizon)
            if horizon == EARLY and early_tie:
                opened.add("claim_at_exit")
                continue
            if claim is not None and claim["age"] < horizon:
                conditional = True
        if o is None and next_age is not None and (horizon is None or next_age <= horizon):
            opened.add("unsupported_tail")
            continue
        if horizon is not None and (next_age is None or next_age >= horizon):
            sale = oracle.move(p, uv, False, units)
            if sale is None:
                opened.add("unsupported_terminal_quote")
            else:
                cash.append(sale[0] - size - rb.COST)
            if o is None or o.age > horizon:
                continue
        require(o is not None, "A complete path reached no terminal")

        if claim is not None and o.lt > claim["lt"]:
            optional = conditional = True
        if not optional and not o.buy and smaller:
            if not o.actor:
                opened.add("unknown_seller")
                continue
            if o.actor in smaller:
                optional = conditional = True
        if not o.buy and o.amount > p["alpha"] - uv[0] - units:
            if optional:
                stack.append((i + 1, uv, True, smaller, horizon))
            else:
                opened.add("inventory_dependency")
            continue
        moved = oracle.move(p, uv, o.buy, o.amount, o.partner)
        if moved is None:
            opened.add("unsupported_order")
            if optional:
                stack.append((i + 1, uv, True, smaller, horizon))
            continue
        amount, after = moved
        executed = amount >= o.minimum
        if executed != (o.observed is not None):
            optional = conditional = True
        if optional or not executed:
            stack.append((i + 1, uv, optional, smaller, horizon))
        if executed:
            sufficient = (
                smaller | {o.actor} if not optional and o.buy and amount < o.observed else smaller
            )
            stack.append((i + 1, after, optional, sufficient, horizon))
    return cash, actions, opened, conditional, len(visited)


def measure(path, size, expiry, entries, limit, claims):
    post_entry = next((claim for claim in claims if claim["age"] > ENTRY), None)
    tied = any(claim["age"] == EARLY for claim in claims)
    cash, sides, reasons = [], set(), set()
    misses = conditional = nodes = 0
    for i, (state, accepted) in entries.items():
        if state == "miss":
            cash.append(0)
            misses += 1
            continue
        if state == "open_entry":
            reasons.add(state)
            continue
        units, reserve = accepted
        marks, actions, opened, exposed, count = routes(
            path, i, units, reserve, size, expiry, post_entry, tied, BUDGET - nodes
        )
        cash.extend(marks)
        sides.update(actions)
        reasons.update(opened)
        conditional += exposed
        nodes += count
    if misses == len(entries):
        status = "miss"
    elif reasons:
        status = "unknown"
    elif len(entries) == len(cash) == 1 and not conditional:
        status = "strict"
    else:
        require(cash, "An accepted finite trial had no terminal cash")
        status = "bounded"
    low, high = (None, None) if reasons else (min(cash), max(cash))
    if low is not None:
        require(-size - rb.COST <= low <= high, "Invalid supported cash interval")
    return dict(
        status=status,
        low=low,
        high=high,
        entries=len(entries),
        misses=misses,
        min_out=limit,
        selected_exits=sorted(sides),
        open_reasons=sorted(reasons),
        nodes=nodes,
        lower20=None if low is None else 5 * low >= size,
        upper20=None if high is None else 5 * high >= size,
    )


def outcomes(path, size, claims):
    allowed, _, _, _, prices = entry_model.context(path.signal, size, ((105, 100),))
    needed, visible, blocked = prices[0]
    if not allowed:
        return {
            mode: dict(status="unavailable", low=None, high=None, lower20=None, upper20=None)
            for mode in MODES
        }
    if size == TON:
        require((needed, visible) == (path.limit, path.visible), "Changed 1 TON quote")
    entries = {i: entry(path, i, size, needed) for i in path.indices(ENTRY)}
    if blocked:
        require(all(state != "accept" for state, _ in entries.values()), "Physical block permits a fill")
    return {
        mode: measure(path, size, expiry, entries, needed, claims)
        | dict(visible=visible, blocked=blocked)
        for mode, expiry in zip(MODES, (None, EARLY, LATE), strict=True)
    }


def compare(local, published, size, mode, checks, key):
    prefix = f"{size}/{mode}/"
    statuses = local["status"], published.status
    require((statuses[0] == "unavailable") == (statuses[1] == "unavailable"), "Changed size eligibility")
    if statuses[0] == "unavailable":
        checks[prefix + "both_unavailable"] += 1
        return
    if hasattr(published, "min_out"):
        require(local["min_out"] == published.min_out, "Changed fixed minimum out")
        if hasattr(published, "visible"):
            require(
                (local["visible"], local["blocked"]) == (published.visible, published.blocked),
                "Changed visibility or physical block",
            )
    if statuses[0] == "unknown":
        checks[prefix + "both_open" if statuses[1] == "unknown" else prefix + "local_open"] += 1
    elif published.low is None:
        checks[prefix + "archive_open"] += 1
    else:
        ranks = published.ranks if hasattr(published, "ranks") else published.entries
        require(
            local["misses"] * ranks == published.misses * local["entries"],
            f"Different confirmed entry refusal counts at {key[:12]} {size}/{mode}",
        )
        require(
            published.low <= local["low"] <= local["high"] <= published.high,
            f"Finite support outside release at {key[:12]} {size}/{mode}",
        )
        identical = (published.low, published.high) == (local["low"], local["high"])
        checks[prefix + ("same_cash" if identical else "exact_inside_outer_bounds")] += 1


def pinned_inputs(sample):
    keys = {r["key"] for r in sample}
    fixed = {}
    for address, t0, cells in payout_grid.rows():
        key = sha256(address.upper().encode()).hexdigest()
        if key in keys:
            fixed[key] = (t0, cells)
    adaptive = {item.key: item for item in trigger.rows() if item.key in keys}
    require(fixed.keys() == adaptive.keys() == keys, "Missing published comparator")
    evidence = payout_grid.chosen()
    raw = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    picked = {}
    for i, (s, body) in enumerate(zip(curve.rows(), raw.splitlines(), strict=True)):
        key = sha256(s["jetton"].upper().encode()).hexdigest()
        if key not in keys:
            continue
        original = FreshPath(decode(body), s)
        archived = evidence.get(i)
        if archived is None:
            path, claims = original, []
        else:
            path = FreshPath((s["jetton"], archived["records"], [], None), s)
            claims = portable.evidence(original, path, archived)
        picked[key] = (path, claims, fixed[key], adaptive[key])
    require(picked.keys() == keys, "Incomplete authenticated historical tape")
    return picked


def study(sample):
    inputs = pinned_inputs(sample)
    checks = Counter()
    rows = []
    for r in sample:
        key = r["key"]
        path, claims, (t0, fixed), adaptive = inputs[key]
        require(t0 == adaptive.t0 == r["t0"] == path.signal["t0"], "Unpaired historic path")
        row = dict(r, verified_payout=bool(claims), sizes={})
        for size in SIZES:
            outcomes_at_size = outcomes(path, size, claims)
            row["sizes"][str(size)] = outcomes_at_size
            i = len(grid.CAPS) * grid.SIZES.index(size) + grid.CAPS.index(rb.CAP)
            compare(outcomes_at_size["late245"], fixed[i], size, "grid245", checks, key)
            if size == TON:
                for mode, anchor in zip(
                    MODES, (adaptive.outcome, adaptive.early, adaptive.late), strict=True
                ):
                    compare(outcomes_at_size[mode], anchor, size, mode, checks, key)
        rows.append(row)
    return rows, checks


def report(rows, checks):
    per_size = {}
    for size in SIZES:
        trials = [r["sizes"][str(size)] for r in rows]
        per_size[str(size)] = {}
        for mode in MODES:
            cells = [r[mode] for r in trials]
            eligible = [r for r in cells if r["status"] != "unavailable"]
            finite = [r for r in eligible if r["low"] is not None]
            paired = [
                (r[mode], r["late245"])
                for r in trials
                if r[mode]["low"] is not None and r["late245"]["low"] is not None
            ]
            per_size[str(size)][mode] = dict(
                status=dict(Counter(r["status"] for r in cells)),
                visible=sum(r["visible"] for r in eligible),
                blocked=sum(r["blocked"] for r in eligible),
                lower20=sum(r["lower20"] for r in finite),
                upper20=sum(r["upper20"] for r in finite),
                bounded_outcome_sum_nanoton=[sum(r[k] for r in finite) for k in ("low", "high")],
                known_pair_with_late=len(paired),
                known_pair_lower20_delta=sum(a["lower20"] - b["lower20"] for a, b in paired),
                opened=dict(Counter(e for r in eligible for e in r["open_reasons"])),
            )
    return dict(
        plan=PLAN,
        execution_allowed=False,
        hypothetical_only=True,
        launches=len(rows),
        launches_with_verified_payout=sum(r["verified_payout"] for r in rows),
        by_size=per_size,
        published_comparisons=dict(checks),
    )


def deliver(*, build=False):
    plan()
    sample = roster()
    frozen = encode(sample, pretty=True)
    path = BASE / "roster.json"
    if build and not path.exists():
        with path.open("xb") as file:
            file.write(frozen)
    require(path.read_bytes() == frozen, "Pre-registered launch selection changed")
    if build:
        require(not (BASE / "seal.json").exists(), "Already sealed")
    rows, checks = study(sample)
    audit = report(rows, checks)
    output = {"labels.json": rows, "report.json": audit}
    seal = dict(
        plan=PLAN,
        execution_allowed=False,
        roster=sha256(frozen).hexdigest(),
        **{
            name.removesuffix(".json"): sha256(encode(val, pretty=True)).hexdigest()
            for name, val in output.items()
        },
    )
    if build:
        for name, content in (output | {"seal.json": seal}).items():
            with (BASE / name).open("xb") as file:
                file.write(encode(content, pretty=True))
    require(
        read(BASE / "seal.json") == seal
        and all(
            read(BASE / name, seal[name.removesuffix(".json")]) == val for name, val in output.items()
        ),
        "Size pilot reproduction failed",
    )
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(encode(deliver(build=args.build), pretty=True).decode())
