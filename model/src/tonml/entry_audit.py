"""Observed TON master requests and their local quote paths. No wallet or order API.

The portable projection contains all curve calls needed to verify each master's
[60,65) interval. A later arrival can have an earlier message creation time.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from typing import NamedTuple

from . import scenario_curve as c
from .core import DATA, HOME, TON, digest, encode, put, read, require, save, utc

BASE = HOME / "entry_audit"
PLAN = "0ed0c2bb8ee6ffeb3a4660f175fb45b3139d5d724b9a8af43d7250bd694bc728"
LOCK = "dda28144f8cf72448a491ee22ff209400eb3d6a846014621d83fc41e128f06e0"
CAPS = (200, 500, 1000)
START, END = 60, 65
LIMIT = 4_000_000
TAPE = BASE / "requests.jsonl.gz"
FOCUS = 500
PATH = ("initial", "just_before_own_LT", "just_after_own_LT", "strictly_before_65")


class Call(NamedTuple):
    age: int
    lt: int
    created_age: int
    operation: str
    owner: int
    requested: int | None
    minimum: int | None
    partner: int | None
    referrer: int | None
    exit_code: int
    message_value: int
    event: list | None

    @property
    def originated(self):
        return self.operation == "buy" and START <= self.created_age < END

    @property
    def focal(self):
        return self.originated and self.requested == TON and self.partner == self.referrer == 0


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["state_sha256"] == c.TAPE_SHA
        and spec["stake_nanoton"] == TON
        and tuple(spec["caps_bps"]) == CAPS
        and tuple(spec["request_fields"]) == Call._fields
        and spec["focus_bps"] == FOCUS
        and tuple(spec["path"]) == PATH
        and (START, END) == (c.DECISION, c.ENTRY) == (60, 65)
        and spec["event_fields"]
        == ["quote_nanoton", "jetton_raw", "circulating_supply_raw", "raised_funds_nanoton"]
        and spec["execution_allowed"] is False,
        "Unknown entry audit",
    )
    return spec


def population():
    sources = design()["manifests"]
    states = {s["jetton"]: s for s in c.rows() if s["source"] in sources}
    cutoff = utc("2026-11-28")
    require(
        len(states) == 13302 and all(s["t0"] + 1800 <= cutoff for s in states.values()),
        "Different indexed launch population",
    )
    return states


def original(root, manifest, name):
    """Streaming integrity check against the two original local indexes."""
    checksum = sha256()
    filename = name + ".jsonl"
    n = 0
    with (root / filename).open("rb") as stream:
        for line in stream:
            checksum.update(line)
            n += 1
            yield json.loads(line)
    require(
        n == manifest[name] and checksum.hexdigest() == manifest["files"][filename],
        "Unverified TON Center index",
    )


def link(tx, event, owners):
    side = tx["operation"]
    success = tx["status"] == "success"
    ordinary = side in ("buy", "sell")
    require(
        tx["has_trade"] is (event is not None)
        and (event is not None) == (ordinary and success)
        and (not ordinary or tx["terms"] == "decoded")
        and tx["compute_success"] is success
        and tx["aborted"] is not success,
        "Unmatched request status",
    )
    if success:
        require(
            tx["action_success"] is True and tx["action_code"] == tx["exit_code"] == 0,
            "Unverified action",
        )
    else:
        require(tx["status"] == "aborted" and tx["exit_code"] in (21, 29), "Unverified rejection")
    owner = 0
    if ordinary:
        require(
            tx["request_owner"] and (side != "buy" or tx["sender"] == tx["request_owner"]),
            "Missing owner",
        )
        owner = owners.setdefault(tx["request_owner"], len(owners) + 1)
    if event:
        require(
            (
                event["account"],
                event["transaction_hash"],
                event["transaction_lt"],
                event["event_utc"],
                event["query_id"],
                event["message_hash"],
                event["trader"],
                event["side"],
            )
            == (
                tx["account"],
                tx["hash"],
                tx["lt"],
                tx["utime"],
                tx["query_id"],
                tx["trade_message_hash"],
                tx["request_owner"],
                side,
            )
            and event["project"] == "uranus"
            and event["age_seconds"] == tx["age_seconds"]
            and event["origin"] == "ordinary_trade"
            and not event["graduated"]
            and event["amount_out"] >= tx["min_out"]
            and event["amount_in"] <= tx["requested_amount"],
            "Unmatched TradeEvent",
        )
        quote, units = event["quote_nanoton"], event["jetton_raw"]
        require(
            (event["amount_in"], event["amount_out"])
            == ((quote, units) if side == "buy" else (units, quote)),
            "Mismatched event quantities",
        )
        event = [quote, units, event["circulating_supply_raw"], event["raised_funds_nanoton"]]
    return Call(
        tx["age_seconds"],
        tx["lt"],
        tx["age_seconds"] + tx["message_created_utc"] - tx["utime"],
        side,
        owner,
        tx["requested_amount"],
        tx["min_out"],
        tx["partner_fee_bps"],
        tx["referrer_fee_bps"],
        tx["exit_code"],
        tx["message_value_nanoton"],
        event,
    )


def project(states):
    """Read only pinned historical source tables. Keep no owner addresses in the projection."""
    out, messages, owners = {}, set(), {}
    for source, pin in sorted(design()["manifests"].items()):
        root = DATA / "ton_ml_indexed"
        if source == "jun_jul":
            root = root / source
        doc = read(root / "manifest.json", pin)
        require(
            doc["end_utc_exclusive"] <= utc("2026-11-28") and doc["horizon_seconds"] == 1800,
            "Source outside the approved historical range",
        )
        last, batches = {}, defaultdict(list)
        stop = defaultdict(lambda: END)
        for t in original(root, doc, "transactions"):
            k = t["account"]
            if k not in states:
                continue
            row = states[k]
            age = t["age_seconds"]
            require(
                row["source"] == source and t["utime"] == row["t0"] + age and 0 <= age < 1800,
                "Unmatched master or activation",
            )
            require(t["lt"] > t["prev_trans_lt"] >= 0, "Invalid logical time")
            require(
                (t["prev_trans_lt"], t["prev_trans_hash"], t["state_before"]) == last[k][:3]
                and last[k][3] <= age
                if k in last
                else age == 0 and t["prev_trans_lt"] == 0 and t["operation"] == "init",
                "Gap in master chain",
            )
            last[k] = (t["lt"], t["hash"], t["state_after"], age)
            created = t["message_created_utc"]
            require(type(created) is int and 0 < created <= t["utime"], "Invalid creation clock")
            if age < START:
                continue
            if t["operation"] == "buy" and START <= created - row["t0"] < END:
                stop[k] = max(stop[k], age + 1)
            # All observed in-window messages reached the master by +70.
            # Refuse to truncate a later candidate if the archive changes.
            if age < 80:
                batches[k].append(t)
        require(
            set(last) == {k for k, r in states.items() if r["source"] == source}
            and max(stop.values(), default=END) <= 80,
            "Insufficient request projection",
        )
        events = {}
        for event in original(root, doc, "events"):
            k = event["account"]
            if k in states and START <= event["age_seconds"] < stop[k]:
                key = event["transaction_hash"]
                require(key not in events, "Duplicate trade")
                events[key] = event
        for k, txs in sorted(batches.items()):
            calls = []
            for t in txs:
                if t["age_seconds"] >= stop[k]:
                    break
                msg = t["in_msg_hash"]
                require(msg and msg not in messages and t["bounced"] is False, "Unverified message")
                messages.add(msg)
                calls.append(link(t, events.pop(t["hash"], None), owners))
            if calls:
                out[k] = calls
        require(not events, "Unpaired event")
    return out


def projection_bytes(tape):
    return b"".join(encode([k, tape[k]]) for k in sorted(tape))


def threshold(row, bps):
    """Same integer ceiling as entry_model.context, before the observation ends."""
    p = row["parameters"]
    x, y = p["alpha"] - row["s60"], p["beta"] + row["r60"]
    denominator = (10_000 + bps) * y
    return (TON * x * 10_000 + denominator - 1) // denominator


def quantity(p, state):
    return c._buy(p, *state, TON)[0]


def advance(p, state, call):
    """Reprice a direct ordinary request with its original gross amount and minimum."""
    if call.operation not in ("buy", "sell") or call.exit_code not in (0, 21):
        return None, None, "unsupported_request"
    if call.referrer not in (0, None) or call.partner not in (0, 60):
        return None, None, "ambiguous_fee"
    s, r = state
    params = {**p, "base_fee_bps": p["base_fee_bps"] + call.partner}
    if call.operation == "buy":
        got, credit, reason = c._buy(params, s, r, call.requested)
        if reason:
            return None, None, reason
        after = (s + got, r + credit)
    else:
        got, fee, reason = c._sell(params, s, r, call.requested)
        if reason:
            return None, None, reason
        after = (s - call.requested, r - got - fee)
    if (got >= call.minimum) != (call.event is not None):
        return None, None, "different_slippage_result"
    return got, after if call.event is not None else state, None


def observed(p, state, call):
    if call.operation not in ("buy", "sell"):
        require(
            call.operation in ("creator_claim", "other") and call.event is None, "Unverified non-trade"
        )
        return state
    require(
        type(call.requested) is int
        and call.requested > 0
        and type(call.minimum) is int
        and call.minimum >= 0
        and call.owner > 0,
        "Invalid request",
    )
    after = state
    if call.event is not None:
        q, u, s, r = call.event
        buy = call.operation == "buy"
        ev = {
            "quote_nanoton": q,
            "jetton_raw": u,
            "circulating_supply_raw": s,
            "raised_funds_nanoton": r,
            "side": call.operation,
            "graduated": False if buy else None,
            "amount_in": q if buy else u,
            "amount_out": u if buy else q,
        }
        require(
            call.exit_code == 0
            and ev["amount_out"] >= call.minimum
            and (q <= call.requested if buy else u == call.requested),
            "Trade outside request bounds",
        )
        after = c._trade(p, *state, ev)
    else:
        require(call.exit_code in (21, 29), "Missing event without known rejection")
    if not call.referrer and call.exit_code != 29:
        output, next_state, reason = advance(p, state, call)
        if (
            reason == "exit_rounds_to_zero"
            and call.operation == "sell"
            and call.exit_code == 21
            and call.event is None
            and call.minimum == 0
        ):
            # The master refused a dust sale. A price limit cannot explain it.
            # No reserve movement is observed. Omission sensitivity stays unknown.
            return state
        require(
            not reason and next_state == after and (not call.event or output == ev["amount_out"]),
            "Original request does not reproduce",
        )
    return after


def without(p, before, own, subsequent):
    """Omit only this buy. Unresolved slippage or ownership invalidates this proxy."""
    require(own.focal and own.event and own.age < END, "Omission requires a timely, observed focal buy")
    state = before
    lower = {own.owner}
    for other in subsequent:
        if other.age >= END:
            break
        if other.operation == "sell" and other.owner in lower:
            return None, "possibly_short_wallet"
        out, state, reason = advance(p, state, other)
        if reason:
            return None, reason
        if other.operation == "buy" and other.event is not None and out < other.event[1]:
            lower.add(other.owner)
    units = quantity(p, state)
    return units, None if units else "no_quote"


class Observation(NamedTuple):
    row: dict
    call: Call
    quotes: tuple
    omitted: int | None
    reason: str | None

    @property
    def timely(self):
        return self.call.age < END and self.call.event is not None


def check_call(call):
    """Reject malformed redacted records before using comparisons or arithmetic."""
    require(
        all(
            type(v) is int and v >= 0
            for v in (call.age, call.created_age, call.owner, call.exit_code, call.message_value)
        )
        and type(call.lt) is int
        and call.lt > 0
        and START <= call.age < 80
        and call.created_age <= call.age,
        "Malformed request clock or intent",
    )
    if call.operation not in ("buy", "sell"):
        require(
            call.operation in ("creator_claim", "other")
            and call.owner == call.exit_code == 0
            and all(
                v is None
                for v in (call.requested, call.minimum, call.partner, call.referrer, call.event)
            ),
            "Unverified nontrade call",
        )
        return
    require(
        call.owner > 0
        and type(call.requested) is int
        and call.requested > 0
        and type(call.minimum) is int
        and call.minimum >= 0
        and type(call.partner) is int
        and call.partner in (0, 60)
        and (call.referrer is None or (type(call.referrer) is int and 0 <= call.referrer < 10000))
        and (call.operation != "buy" or call.message_value >= call.requested)
        and call.exit_code in (0, 21, 29)
        and (call.exit_code == 0) == (call.event is not None),
        "Malformed decoded call",
    )
    if call.event is not None:
        require(
            type(call.event) is list
            and len(call.event) == 4
            and all(type(v) is int and v >= 0 for v in call.event),
            "Invalid TradeEvent",
        )


def walk(row, calls):
    """Recreate all LT-ordered observations, including the late follow-up of in-window buys."""
    p = row["parameters"]
    start, stop = (row["s60"], row["r60"]), (row["s65"], row["r65"])
    state = endpoint = start
    requested = []
    focal = []
    horizon = END
    last_lt, last_age = 0, START
    for i, call in enumerate(calls):
        check_call(call)
        require(call.lt > last_lt and call.age >= last_age, "Repeated LT or reversed time")
        last_lt, last_age = call.lt, call.age
        if call.originated:
            requested.append((row["jetton"], call))
            horizon = max(horizon, call.age + 1)
        before = state
        state = observed(p, state, call)
        if call.age < END:
            endpoint = state
        if call.focal:
            require(c.eligible(row, TON), "A focal buy has no eligible initial quote")
            path = tuple(quantity(p, st) for st in (start, before, state, stop))
            require(all(x is not None for x in path), "Focal path is not fully quoted")
            if call.event is not None:
                require(
                    path[1] == call.event[1]
                    and call.event[0] == TON * 10000 // (10000 + p["base_fee_bps"]),
                    "Focal quote/credit differ from observed event",
                )
            omitted, reason = None, None
            if call.event is not None and call.age < END:
                omitted, reason = without(p, before, call, calls[i + 1 :])
                require((omitted is None) == bool(reason), "Unknown sensitivity is not a rejection")
            focal.append(Observation(row, call, path, omitted, reason))
    require(endpoint == stop and last_age < horizon, "State at +65 differs or unnecessary tail")
    return requested, focal


def breakdown(pairs):
    """Counts are requests, including repeats. They do not measure orders submitted by a client."""
    by_owner = Counter(c.owner for _, c in pairs)
    by_contract = Counter(k for k, _ in pairs)
    counts = {}
    for key, group in (("before", -1), ("tie", 0), ("after", 1)):
        subset = [q for _, q in pairs if ((q.age > END) - (q.age < END)) == group]
        counts[key] = {
            "accepted": sum(q.event is not None for q in subset),
            "rejected": sum(q.event is None for q in subset),
        }
    return {
        "requests": len(pairs),
        "launches": len(by_contract),
        "senders": len(by_owner),
        "most_active_sender": max(by_owner.values(), default=0),
        "top_four_sender_requests": sum(v for _, v in by_owner.most_common(4)),
        "most_active_launch": max(by_contract.values(), default=0),
        "by_master_arrival": counts,
        "message_to_master_seconds": dict(Counter(str(c.age - c.created_age) for _, c in pairs)),
        "exit_codes": dict(Counter(str(c.exit_code) for _, c in pairs)),
    }


def compare(pairs):
    """Each pair compares two integer token quantities to the same launch-specific minimum."""
    out = Counter({"yes_yes": 0, "yes_no": 0, "no_yes": 0, "no_no": 0, "unknown": 0, "different_raw": 0})
    for left, right, minimum in pairs:
        if left is None or right is None:
            out["unknown"] += 1
            continue
        out["different_raw"] += int(left != right)
        out[("yes_" if left >= minimum else "no_") + ("yes" if right >= minimum else "no")] += 1
    return dict(out)


def evaluate_cap(items, bps):
    """Compare actual minima, the mechanical path, and optional omission on timely successes."""
    pairs = [(r, threshold(r.row, bps)) for r in items]
    timely = [(r, m) for r, m in pairs if r.timely]

    def path(seq):
        return {
            "n": len(seq),
            "fits": {k: sum(r.quotes[i] >= m for r, m in seq) for i, k in enumerate(PATH)},
            "decision_to_execution_LT": compare((r.quotes[0], r.quotes[1], m) for r, m in seq),
            "before_to_after_LT": compare((r.quotes[1], r.quotes[2], m) for r, m in seq),
            "execution_LT_to_endpoint": compare((r.quotes[1], r.quotes[3], m) for r, m in seq),
        }

    valid = [(r, m) for r, m in timely if r.omitted is not None]
    fits = sum(r.omitted >= m for r, m in valid)
    return {
        "minimum_raw_equals_cap": sum(r.call.minimum == m for r, m in pairs),
        "minimum_raw_at_least_cap": sum(r.call.minimum >= m for r, m in pairs),
        "minimum_raw_within_1pct_of_cap": sum(abs(r.call.minimum - m) * 100 <= m for r, m in pairs),
        "timely_accepted_with_minimum_at_least_cap": sum(r.call.minimum >= m for r, m in timely),
        "all_focal_quoted": path(pairs),
        "timely_accepted": path(timely),
        "omission_given_timely_accepted": {
            "known": len(valid),
            "fits": fits,
            "fit_bounds_count": [fits, fits + len(timely) - len(valid)],
            "execution_LT_to_replay": compare((r.quotes[1], r.omitted, m) for r, m in timely),
            "endpoint_to_replay": compare((r.quotes[3], r.omitted, m) for r, m in timely),
        },
    }


def summarize(states, tape):
    design()
    require(set(tape) <= set(states) and all(tape.values()), "Missing master or empty projection")
    all_requests, matched = [], []
    for k, row in states.items():
        require(k == row["jetton"], "Wrong launch mapping")
        pairs, items = walk(row, tape.get(k, ()))
        all_requests.extend(pairs)
        matched.extend(items)

    def focal(items):
        return breakdown([(r.row["jetton"], r.call) for r in items])

    timely = [r for r in matched if r.timely]
    require(sum(c.focal for _, c in all_requests) == len(matched) and timely, "Broken scope")
    sensitivity = Counter(r.reason for r in timely if r.reason is not None)
    return {
        "schema": "tonml.entry_audit/1",
        "execution_allowed": False,
        "plan_sha256": PLAN,
        "scope": {
            "launches": len(states),
            "eligible_minute": sum(c.eligible(s, TON) for s in states.values()),
            "sources": dict(Counter(s["source"] for s in states.values())),
            "projected_masters": len(tape),
            "projected_calls": sum(map(len, tape.values())),
            "originated_buy_requests": breakdown(all_requests),
            "direct_1_ton": focal(matched),
            "timely_accepted_direct_1_ton": focal(timely),
        },
        "direct_1_ton": {
            "curve_fee_bps": dict(Counter(str(r.row["parameters"]["base_fee_bps"]) for r in matched)),
            "message_values_nanoton": dict(Counter(str(r.call.message_value) for r in matched)),
            "minimum_is_one_raw_unit": sum(r.call.minimum == 1 for r in matched),
            "unknown_omissions": dict(sensitivity),
            "caps_bps": {str(bps): evaluate_cap(matched, bps) for bps in CAPS},
        },
    }


def safe(path):
    require(
        path.resolve() == path and path.is_file() and 0 < path.stat().st_size <= LIMIT,
        "Missing, oversized or redirected audit file",
    )
    return path


def seal():
    spec = design()
    require(bool(LOCK), "Entry replay is not sealed")
    meta = read(safe(BASE / "seal.json"), LOCK)
    require(
        meta["plan_sha256"] == PLAN
        and meta["state_sha256"] == c.TAPE_SHA
        and meta["manifests"] == spec["manifests"]
        and 0 < meta["projection_bytes"] <= LIMIT,
        "Wrong research sources",
    )
    return meta


def report():
    """Read the sealed summary without replaying transactions."""
    meta = seal()
    doc = read(safe(BASE / "report.json"), meta["report_sha256"])
    require(doc["plan_sha256"] == PLAN and doc["execution_allowed"] is False, "Unknown entry report")
    return doc


def read_projection(meta):
    require(digest(safe(TAPE)) == meta["archive_sha256"], "Changed request projection")
    with gzip.open(TAPE, "rb") as stream:
        raw = stream.read(meta["projection_bytes"] + 1)
    require(
        len(raw) == meta["projection_bytes"] and sha256(raw).hexdigest() == meta["projection_sha256"],
        "Unexpected or truncated projection",
    )
    tape = {}
    for line in raw.splitlines():
        master, calls = json.loads(line)
        require(master not in tape, "Duplicate master projection")
        tape[master] = [Call(*q) for q in calls]
    require(projection_bytes(tape) == raw, "Noncanonical request projection")
    return tape


def verify(*, sources=False):
    """Portable replay from compressed calls, optionally reproject both local source archives."""
    meta = seal()
    states = population()
    tape = read_projection(meta)
    if sources:
        require(
            projection_bytes(project(states)) == projection_bytes(tape),
            "Original archives do not reproduce the portable audit",
        )
    doc = summarize(states, tape)
    require(encode(doc) == encode(report()), "Entry replay changed")
    return doc


def build():
    """One-time seal. Published audits are immutable."""
    spec = design()
    dest = BASE / "report.json"
    target = BASE / "seal.json"
    require(
        not LOCK and all(p.resolve() == p and not p.exists() for p in (dest, target, TAPE)),
        "Entry audit is already published",
    )
    states = population()
    tape = project(states)
    raw = projection_bytes(tape)
    doc = summarize(states, tape)
    require(len(raw) <= LIMIT and len(encode(doc, pretty=True)) <= LIMIT, "Oversized audit")
    put(TAPE, gzip.compress(raw, compresslevel=6, mtime=0))
    save(dest, doc)
    meta = {
        "plan_sha256": PLAN,
        "state_sha256": c.TAPE_SHA,
        "manifests": spec["manifests"],
        "archive_sha256": digest(TAPE),
        "projection_sha256": sha256(raw).hexdigest(),
        "projection_bytes": len(raw),
        "report_sha256": digest(dest),
    }
    require(
        tape == read_projection(meta) and doc == read(dest, meta["report_sha256"]),
        "Write verification failed",
    )
    save(target, meta)
    return digest(target)


def show(doc):
    scope = doc["scope"]
    total, small = scope["originated_buy_requests"], scope["direct_1_ton"]
    detail = doc["direct_1_ton"]
    print(f"TON · {scope['launches']} запусков · создание сообщения в [60,65) с после запуска")
    print(
        f"До контракта за первые 1800 с дошло запросов на покупку · {total['requests']} на {total['launches']} запусках"
    )
    print(
        f"Прямые запросы ровно на 1 TON · {small['requests']} от {small['senders']} отправителей на {small['launches']} запусках"
    )
    status = small["by_master_arrival"]
    print(
        f"Приняты до +65 с {status['before']['accepted']}, на +65 с {status['tie']['accepted']}, позже {status['after']['accepted']}, отклонено {sum(q['rejected'] for q in status.values())}"
    )
    print(
        f"Минимум в одну неделимую единицу жетона у {detail['minimum_is_one_raw_unit']} из {small['requests']} запросов."
    )
    print("Только принятые до +65 с. Число покупок, проходящих по заданному пределу цены.")
    print("Предел    Всего   На +60 с   Перед покупкой   После покупки   До +65 с   Без этой покупки")
    for bps in CAPS:
        cap = detail["caps_bps"][str(bps)]
        row = cap["timely_accepted"]
        omitted = cap["omission_given_timely_accepted"]
        a, b, d, e = (row["fits"][k] for k in PATH)
        print(
            f"{f'+{bps // 100}%':<4}      {row['n']:4d}       {a:4d}             {b:4d}            {d:4d}       {e:4d}           {omitted['fits']}/{omitted['known']}"
        )
    ref = detail["caps_bps"][str(FOCUS)]
    print(
        f"При +{FOCUS / 100:g}% фактический минимум жетонов отличался от расчётного не более чем на 1% у {ref['minimum_raw_within_1pct_of_cap']} из {small['requests']} запросов."
    )
    print(
        "Лимит задан относительно цены по резервам в конце первой минуты. Котировка перед +65 с уже учитывает принятую покупку."
    )
    print(
        "При исключении покупки знаменатель содержит только случаи с однозначным пересчётом. Исполнение нашим кошельком не проверено."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="Recompute from the two historical local indexes"
    )
    parser.add_argument("--json", action="store_true", help="Print the verified report as JSON")
    args = parser.parse_args()
    doc = verify(sources=args.sources)
    if args.json:
        print(encode(doc, pretty=True).decode(), end="")
    else:
        show(doc)


if __name__ == "__main__":
    main()
