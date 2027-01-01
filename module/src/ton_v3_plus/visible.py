"""Causal inputs shared by research and standalone inference. No network or labels."""

from __future__ import annotations

import math
from collections import Counter

from tonml.core import TON, require

from .sources import ident

COOL = 120
DAY = 86400


def small(x):
    return x / (1 + x)


def decay(s, scale):
    return 2.0 ** (-s / scale)


def mean(values):
    return math.fsum(values) / max(1, len(values))


def parties(px):
    launch = px["launch"]
    t = launch["activation_utc"]
    require(px["through_utc_exclusive"] == t + 15, "Need exactly the first 15 seconds")
    owner = ident(launch["request_sender"])
    spend = {}
    previous = 0
    for event in px["events"]:
        age = event["event_utc"] - t
        require(previous <= age < 15, "Unordered or future trade")
        previous = age
        if event["side"] == "buy":
            who = ident(event["trader"])
            if who != owner:
                spend[who] = spend.get(who, 0) + event["quote_nanoton"]
    return (
        t,
        owner,
        spend,
        launch["initial_buy_nanoton"],
        launch["parameters"]["base_fee_bps"],
    )


def initial():
    return {"issuers": {}, "buyers": {}, "pairs": {}, "last": 0}


def update(state, roles):
    """Keep only past appearance information. No settlement info is required."""
    t, owner, spend, seed, fee = roles
    require(t >= state["last"], "Wake-up queue out of order")
    state["last"] = t

    def touch(bucket, who, size):
        x = state[bucket].setdefault(who, [t, t, 0, 0.0, 0.0, 0, 0, 0.0])
        gap = t - x[1]
        x[1] = t
        x[2] += 1
        x[3] = x[3] * decay(gap, 3600) + 1.0
        x[4] = x[4] * decay(gap, 3 * DAY) + 1.0
        x[5] = size
        x[6] = fee
        x[7] = x[7] * decay(gap, 3600) + size / TON

    touch("issuers", owner, seed)
    for who, amount in spend.items():
        touch("buyers", who, amount)
        pair = state["pairs"].setdefault(owner + who, [t, 0])
        pair[0] = t
        pair[1] += 1


def repeat_features(state, roles):
    t, owner, spend, seed, fee = roles
    require(
        not state["last"] or state["last"] + COOL <= t,
        "Prior appearance from the future",
    )

    def prior(bucket, key, current):
        x = state[bucket].get(key)
        if not x:
            return (0.0,) * 12
        first, last, n, hot, warm, previous, old_fee, volume = x
        a = t - last
        require(COOL <= a and first <= last, "Late memory update")
        return (
            1.0,
            math.log1p(n),
            decay(a, 1800),
            decay(a, DAY),
            decay(t - first, DAY),
            small(hot * decay(a, 3600)),
            small(warm * decay(a, 3 * DAY)),
            float(previous == current),
            float(old_fee == fee),
            math.log1p(volume * decay(a, 3600)),
            math.log1p(previous / TON),
            math.tanh(math.log((current + TON) / (previous + TON))),
        )

    values = list(prior("issuers", owner, seed))
    values.extend(prior("buyers", owner, seed)[:6])
    buyers = [prior("buyers", a, v) for a, v in spend.items()]
    values.extend(buyers[0] if buyers else [0.0] * 12)
    for k in (0, 1, 2, 3, 4, 7, 8):
        xs = [v[k] for v in buyers]
        values.extend((mean(xs), max(xs, default=0.0)))
    pairages = []
    issuers = paired = pairvol = 0
    for who, amount in spend.items():
        issuers += who in state["issuers"]
        row = state["pairs"].get(owner + who)
        if row:
            require(row[0] + COOL <= t, "Premature pair")
            pairages.append(decay(t - row[0], DAY))
            paired += row[1]
            pairvol += amount
    n = max(1, len(spend))
    values.extend(
        (
            issuers / n,
            len(pairages) / n,
            mean(pairages),
            max(pairages, default=0.0),
            math.log1p(paired),
            pairvol / max(1, sum(spend.values())),
        )
    )
    require(len(values) == 50, "Activity width")
    return tuple(values)


def available(book, who, t, eager=False):
    row = book.get(who)
    if not row or row[0] + (0 if eager else COOL) > t:
        return None
    require(len(row) == 9 and 0 < row[1] < row[0] <= t, "Origin above allowed clock")
    return row


def account_vector(r, t):
    if not r:
        return (0.0,) * 12
    _cutoff, born, source, amount, n, activated, delay, outgoing, credited = r
    age = t - born
    return (
        1.0,
        math.log1p(age / 3600),
        decay(age, 3600),
        decay(age, DAY),
        decay(age, 30 * DAY),
        float(bool(source)),
        math.log1p(amount / TON),
        n / 3,
        float(activated),
        math.log1p(delay),
        small(outgoing),
        float(credited),
    )


def wallet_features(book, roles, eager=False):
    t, owner, spend, _, _ = roles
    person = available(book, owner, t, eager)
    records = {who: available(book, who, t, eager) for who in spend}
    buyers = [account_vector(r, t) for r in records.values()]
    result = list(account_vector(person, t))
    result.extend(buyers[0] if buyers else [0.0] * 12)
    for k in (0, 1, 2, 3, 4, 6, 8, 11):
        result.append(mean([a[k] for a in buyers]))
    sources = Counter()
    linked = linkvol = direct = originvol = simultaneous = same_value = 0
    issuer_source = person[2] if person else None
    issuer_born = person[1] if person else None
    for who, r in records.items():
        if not r:
            continue
        if r[2]:
            sources[r[2]] += 1
            originvol += spend[who]
            if r[2] == issuer_source:
                linked += 1
                linkvol += spend[who]
            direct += r[2] == owner or who == issuer_source
        if issuer_born:
            simultaneous += abs(r[1] - issuer_born) < 3600
            same_value += r[3] == person[3] and r[3] > 0
    n = max(1, len(spend))
    capital = max(1, sum(spend.values()))
    result.extend(
        (
            len(sources) / n,
            max(sources.values(), default=0) / n,
            sum(x * (x - 1) for x in sources.values()) / max(1, n * (n - 1)),
            linked / n,
            linkvol / capital,
            direct / n,
            originvol / capital,
            simultaneous / n,
            same_value / n,
            float(bool(issuer_source and issuer_source in spend)),
        )
    )
    require(len(result) == 42, "Origin feature width")
    return tuple(result)


def burst_features(px, marks):
    requests, zero = marks
    launch = px["launch"]
    p = launch["parameters"]
    t = launch["activation_utc"]
    require(
        px["through_utc_exclusive"] == t + 15
        and all(0 <= q.age < 15 for q in requests),
        "Late order",
    )
    events = px["events"]
    virt = p["beta"]
    last = events[-1]["raised_funds_nanoton"] if events else 0
    # Approximate flow that would consume five percent of the entry price limit.
    # These are microstructure predictors only, never payout labels.
    buffer = max(1.0, (virt + last) * (math.sqrt(1.05) - 1))
    press = [0.0] * 15
    failed = [0.0] * 15
    n = [0] * 15
    sale = [0.0] * 15
    tickets = []
    creator_notional = []
    for r in requests:
        if r.op == "buy":
            if r.filled:
                press[r.age] += r.principal / buffer
                n[r.age] += 1
                tickets.append(r.principal / buffer)
                if r.creator:
                    creator_notional.append(r.principal / buffer)
            else:
                failed[r.age] += r.principal / buffer
    for e in events:
        a = e["event_utc"] - t
        require(0 <= a < 15, "Late sale")
        if e["side"] == "sell":
            sale[a] += e["quote_nanoton"] / buffer
    idx = [i for i, v in enumerate(n) if v]
    wait = 15 - idx[-1] if idx else 15
    gap = (idx[-1] - idx[0]) / (len(idx) - 1) if len(idx) > 1 else 15.0
    total = sum(press)
    row = [
        math.log1p(buffer / TON),
        len(idx) / 15,
        math.tanh(wait / max(1, gap)),
        small(gap),
        small(max(tickets, default=0.0)),
        small(mean(tickets)),
        small(sum(creator_notional)),
        float(zero),
        math.log1p(last / TON),
        math.log1p(max(0, p["raising_funds"] - last) / buffer),
        sum(a > 1 for a in tickets) / max(1, len(tickets)),
        small(sum(failed)),
    ]
    for window in (2, 5, 10, 15):
        b = sum(press[-window:])
        f = sum(failed[-window:])
        s = sum(sale[-window:])
        c = sum(n[-window:])
        row.extend(
            (
                math.log1p(b),
                math.log1p(f),
                math.log1p(s),
                math.tanh(b - s),
                small(c),
                small(f / (b + 0.1)),
                b / max(0.01, total),
                math.tanh((b - s) * 5 / window),
            )
        )
    require(len(row) == 44 and all(math.isfinite(x) for x in row), "Pressure features")
    return tuple(row)


def vector(name, base, context, burst, activity, wallet):
    """The same order is used by sklearn and portable inference."""
    common = tuple(base) + tuple(context)
    if name == "base":
        return common
    if name == "repeats":
        return common + activity
    if name == "wallet":
        return common + wallet
    if name == "burst":
        return common + burst
    if name == "focused":
        return tuple(base[168:]) + tuple(context) + burst + activity + wallet
    if name == "compact":
        return tuple(base[:168]) + tuple(context) + activity + wallet
    require(name in ("all", "instant"), "Unknown view")
    return common + burst + activity + wallet
