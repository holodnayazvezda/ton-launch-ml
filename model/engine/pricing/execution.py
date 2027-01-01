"""Point-in-time features. No fitting library, files, requests or current labels here."""

from __future__ import annotations

import math
from hashlib import sha256

from model.engine.baseline import losses as stress
from model.engine.baseline import probabilities
from model.engine.common.artifacts import TON, require

SIZES = probabilities.SIZES
KEYS = tuple(map(str, SIZES))
DAY = 86_400
READY = 1_025
CLOSE = 15
MAX_ACTORS = 12
SHOCK = ("intercept", "size", "fee", "base_down", "cost") + tuple(
    f"{what}_{effect}"
    for what in ("issuer", "largest", "all", "edge_issuer", "edge_largest", "edge_all")
    for effect in ("cross", "distance", "loss")
)
BASE = (
    "p_gain",
    "logit_gain",
    "curvature",
    "p_hold_given_gain",
    "p_refusal",
    "p_positive_small",
    "p_loss",
    "p_unknown",
    "log_miss",
    "log_positive",
    "log_unsupported",
    "log_down",
    "log_retention",
)
TIMING = (
    "early_fraction",
    "mid_fraction",
    "end_fraction",
    "any_last2",
    "last_sold",
    "max_spent",
    "max_held",
    "issuer_share",
    "issuer_entry",
    "largest_sold",
    "n_repeat",
    "n_trades",
    "issued",
    "peak_age",
    "active_seconds",
    "distinct_sizes",
    "latest_move",
    "buy_entropy",
    "full_exits",
    "secs_to_ext",
    "volume_over_beta",
    "change_per_purchase",
    "crowding",
    "private_open",
)
MEMORY = (
    "known",
    "history",
    "recent",
    "gain",
    "loss",
    "profitable",
    "failure",
    "missed",
    "gain8",
    "loss8",
    "last_gain",
    "last_loss",
)
COHORT = tuple(
    f"{who}_{k}" for who in ("creator", "earlier_buyer", "buyers") for k in MEMORY
)
COHORT += (
    "one_winner",
    "one_loser",
    "repeat_demand",
    "new_demand",
    "first_winner",
    "known_count",
    "cohort_gain_share",
    "cohort_loss_share",
    "top_repeat_gain",
    "top_repeat_loss",
)
NAMES = SHOCK + BASE + tuple(probabilities.FLOW) + TIMING + COHORT
PURE = len(NAMES) - len(COHORT)
require(len(SHOCK) == stress.WIDTH and len(NAMES) == len(set(NAMES)), "Input schema")


def token(address):
    return sha256(address.upper().encode("ascii")).hexdigest()


def clamp(x, a=-1.0, b=1.0):
    return max(a, min(x, b))


def log_odds(p):
    return math.log(p) - math.log1p(-p)


def base_features(p):
    g = p[5] + p[6]
    r = p[6] / g
    return (
        g,
        clamp(log_odds(g) / 5, -2.0, 2.0),
        max(0.0, (g - 0.15) * 2),
        r,
        p[0],
        p[4],
        p[2],
        p[1],
        *(clamp(math.log(p[k] / p[3]) / 5, -2.0, 2.0) for k in (0, 4, 1, 2)),
        math.log(max(1e-15, r)) / 3,
    )


def actors(px):
    """First fifteen seconds only. Aggregate buyer records in chronological order."""
    publisher = px["launch"]["request_sender"].upper()
    raised = px["launch"]["parameters"]["beta"]
    t = px["launch"]["activation_utc"]
    require(t + CLOSE == px["through_utc_exclusive"] and raised > 0, "Clock or curve")
    cohort = {}
    traded = set()
    used = set()
    micro = [0] * 3
    n = 0
    peak_at = peak = supply = last = recent = late_flow = spent_all = external_sum = 0
    first = CLOSE
    last_side = ""
    late_side = ""
    for r in px["events"]:
        a = r["trader"].upper()
        age = r["event_utc"] - t
        require(
            0 <= age < CLOSE and r["side"] in ("buy", "sell"), "Future or invalid order"
        )
        used.add(age)
        last_side = r["side"]
        positive = last_side == "buy"
        q = r["quote_nanoton"]
        raw = r["jetton_raw"]
        w = cohort.setdefault(a, [0, 0, 0, 0])
        supply = r["circulating_supply_raw"]
        last = r["raised_funds_nanoton"]
        if last > peak:
            peak_at, peak = age, last
        if age >= 13:
            recent += 1
            late_side = last_side
        if age >= 10:
            late_flow += q if positive else -q
        if positive:
            w[0] += q
            w[1] += raw
            w[3] += 1
            spent_all += q
            if a != publisher:
                n += 1
                external_sum += q
                traded.add(q)
                micro[age // 5] += q
                first = min(first, age)
        else:
            w[2] += raw
    addr = token(publisher)
    buyers = [(k, v) for k, v in cohort.items() if v[0] > 0 and k != publisher]
    buyers.sort(key=lambda x: -x[1][0])
    volume = max(1, external_sum)
    total = max(1, spent_all)
    size = len(buyers)
    issuer = cohort.get(publisher, (0, 0, 0, 0))
    main = buyers[0][1] if buyers else (0, 0, 0, 0)
    entropy = (
        -math.fsum((v[0] / volume) * math.log(v[0] / volume) for _, v in buyers)
        if buyers
        else 0.0
    )
    terms = (
        *(v / volume for v in micro),
        float(recent > 0),
        float(late_side == "sell"),
        main[0] / volume,
        clamp((main[1] - main[2]) / max(1, supply), 0),
        clamp((issuer[1] - issuer[2]) / max(1, supply), 0),
        issuer[0] / total,
        clamp(main[2] / max(1, main[1]), 0),
        sum(v[3] > 1 for _, v in buyers) / (size + 1),
        n / (n + 10),
        clamp(math.log1p(raised / TON) / 10, 0, 2),
        (CLOSE - peak_at) / CLOSE if peak else 0.0,
        len(used) / CLOSE,
        len(traded) / max(1, n),
        clamp(late_flow / total),
        entropy / math.log(max(2, size)),
        sum(v[2] >= v[1] for _, v in buyers) / max(1, size),
        (CLOSE - first) / CLOSE,
        math.tanh(external_sum / raised * 10),
        math.tanh(last / (raised * max(1, n + issuer[3])) * 100),
        math.tanh((size - 1) / 8),
        float(bool(spent_all and not n)),
    )
    require(
        len(terms) == len(TIMING) and all(map(math.isfinite, terms)),
        "Prefix statistics",
    )
    tracked = tuple((token(a), v[0] / volume) for a, v in buyers[:MAX_ACTORS])
    return addr, tracked, terms


def observe(table, addr, time, bits):
    """One update per role and launch. Never count four counterfactual stakes four times."""
    gain, down, green, unknown, miss = bits
    row = table.setdefault(addr, [0] * 9)
    require(
        0 < time and row[1] <= time and all(v in (0, 1) for v in bits),
        "Stale or invalid settlement",
    )
    row[0] += 1
    row[1] = time
    for i, bit in enumerate((gain, down, green, unknown, miss), 2):
        row[i] += bit
    row[7] = (row[7] * 2 + gain) & 255
    row[8] = (row[8] * 2 + down) & 255


def learn(state, owner, buyers, ready, bits):
    observe(state["issuers"], owner, ready, bits)
    for addr, _ in buyers:
        observe(state["buyers"], addr, ready, bits)


def empty_state():
    return {"issuers": {}, "buyers": {}}


def memory(record, t):
    if not record:
        return (0.0,) * len(MEMORY)
    n, seen, g, b, p, u, z, gh, bh = record
    require(
        n > 0
        and seen <= t
        and 0 <= min(g, b, p, u, z) <= max(g, b, p, u, z) <= n
        and 0 <= min(gh, bh) <= max(gh, bh) < 256,
        "Invalid prior activity",
    )
    return (
        1.0,
        math.tanh(math.log1p(n) / 4),
        2 ** (-(t - seen) / (7.0 * DAY)),
        math.log1p(g * 12 / (n + 4)),
        math.log1p(b * 12 / (n + 4)),
        p / (n + 3),
        u / (n + 1),
        z / (n + 3),
        gh.bit_count() / (min(n, 8) + 2),
        bh.bit_count() / (min(n, 8) + 2),
        float(gh & 1),
        float(bh & 1),
    )


def past(state, who, buyers, t):
    authors, investors = state["issuers"], state["buyers"]
    c = memory(authors.get(who), t)
    as_buyer = memory(investors.get(who), t)
    mem = [(v, memory(investors.get(a), t)) for a, v in buyers]
    top = mem[0][1] if mem else (0.0,) * len(MEMORY)
    terms = (
        *c,
        *as_buyer,
        *(math.fsum(v * r[i] for v, r in mem) for i in range(len(MEMORY))),
        max((r[3] for _, r in mem), default=0.0),
        max((r[4] for _, r in mem), default=0.0),
        math.fsum(v for v, r in mem if r[1] > 0.4),
        math.fsum(v for v, r in mem if not r[0]),
        max((r[8] for _, r in mem), default=0.0),
        sum(r[0] for _, r in mem) / (len(mem) + 1),
        math.fsum(v for v, r in mem if r[3] > 0),
        math.fsum(v for v, r in mem if r[4] > 0),
        top[3],
        top[4],
    )
    require(len(terms) == len(COHORT), "History feature width")
    return terms


def common(px, state, parsed=None):
    motion = probabilities.features(px)
    who, buyers, timing = actors(px) if parsed is None else parsed
    history = past(state, who, buyers, px["launch"]["activation_utc"])
    return stress.positions(px), (*motion, *timing, *history)


def signals(parts, amount, vector):
    book, shared = parts
    require(amount in SIZES, "Unsupported amount")
    probabilities.validate(vector)
    terms = (*stress.features(book, amount, vector), *base_features(vector), *shared)
    require(
        len(terms) == len(NAMES) and all(map(math.isfinite, terms)), "Feature schema"
    )
    return terms
