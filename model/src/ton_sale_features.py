"""Features for two publication times on each early TON buyer. Pure Python."""

from __future__ import annotations

import collections
import dataclasses
import math
from hashlib import sha256

from tonml import earliness
from tonml.core import DATA, TON, require

BASE = DATA / "ton_fleet" / "sell"
PLAN = "fbea3bcdfd76db7786a8cacf578bc2ea49b8279f320291ba1726171fefb3d5d9"
HEADS = ("early", "remaining")
WIDTH = {"early": 8, "remaining": 16}


@dataclasses.dataclass(frozen=True)
class Purchase:
    owner: str
    tx: str
    age: int
    paid: int
    early: tuple
    remaining: tuple | None


def tag(address):
    return sha256(address.upper().encode()).hexdigest()


def closed(payload):
    """Return a fully validated +15 prefix without consuming later order details."""
    earliness.boundary(payload)
    _, available = earliness._header(payload)
    require(available in earliness.AGES and available >= 15, "Need a closed +15 prefix")
    prefix = earliness.truncate(payload, 15) if available > 15 else payload
    launch, events, used = earliness._validated(prefix)
    require(used == 15, "Wrong launch clock")
    return prefix, launch, events


def features(launch, events):
    who = launch["request_sender"].upper()
    t0 = launch["activation_utc"]
    contract = launch["account"].upper()
    prior_buys = prior_sales = initial = issuer_sold = late = 0
    spent = collections.Counter()
    count = collections.Counter()
    latest = {}
    sold = set()
    entered = {}
    last_age = 0
    last_lt = -1
    for event in events:
        age = event["event_utc"] - t0
        if age >= 15:
            continue
        actor = event["trader"].upper()
        q = event["quote_nanoton"]
        lt = event["transaction_lt"]
        units = event["jetton_raw"]
        require(
            event["account"].upper() == contract
            and type(q) is int
            and q > 0
            and type(units) is int
            and units > 0
            and type(age) is int
            and last_age <= age
            and last_lt < lt,
            "Invalid first purchase clock or amounts",
        )
        last_age = age
        last_lt = lt
        if event["side"] == "sell":
            if actor == who:
                issuer_sold += q
            else:
                prior_sales += q
                sold.add(actor)
            continue
        require(event["side"] == "buy", "Unknown trade type")
        if actor == who:
            initial += q
            continue
        if actor not in entered:
            require(actor not in sold, "External sale precedes first buy")
            at_fill = (
                1.0,
                age / 15,
                math.log1p(q / TON),
                math.log1p(prior_buys / TON),
                math.log1p(len(entered)),
                prior_sales / (prior_sales + prior_buys)
                if prior_sales + prior_buys
                else 0.0,
                math.log1p(initial / TON),
                math.log1p(q * 1e6 / units),
            )
            entered[actor] = (event["transaction_hash"], age, q, at_fill)
        spent[actor] += q
        count[actor] += 1
        latest[actor] = age
        prior_buys += q
        if age >= 12:
            late += q
    result = []
    for actor, (tx, age, q, early) in entered.items():
        remaining = None
        if actor not in sold:
            remaining = (
                *early,
                math.log1p(spent[actor] / TON),
                math.log1p(count[actor]),
                latest[actor] / 15,
                math.log1p((prior_buys - spent[actor]) / TON),
                math.log1p(len(entered) - 1),
                math.log1p((prior_sales + issuer_sold) / TON),
                math.log1p(issuer_sold / TON),
                math.log1p(late / TON),
            )
        result.append(Purchase(tag(actor), tx, age, q, early, remaining))
    return result


def memory(population, personal):
    """Use a separate population prior for each eligibility rule."""
    n = personal[0]
    prior = [(x + 0.5) / (population[0] + 1) for x in population[1:]]
    p = [(x + 8 * rate) / (n + 8) for x, rate in zip(personal[1:], prior, strict=True)]

    def logit(x):
        return math.log(x) - math.log1p(-x)

    return math.log1p(n), logit(p[1]) - logit(prior[1]), float(n > 0), p[0], p[2]


def probability(features, coef):
    v = math.fsum(x * b for x, b in zip(features, coef, strict=True))
    require(math.isfinite(v) and abs(v) < 700, "Invalid logistic input")
    return 1 / (1 + math.exp(-v))


def predict(head, opening, owner, *, usable):
    by_market = probability(opening, head["market"])
    answer = {"market": by_market, "with_owner": None, "previous_pairs": None}
    if usable:
        counts = head["owners"].get(owner, (0, 0, 0, 0))
        extended = (*opening, *memory(head["population"], counts))
        answer.update(
            with_owner=probability(extended, head["full"]), previous_pairs=counts[0]
        )
    return answer
