from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from itertools import combinations

from .core import END, TON, require

DAY = 86400
TRAIL = DAY * 60
MAX_BUYERS = 24
NETWORK = (
    "issuer_count",
    "issuer_prior_win",
    "issuer_prior_risk",
    "buyer_ever_share",
    "buyer_frequent_share",
    "buyer_issuer_share",
    "buyer_with_issuer",
    "buyer_prior_win",
    "buyer_prior_risk",
    "buyer_prior_count",
    "pair_weight",
    "pair_recurrence",
    "pair_similarity",
    "cohort_crowding",
    "unlinked_flow",
    "outsiders_not_in_pairs",
)


class Memory:
    """Only mature launches are admitted. Pair counts never include a concurrent or test launch."""

    def __init__(self):
        self.items = deque()
        self.pending_cutoff = 0
        self.as_creator = defaultdict(Counter)
        self.as_buyer = defaultdict(Counter)
        self.repeated = Counter()
        self.co = Counter()
        self.totals = Counter()

    def _change(self, row, y, step):
        creator = row["issuer"]
        buyers = sorted(k for k, _ in row["buyers"])
        require(
            len(set(buyers)) == len(buyers) <= MAX_BUYERS and creator not in buyers,
            "Invalid buyer set",
        )
        for p in (
            self.totals,
            self.as_creator[creator],
            *(self.as_buyer[k] for k in buyers),
        ):
            p["n"] += step
            p["win"] += step * y["win"]
            p["loss"] += step * y["loss"]
        for a in buyers:
            self.repeated[creator, a] += step
            if not self.repeated[creator, a]:
                del self.repeated[creator, a]
        for pair in combinations(buyers, 2):
            self.co[pair] += step
            if not self.co[pair]:
                del self.co[pair]

    def advance(self, until, rows):
        require(
            until >= self.pending_cutoff and until % DAY == 0,
            "History must advance by calendar days",
        )
        self.pending_cutoff = until
        while self.items and self.items[0][0]["t0"] < until - TRAIL:
            x, y = self.items.popleft()
            self._change(x, y, -1)
        for x, y in rows:
            require(
                x["t0"] == y["t0"]
                and x["period"] == y["period"]
                and y["eligible"]
                and until - TRAIL <= x["t0"]
                and x["t0"] + END <= until
                and y["win"] in (0, 1)
                and y["loss"] in (0, 1)
                and (not self.items or x["t0"] >= self.items[-1][0]["t0"]),
                "Immature or unordered history",
            )
            self._change(x, y, 1)
            self.items.append((x, y))
        require(self.totals["n"] == len(self.items), "Broken rolling counts")

    def design(self, x):
        require(x["t0"] >= self.pending_cutoff > 0, "Future participant information")
        issuer = x["issuer"]
        creator = self.as_creator.get(issuer, Counter())
        basket = dict(x["buyers"])
        buyers = sorted(basket)
        require(
            len(basket) == len(x["buyers"]) <= MAX_BUYERS
            and issuer not in basket
            and 0 <= sum(basket.values()) <= x["turnover"]
            and all(v >= 0 for v in basket.values()),
            "Invalid turnover",
        )
        mass = max(1, sum(basket.values()))
        history = {k: self.as_buyer.get(k, Counter()) for k in buyers}

        def share(test):
            return sum(basket[a] for a in buyers if test(a)) / mass

        def prior(person, label):
            # A common base rate computed from the same frozen history. Use neutral zero for an unseen role.
            baseline = (self.totals[label] + (1 if label == "win" else 3)) / (
                self.totals["n"] + 20
            )
            return (person[label] - person["n"] * baseline) / (person["n"] + 8)

        prior_win = (
            math.fsum(basket[k] * prior(history[k], "win") for k in buyers) / mass
        )
        prior_risk = (
            math.fsum(basket[k] * prior(history[k], "loss") for k in buyers) / mass
        )
        frequency = (
            math.fsum(basket[k] * math.log1p(history[k]["n"]) for k in buyers) / mass
        )
        weight = seen = recurring = 0
        confidence = []
        linked = set()
        for a, b in combinations(buyers, 2):
            w = basket[a] * basket[b]
            weight += w
            count = self.co[a, b]
            seen += w * int(count > 0)
            similarity = count / math.sqrt(max(1, history[a]["n"] * history[b]["n"]))
            confidence.append(w * similarity)
            if count >= 2:
                recurring += w
                linked.update((a, b))
        out = (
            creator["n"],
            prior(creator, "win"),
            prior(creator, "loss"),
            share(lambda a: history[a]["n"] > 0),
            share(lambda a: history[a]["n"] >= 10),
            share(lambda a: self.as_creator.get(a, Counter())["n"] > 0),
            share(lambda a: self.repeated[issuer, a] > 0),
            prior_win,
            prior_risk,
            frequency,
            seen / max(weight, 1),
            recurring / max(weight, 1),
            math.fsum(confidence) / max(weight, 1),
            share(linked.__contains__),
            sum(basket[k] for k in buyers if k not in linked) / TON,
            len(buyers) - len(linked),
        )
        require(all(math.isfinite(a) for a in out), "Invalid memory features")
        return dict(zip(NETWORK, out, strict=True))
