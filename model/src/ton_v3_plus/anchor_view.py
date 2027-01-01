"""Pure-Python depth conditional payout curves with unchanged six masses and mean.

Smaller shifts remove the same absolute probability from every available cell,
up to that cell's mass. No change to a fixed refusal or a full write-off.
"""

from __future__ import annotations

import gzip
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from itertools import accumulate
from operator import mul

from ton_v2 import release
from tonml.core import read, require

from . import cash_curve, cash_data, partition, support_bound
from .sources import HOME

OUT = HOME / "anchor15"
PIN = "174072a695f5f6004a536d3101295961e50b5936bf9e108ed23173751c92be64"
DATA = "357ce138fea5ae395ac6f9d5212a331a57fa4381e66ad64c0cb0fdc46ae1daed"
RESULT = "31613ba8e73f39b98c7dee9c2db7a1da3153f4cc6c5aab7b7b0566af3dbf4fef"
EDGES = (0, 1, 5, 10, 20, 40, 80)


def bucket(state):
    beta, raised = state[1], state[6]
    require(
        type(beta) is int and beta > 0 and type(raised) is int and raised >= 0,
        "Depth inputs",
    )
    den = (beta + raised) ** 2
    return sum(100 * (den - beta * beta) > v * den for v in EDGES)


class Column:
    """CDF prefix masses and partial integrals of the quantile function."""

    __slots__ = ("adjust", "mass", "partial", "q", "raw", "total", "x")

    def __init__(self, x, indices, weights, mass):
        require(bool(x) and mass >= -1.0e-12, "Empty or negative support")
        self.x = x
        vals = list(map(weights.__getitem__, indices))
        self.q = list(accumulate(vals))
        self.partial = list(accumulate(map(mul, x, vals)))
        self.raw = self.q[-1]
        self.mass = max(0.0, mass)
        require(self.raw > 0, "Missing funding")
        self.adjust = self.mass / self.raw
        self.total = self.partial[-1] * self.adjust

    def cdf(self, amount, shift):
        if amount >= self.x[-1]:
            return self.mass
        k = bisect_right(self.x, amount)
        if k == 0 or self.mass == 0:
            return 0.0
        return min(self.mass, max(0.0, self.q[k - 1] * self.adjust - shift))

    def integral(self, amount):
        """Integrate the lowest 'amount' of mass, returning the marginal atom."""
        if amount <= 0:
            return 0.0, self.x[0]
        if amount >= self.mass:
            return self.total, self.x[-1]
        rank = amount / self.adjust
        k = min(len(self.x) - 1, bisect_left(self.q, rank))
        v = self.x[k]
        area = (self.partial[k] - (self.q[k] - rank) * v) * self.adjust
        return area, v

    def capacity(self, up):
        return max(
            0.0,
            self.mass * self.x[-1] - self.total
            if up
            else self.total - self.mass * self.x[0],
        )

    def cost(self, up, shift):
        if shift >= self.mass:
            return self.capacity(up), 0
        if up:
            area, v = self.integral(shift)
            return shift * self.x[-1] - area, self.x[-1] - v
        area, v = self.integral(self.mass - shift)
        return self.total - area - shift * self.x[0], v - self.x[0]


def solve(columns, difference):
    """Piecewise linear mean equation. The shared shift changes sign with the mean."""
    up = difference >= 0
    direction = 1 if up else -1
    limit = math.fsum(b.capacity(up) for b in columns)
    target = abs(difference)
    require(target <= limit + 1.0e-4, "Base mean outside support")
    if target <= 1.0e-5:
        return 0.0
    if limit - target <= 1.0e-5:
        return direction * max(b.mass for b in columns)
    v = 0.0
    for _ in range(80):
        pairs = [b.cost(up, v) for b in columns]
        residual = target - math.fsum(a for a, _ in pairs)
        if abs(residual) < 1.0e-5:
            return direction * v
        slope = sum(b for _, b in pairs)
        require(slope > 0, "Inconsistent return mass")
        v += residual / slope
    raise ValueError("Mean did not converge")


class Table:
    def __init__(self, stake, rows, labels):
        self.stake = stake
        self.by_event = Counter()
        self.by_pair = Counter()
        self.by_depth = Counter()
        self.groups = {}
        blocks = [[] for _ in range(4)]
        for (fee, e, x, flag), b in zip(rows, labels, strict=True):
            require(
                type(b) is int and 0 <= b <= 7 and flag in (0, 1, 2), "Depth encoding"
            )
            self.by_event[e] += 1
            self.by_pair[(e, fee)] += 1
            self.by_depth[(e, fee, b)] += 1
            if flag != 2:
                continue
            j = 0 if 5 * x <= -stake else 1 if x <= 0 else 2 if 5 * x < stake else 3
            k = self.groups.setdefault((e, fee, b), len(self.groups))
            blocks[j].append((x, k))
        self.blocks = [tuple(zip(*sorted(block), strict=True)) for block in blocks]
        require(
            all(len(t) == 2 and len(t[0]) > 0 for t in self.blocks),
            "Empty cash category",
        )
        self.low = -stake - cash_curve.COST

    def build(self, fee, depth, law, base):
        require(
            type(fee) is int
            and fee >= 0
            and 0 <= depth <= 7
            and len(law) == 7
            and abs(math.fsum(law) - 1) < 1.0e-10
            and min(law) > 0
            and base["stake_nanoton"] == self.stake,
            "Forecast mismatch",
        )
        masses = [
            base["p_loss20"] - base["p_writeoff"],
            base["p_nonpositive_above_loss20"] - base["p_ordinary_miss"],
            base["p_positive"] - base["p_net20"],
            base["p_net20"],
        ]
        strength = cash_curve.STRENGTH
        weights = []
        for e, actual, b in self.groups:
            prior = ((fee == actual) + strength / self.by_event[e]) / (
                self.by_pair[e, fee] + strength
            )
            updated = ((fee == actual and depth == b) + strength * prior) / (
                self.by_depth[e, fee, depth] + strength
            )
            weights.append(updated * law[e])
        return [
            Column(x, indices, weights, mass)
            for (x, indices), mass in zip(self.blocks, masses, strict=True)
        ]

    def summary(self, fee, depth, law, base):
        cols = self.build(fee, depth, law, base)
        unknown, miss = base["p_writeoff"], base["p_ordinary_miss"]
        origin = math.fsum(
            [unknown * self.low, -miss * cash_curve.MISS, *(b.total for b in cols)]
        )
        change = base["mean_capped_roi"] * self.stake - origin
        shift = solve(cols, change)

        def cdf(nt):
            if nt < self.low:
                return 0.0
            other = math.fsum(c.cdf(nt, shift) for c in cols)
            return min(1.0, unknown + (miss if nt >= -cash_curve.MISS else 0.0) + other)

        def quantile(p):
            lo, hi = self.low - 1, self.stake
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if cdf(mid) >= p:
                    hi = mid
                else:
                    lo = mid
            return hi

        goal = base["net_target_bps"] * self.stake // 10000
        q = [quantile(k) for k in (0.10, 0.50, 0.90)]
        require(
            abs(cdf(-self.stake // 5) - base["p_loss20"]) < 1.0e-11
            and abs(1.0 - cdf(self.stake // 5 - 1) - base["p_net20"]) < 1.0e-11
            and abs(1.0 - cdf(0) - base["p_positive"]) < 1.0e-11,
            "Bands changed",
        )
        chance = 1.0 - cdf(goal - 1)
        if base["net_target_bps"] == 2000:
            chance = base["p_net20"]
        return {
            "quantiles_nanoton": q,
            "p_reach_net": chance,
            "shift": shift,
            "bucket": depth,
            "fee_bucket_n": sum(self.by_depth[e, fee, depth] for e in range(7)),
            "execution_allowed": False,
            "used_in_policy": False,
        }


def load():
    raw = (OUT / "depth.json.gz").read_bytes()
    require(sha256(raw).hexdigest() == DATA, "Changed depth archive")
    evidence = json.loads(gzip.decompress(raw))
    plan = read(OUT / "fit.json", PIN)
    require(
        evidence["model"] == PIN
        and evidence["law"] == cash_data.PIN
        and not evidence["promotion"]
        and not plan["execution_allowed"]
        and plan["time_ns"] == evidence["time_ns"],
        "Changed model",
    )
    _, atoms = cash_data.model()
    tables = {
        str(s): Table(s, atoms[str(s)], evidence["buckets"][str(s)])
        for s in partition.SIZES
    }
    return tables, plan["time_ns"]


def attach(bundle, row, prefix):
    cash = row.get("cash15")
    if not cash:
        return
    tables, ns = bundle
    cash["depth_method"] = PIN
    cash["depth_precedes_launch"] = ns < row["t0"] * 10**9
    for v in cash["by_nanoton"].values():
        if v:
            v["depth"] = None
    if not prefix:
        return
    try:
        state = support_bound.snapshot(prefix)
    except (ValueError, TypeError, KeyError):
        return
    if state is None:
        return
    b = bucket(state)
    require(state[4] == cash["fee_bps"], "Different fee")
    for k, item in cash["by_nanoton"].items():
        if item:
            law = [row["profiles"][k]["events"][e] for e in release.core.EVENTS]
            item["depth"] = tables[k].summary(state[4], b, law, item)


def report():
    r = read(OUT / "report.json", RESULT)
    require(
        r["model"] == PIN and not (r["promotion"] or r["execution_allowed"]),
        "Depth report",
    )
    return r
