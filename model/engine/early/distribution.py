"""Ordinary net payout distribution at the original 15-second decision time.

Each atom is a training result in integer nTON. A fee-specific group borrows
12 pseudo-observations from the pooled group with the same nominal result.
Actual mass comes from predicted nominal probabilities only. Refusal and
write-off frequencies belong to the ordinary replay, never to the other law.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict

from model.engine.common.artifacts import require
from model.engine.late import probabilities as partition

COST = 16_967_256
MISS = 388_735
STRENGTH = 12
PLAN = "0a648d25ace12c8bf39b19aa3b68d2acf09f00d37f59eff57eb59c6f59d9a63a"


def band(value, amount):
    return 0 if 5 * value <= -amount else (2 if value > 0 else 1)


def masses(risk, profit):
    require(
        all(math.isfinite(x) and 0 <= x <= 1 for x in (risk, profit)), "Economic mass"
    )
    if risk + profit > 1:
        risk = (1 + risk - profit) / 2
        return risk, 0.0, 1.0 - risk
    return risk, max(0.0, 1.0 - (risk + profit)), profit


class Block:
    __slots__ = ("amounts", "mean_nt", "n", "refused", "unknown")

    def __init__(self, items):
        self.n = len(items)
        self.amounts = sorted(a for a, s in items)
        self.mean_nt = sum(self.amounts) / self.n
        self.unknown = sum(s == 1 for a, s in items) / self.n
        self.refused = sum(s == 0 for a, s in items) / self.n


class Table:
    def __init__(self, size, examples):
        require(size in partition.SIZES, "Invalid stake")
        self.size = size
        self.total = len(examples)
        bucket = defaultdict(list)
        counts = defaultdict(int)
        for fee, klass, net, flag in examples:
            require(
                type(net) is int
                and -size - COST <= net <= size
                and 0 <= fee
                and klass in range(7)
                and (
                    flag == 2
                    or (flag == 0 and net == -MISS)
                    or (flag == 1 and net == -size - COST)
                ),
                "Payout support",
            )
            b = band(net, size)
            for k in (None, fee):
                counts[k, klass] += 1
                bucket[k, klass, b].append((net, flag))
        self.pool = tuple(counts[None, i] for i in range(7))
        require(min(self.pool) > 0, "Unsupported nominal class")
        self.exact = dict(counts)
        self.blocks = {k: Block(c) for k, c in bucket.items()}

    def distribution(self, fee, law, risk, profit):
        require(
            type(fee) is int
            and fee >= 0
            and len(law) == 7
            and min(law) > 0
            and abs(math.fsum(law) - 1) < 1e-10,
            "Nominal law",
        )
        parts = [[], [], []]
        for c, p in enumerate(law):
            denominator = self.exact.get((fee, c), 0) + STRENGTH
            for b in range(3):
                for f, prior in ((None, STRENGTH / self.pool[c]), (fee, 1.0)):
                    group = self.blocks.get((f, c, b))
                    if group is not None:
                        parts[b].append((group, p * prior * group.n / denominator))
        result = []
        for piece, mass in zip(parts, masses(risk, profit), strict=True):
            require(bool(piece), "Missing economic band")
            norm = math.fsum(p for _, p in piece)
            require(norm > 0, "Unestimable economic band")
            result.append(tuple((k, p * (mass / norm)) for k, p in piece))
        return Distribution(
            self.size,
            result,
            self.total,
            sum(self.exact.get((fee, i), 0) for i in range(7)),
        )

    def forecast(self, fee, law, risk, profit, target_bps):
        x = self.distribution(fee, law, risk, profit).describe(target_bps)
        edge = self.size * target_bps // 10000

        def support(f):
            return sum(
                b.n - bisect_left(b.amounts, edge)
                for (other, _, _), b in self.blocks.items()
                if f == other
            )

        x["training_hits"] = support(None)
        x["same_fee_hits"] = support(fee)
        return x


class Distribution:
    def __init__(self, size, parts, total, own):
        self.size = size
        self.parts = parts
        self.blocks = tuple(pair for piece in parts for pair in piece)
        self.prob = tuple(math.fsum(w for _, w in part) for part in parts)
        self.total = total
        self.own = own
        require(
            min(self.prob) >= 0 and abs(math.fsum(self.prob) - 1) < 1e-12, "Payout mass"
        )
        self.mean = math.fsum(b.mean_nt * w for b, w in self.blocks) / size
        self.unknown = math.fsum(b.unknown * w for b, w in self.blocks)
        self.miss = math.fsum(b.refused * w for b, w in self.blocks)

    def above(self, target_nt):
        require(type(target_nt) is int, "Use integer nTON")

        def tail(items):
            return len(items) - bisect_left(items, target_nt)

        probability = math.fsum(w * (tail(b.amounts) / b.n) for b, w in self.blocks)
        return min(1.0, max(0.0, probability))

    def quantile(self, q):
        require(0 < q < 1, "Quantile level")
        before = 0.0
        for band_index, prob in enumerate(self.prob):
            if (before + prob >= q or band_index == 2) and prob > 0:
                piece = self.parts[band_index]
                lo = min(b.amounts[0] for b, w in piece) - 1
                hi = max(b.amounts[-1] for b, w in piece)
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    f = before + math.fsum(
                        w * (bisect_right(b.amounts, mid) / b.n) for b, w in piece
                    )
                    if f >= q:
                        hi = mid
                    else:
                        lo = mid
                return hi
            before += prob
        raise ValueError("Invalid CDF")

    def describe(self, target_bps):
        require(type(target_bps) is int and -10000 <= target_bps <= 10000, "Net target")
        threshold = target_bps * self.size // 10000
        q = [self.quantile(x) for x in (0.1, 0.5, 0.9)]
        p = self.above(threshold)
        require(
            q[0] <= q[1] <= q[2]
            and self.unknown <= self.prob[0] + 1e-12
            and self.miss <= self.prob[1] + 1e-12,
            "Invalid quantile or event",
        )
        return {
            "stake_nanoton": self.size,
            "mean_capped_roi": self.mean,
            "p_loss20": self.prob[0],
            "p_nonpositive_above_loss20": self.prob[1],
            "p_positive": self.prob[2],
            "p_writeoff": self.unknown,
            "p_ordinary_miss": self.miss,
            "net_target_bps": target_bps,
            "p_reach_net": p,
            "p_net20": self.above(self.size // 5),
            "quantiles_nanoton": q,
            "history_n": self.total,
            "same_fee_n": self.own,
            "execution_allowed": False,
            "used_in_policy": False,
        }
