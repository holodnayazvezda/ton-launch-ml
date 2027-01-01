"""Comparable time-ordered accuracy and concentration tests. One clock and one vote per launch."""

from __future__ import annotations

import itertools
from collections import Counter
from functools import cached_property

import numpy as np
from scipy.special import expit

from tonml.core import iso, require, utc

from . import market as m


def average_precision(y, p):
    y = np.asarray(y, bool)
    p = np.asarray(p)
    require(
        p.shape == y.shape and p.ndim == 1 and np.isfinite(p).all(), "Ranking inputs"
    )
    if not y.any():
        return None
    order = np.argsort(-p, kind="stable")
    q = p[order]
    stop = np.r_[np.flatnonzero(q[:-1] != q[1:]), len(q) - 1]
    count = np.cumsum(y[order])[stop]
    return float(np.diff(np.r_[0, count]) @ (count / (stop + 1)) / count[-1])


def apply_offset(p, delta):
    q = expit(np.log(p) - np.log1p(-p) + delta)
    return np.where(delta == 0, p, q)


def seven(v, **offsets):
    """Vectorized version of heads.revised for chronological forecasts."""
    original = v[:, 5] + v[:, 6]
    gain = apply_offset(original, offsets.get("gain", 0.0))
    gain = np.minimum(gain, 1.0 - v[:, 1] - 1e-12)
    other = 1.0 - v[:, 1] - gain
    miss = other * apply_offset(
        v[:, 0] / (v[:, 0] + v[:, 2:5].sum(1)), offsets.get("miss", 0.0)
    )
    small = (other - miss) * apply_offset(
        v[:, 4] / v[:, 2:5].sum(1), offsets.get("small", 0.0)
    )
    bad = (other - miss - small) * apply_offset(
        v[:, 2] / (v[:, 2] + v[:, 3]), offsets.get("down", 0.0)
    )
    resilient = v[:, 6] * (gain / original)
    if "gain" not in offsets and "miss" not in offsets:
        miss = v[:, 0]
        if "small" not in offsets:
            small = v[:, 4]
    q = np.column_stack(
        [
            miss,
            v[:, 1],
            bad,
            other - miss - small - bad,
            small,
            gain - resilient,
            resilient,
        ]
    )
    if "gain" not in offsets:
        q[:, 5:] = v[:, 5:]
    require(
        (q > 0).all() and np.isfinite(q).all() and abs(q.sum(1) - 1).max() < 1e-12,
        "Conservation of mass",
    )
    return q


def cross_entropy(p, y):
    require(((p > 0) & (p < 1)).all(), "Unbounded probability")
    return -np.log(np.where(y, p, 1.0 - p))


def calibration(p, y, edges):
    rows = []
    for a, b in itertools.pairwise(edges):
        subset = (a <= p) & (p < b if b < 1.0 else p <= b)
        if subset.any():
            rows.append(
                {
                    "min": a,
                    "max": b,
                    "n": int(subset.sum()),
                    "expected": float(p[subset].mean()),
                    "observed": float(y[subset].mean()),
                    "hits": int(y[subset].sum()),
                }
            )
    require(sum(r["n"] for r in rows) == len(p), "Missed calibration bin")
    return rows


class Audit:
    def __init__(self, ds, seed=31122026, draws=4000):
        self.ds = ds
        self.seed = seed
        self.draws = draws
        self.idx = ds.active
        self.t = ds.moment[self.idx]
        self.owner = ds.issuer[self.idx]
        self.week = self.t // (7 * m.DAY)
        self.N = len(ds.moment)
        self.n = len(self.idx)
        self.dec = self.t >= utc("2026-12-01")
        self.months = np.array([iso(int(t))[:7] for t in self.t])
        self.size = np.bincount(ds.launch, minlength=self.N)
        self.map = np.full((self.N, 4), -1, dtype=int)
        self.map[ds.launch, ds.stake] = np.arange(len(ds.y))

    def grid(self, values, fill=0.0):
        q = np.full(self.map.shape, fill, dtype=float)
        q[self.ds.launch, self.ds.stake] = values
        return q

    def by_launch(self, values):
        n = np.bincount(self.ds.launch, weights=values, minlength=self.N)
        return n[self.idx] / self.size[self.idx]

    def intervals(self, diff):
        output = {}
        for label, tags in (("week", self.week), ("issuer", self.owner)):
            keys, idx, n = np.unique(tags, return_inverse=True, return_counts=True)
            total = np.bincount(idx, weights=diff)
            rng = np.random.default_rng(self.seed)
            draws = []
            for _ in range(self.draws // 100):
                bag = rng.integers(len(keys), size=(100, len(keys)))
                draws.extend(total[bag].sum(1) / n[bag].sum(1))
            output[label] = np.quantile(draws, [0.025, 0.975]).tolist()
        return output

    def compare(self, values, reference, secondary=None, baseline=None):
        d = self.by_launch(values - reference)
        counts = np.bincount(self.owner, weights=d)
        owners = np.unique(self.owner)
        best = owners[np.argsort(counts[owners], kind="stable")[:10]]
        groups = {
            "all": np.ones(self.n, bool),
            "december": self.dec,
            "drop10": ~np.isin(self.owner, best),
            "omit_august": self.months != "2026-08",
        }
        sections = {}
        for name, mask in groups.items():
            sections[name] = {
                "n": int(mask.sum()),
                "delta": float(d[mask].mean()),
                "mean": float(self.by_launch(values)[mask].mean()),
                "old": float(self.by_launch(reference)[mask].mean()),
            }
            if secondary is not None:
                sections[name].update(
                    delta_second=float(
                        self.by_launch(secondary - baseline)[mask].mean()
                    ),
                    mean_second=float(self.by_launch(secondary)[mask].mean()),
                    old_second=float(self.by_launch(baseline)[mask].mean()),
                )
        bounds = self.intervals(d)
        passed = all(
            sections[k]["delta"] < 0 and sections[k].get("delta_second", -1) < 0
            for k in ("all", "drop10", "december")
        ) and all(v[1] < 0 for v in bounds.values())
        return {
            "groups": sections,
            "ci95": bounds,
            "passed": passed,
            "monthly_delta": {
                k: float(d[self.months == k].mean()) for k in sorted(set(self.months))
            },
        }

    def threshold(self, quality):
        """Expanding upper centile from observations whose outcomes would already be available."""
        t = self.ds.moment
        cut = self.ds.cutoff
        active = self.size > 0
        rules = np.full(self.N, np.inf)
        for stamp in np.unique(cut):
            prev = active & (t + m.READY <= stamp)
            n = int(prev.sum())
            if n >= 500:
                q = quality[prev]
                at = n - (n + 99) // 100
                rules[(cut == stamp) & active] = np.partition(q, at)[at]
        return rules

    def rankings(self, p, *, cash=False):
        matrix = self.grid(p, -np.inf)
        # Missing stakes give zero in the legacy mean. Negative cash is ranked by the best open stake.
        quality = matrix.max(1) if cash else self.grid(p).sum(1) / 4
        choice = matrix.argmax(1)
        chosen = self.map[np.arange(self.N), choice]
        top = sorted(self.idx, key=lambda i: (-quality[i], self.ds.key[i]))[
            : (self.n + 99) // 100
        ]
        historic = self.threshold(quality)
        lag = np.flatnonzero(np.isfinite(historic) & (quality >= historic))
        eligible = np.flatnonzero(np.isfinite(historic))
        return quality, chosen, np.asarray(top), lag, eligible

    def picks(self, chosen, ix):
        k = chosen[ix]
        require(np.all(k >= 0), "Closed profile in shortlist")
        y = self.ds.y[k]
        pnl = self.ds.pnl[k]
        issuers = self.ds.issuer[ix]
        goods = Counter(issuers[y >= 5])
        return {
            "n": len(ix),
            "unique_issuers": len(np.unique(issuers)),
            "gain": int(sum(y >= 5)),
            "robust": int(sum(y == 6)),
            "bad": int(sum(y == 2)),
            "unknown_ordinary": int(sum(self.ds.status[k] == 1)),
            "positive_cash": int(sum(pnl > 0)),
            "avg_capped_roi": float(self.ds.target[k].mean()) if len(ix) else None,
            "precision": float((y >= 5).mean()) if len(ix) else None,
            "hits_from_top2_issuers": int(sum(n for _, n in goods.most_common(2))),
        }

    def gain(self, p):
        y = self.ds.y >= 5
        ap = np.mean(
            [
                average_precision(y[self.ds.stake == j], p[self.ds.stake == j])
                for j in range(4)
            ]
        )
        ll = cross_entropy(p, y)
        br = (p - y) ** 2
        _, choice, top, lag, seen = self.rankings(p)
        pc = choice[self.idx]
        return {
            "ap": float(ap),
            "calendar_nll": float(ll.sum() / (4 * self.N)),
            "calendar_brier": float(br.sum() / (4 * self.N)),
            "active_nll": float(self.by_launch(ll).mean()),
            "active_brier": float(self.by_launch(br).mean()),
            "top": self.picks(choice, top),
            "lagged": self.picks(choice, lag),
            "eligible": len(seen),
            "calibration": calibration(
                p[pc], y[pc], [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
            ),
        }

    @cached_property
    def old_gain(self):
        result = self.gain(self.ds.v[:, 5:].sum(1))
        require(
            abs(result["ap"] - 0.24740204806609775) < 1e-10
            and result["top"]["gain"] == 28
            and result["lagged"]["gain"] == 52
            and result["lagged"]["n"] == 174,
            "Base ranking did not reproduce",
        )
        return result

    def check_gain(self, p):
        y = self.ds.y >= 5
        ref = self.ds.v[:, 5:].sum(1)
        baseline = self.old_gain
        result = self.gain(p)
        check = self.compare(
            cross_entropy(p, y), cross_entropy(ref, y), (p - y) ** 2, (ref - y) ** 2
        )
        passed = (
            check["passed"]
            and result["ap"] > baseline["ap"]
            and result["calendar_nll"] < baseline["calendar_nll"]
            and result["calendar_brier"] < baseline["calendar_brier"]
            and result["top"]["gain"] >= baseline["top"]["gain"]
            and result["lagged"]["precision"] >= baseline["lagged"]["precision"]
        )
        return {**result, "compare": check, "passed": bool(passed)}

    def risk(self, q):
        y = self.ds.y
        n = np.arange(len(y))
        v = self.ds.v
        loss = -np.log(q[n, y])
        severe = (q[:, 2] - (y == 2)) ** 2
        check = self.compare(loss, -np.log(v[n, y]), severe, (v[:, 2] - (y == 2)) ** 2)
        per_amount = {}
        for j, k in enumerate(m.KEYS):
            mask = self.ds.stake == j
            per_amount[k] = {
                "n": int(mask.sum()),
                "brier": float(severe[mask].mean()),
                "expected": float(q[mask, 2].mean()),
                "observed": float((y[mask] == 2).mean()),
            }
        return {
            "seven_nll": float(self.by_launch(loss).mean()),
            "severe_brier": float(self.by_launch(severe).mean()),
            "miss_brier": float(self.by_launch((q[:, 0] - (y == 0)) ** 2).mean()),
            "seven_brier": float(
                self.by_launch(np.sum((q - np.eye(7)[y]) ** 2, axis=1)).mean()
            ),
            "severe_ap": average_precision(y == 2, q[:, 2]),
            "compare": check,
            "by_size": per_amount,
            "passed": check["passed"],
        }

    def cash(self, q, base):
        y = self.ds.target
        pred = (q - y) ** 2
        error = abs(q - y)
        check = self.compare(pred, (base - y) ** 2)
        g, choice, top, lag, seen = self.rankings(q, cash=True)
        positives = seen[g[seen] > 0]
        return {
            "mse": float(self.by_launch(pred).mean()),
            "mae": float(self.by_launch(error).mean()),
            "bias": float(self.by_launch(q - y).mean()),
            "n_positive": len(positives),
            "by_size": {
                k: {
                    "mse": float(pred[self.ds.stake == j].mean()),
                    "baseline": float(((base - y) ** 2)[self.ds.stake == j].mean()),
                }
                for j, k in enumerate(m.KEYS)
            },
            "top": self.picks(choice, top),
            "lagged": self.picks(choice, lag),
            "higher_than_zero": self.picks(choice, positives),
            "compare": check,
            "passed": check["passed"],
        }

    def positive(self, p, base):
        y = self.ds.pnl > 0
        ll = cross_entropy(p, y)
        br = (p - y) ** 2
        check = self.compare(ll, cross_entropy(base, y), br, (base - y) ** 2)
        return {
            "log_loss": float(self.by_launch(ll).mean()),
            "brier": float(self.by_launch(br).mean()),
            "ap": average_precision(y, p),
            "compare": check,
            "passed": check["passed"],
        }
