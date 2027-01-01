"""Portable replay of chronological out-of-fold estimates, separate from new predictions."""

from __future__ import annotations

import gzip
import json
import math
from bisect import insort
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from statistics import fmean

from ton_final_core import EVENTS, KEYS, OUT
from tonml.core import iso, require

TAPE = OUT / "validation/oof.jsonl.gz"
PIN = "cf9433b7359fd8e5b2f3256c8f4463e8f4ee36701e74a505873d5be2e5ddc0c2"


@dataclass(frozen=True, slots=True)
class Row:
    t0: int
    key: str
    author: int
    cells: list

    def scores(self, robust=False):
        return [0.0 if c is None else c[2][6] if robust else c[1] for c in self.cells]

    def quality(self, robust=False):
        # Same order and inclusion of blocked zeros as the recorded baseline.
        return sum(self.scores(robust)) / 4

    def choice(self, robust=False):
        p = self.scores(robust)
        return p.index(max(p))

    @property
    def cut(self):
        return ((self.t0 - 60) // 86400 - 1) * 86400


def tape():
    raw = TAPE.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "Изменён архив контрольных прогнозов")
    rows = [Row(*json.loads(x)) for x in gzip.decompress(raw).splitlines()]
    require(
        len({r.key for r in rows}) == len(rows) == 9888
        and all(len(r.cells) == 4 for r in rows)
        and [r.t0 for r in rows] == sorted(r.t0 for r in rows)
        and sum(bool(any(r.cells)) for r in rows) == 7735
        and sum(c is not None for r in rows for c in r.cells) == 30937,
        "Нарушен порядок или состав контрольного архива",
    )
    return rows


def average_precision(observations):
    """Integrate the staircase precision-recall curve at distinct scores."""
    hits = total = 0
    parts = []
    ordered = sorted(observations, key=lambda z: -z[0])
    for _, g in groupby(ordered, lambda z: z[0]):
        before = hits
        for _, target in g:
            hits += target
            total += 1
        parts.append((hits - before) * hits / total)
    return math.fsum(parts) / hits if hits else None


def binary(observations):
    require(
        observations
        and all(0 <= p <= 1 and 0 < (p if y else 1 - p) for p, y in observations),
        "Impossible historical event",
    )
    return {
        "n": len(observations),
        "hits": sum(y for p, y in observations),
        "expected": math.fsum(p for p, y in observations),
        "ap": average_precision(observations),
        "log_loss": fmean(-math.log(p if y else 1 - p) for p, y in observations),
        "brier": fmean((p - y) ** 2 for p, y in observations),
    }


def amount(rows, j, robust=False):
    values = []
    for r in rows:
        c = r.cells[j]
        if c is None:
            values.append((0.0, 0))
        elif robust:
            values.append((c[2][6], int(c[0] == 6)))
        else:
            values.append((c[1], int(c[0] >= 5)))
    return {**binary(values), "eligible": sum(r.cells[j] is not None for r in rows)}


def ranking(rows, robust=False):
    return sorted(
        (r for r in rows if any(r.cells)), key=lambda r: (-r.quality(robust), r.key)
    )


def selected(rows, robust=False):
    owners = Counter(r.author for r in rows)
    cells = [r.cells[r.choice(robust)] for r in rows]
    require(all(c is not None for c in cells), "Blocked selection")
    counts = Counter(c[0] for c in cells)
    return {
        "n": len(cells),
        "authors": len(owners),
        "largest_author": max(owners.values(), default=0),
        "events": {name: counts[i] for i, name in enumerate(EVENTS)},
        "gain": sum(c[0] >= 5 for c in cells),
        "expected_gain": math.fsum(c[1] for c in cells),
        "robust": counts[6],
        "expected_robust": math.fsum(c[2][6] for c in cells),
        "extra_001_gain": sum(c[3] for c in cells),
        "extra_001_robust": sum(c[4] for c in cells),
        "ordinary_gain": sum(c[5] for c in cells),
        "positive_below_20": counts[4],
        "severe": counts[2],
        "missed": counts[0],
        "unknown": counts[1],
    }


def historical_top(rows, robust=False):
    pool = ranking(rows, robust)
    size = (len(pool) + 99) // 100
    return {
        **selected(pool[:size], robust),
        "eligible": len(pool),
        "cut": pool[size - 1].quality(robust) if size else None,
    }


def lagged(rows, robust=False):
    """Return cutoffs for each launch, with no access to forecasts from future ranks.

    Neither the threshold nor eligibility uses the values of the historical labels.
    A burn-in remains even for a date-filtered report. Always call on the full tape.
    """
    history = []
    answer = {}
    i = 0
    for r in rows:
        while i < len(rows) and rows[i].t0 + 1025 <= r.cut:
            if any(rows[i].cells):
                insort(history, rows[i].quality(robust))
            i += 1
        if len(history) >= 500 and any(r.cells):
            cutoff = history[-((len(history) + 99) // 100)]
            answer[r.key] = (len(history), cutoff, r.quality(robust) >= cutoff)
    return answer


def recent_top(rows, cuts, robust=False):
    usable = [r for r in rows if r.key in cuts]
    chosen = [r for r in usable if cuts[r.key][2]]
    return {
        **selected(chosen, robust),
        "eligible_with_history": len(usable),
        "eligible_before_history": sum(any(r.cells) for r in rows) - len(usable),
    }


def seven(active):
    if not active:
        return None
    stats = []
    for r in active:
        observed = [c for c in r.cells if c is not None]
        loss = fmean(-math.log(c[2][c[0]]) for c in observed)
        brier = fmean(
            math.fsum((p - int(i == c[0])) ** 2 for i, p in enumerate(c[2]))
            for c in observed
        )
        stats.append((loss, brier))
    return {"log_loss": fmean(s[0] for s in stats), "brier": fmean(s[1] for s in stats)}


def report(all_rows, start=None, stop=None):
    rows = [
        r
        for r in all_rows
        if (start is None or r.t0 >= start) and (stop is None or r.t0 < stop)
    ]
    require(rows, "В этом периоде нет исторических прогнозов")
    active = [r for r in rows if any(r.cells)]
    tail = {}
    results = {}
    for robust in (False, True):
        method = "robust" if robust else "gain"
        by_size = {name: amount(rows, i, robust) for i, name in enumerate(KEYS)}
        results[method] = {
            "per_size": by_size,
            "mean_ap": fmean(d["ap"] for d in by_size.values())
            if all(d["ap"] is not None for d in by_size.values())
            else None,
            "log_loss": fmean(d["log_loss"] for d in by_size.values()),
            "brier": fmean(d["brier"] for d in by_size.values()),
            "top_one_percent": historical_top(rows, robust),
            "lagged_top": recent_top(rows, lagged(all_rows, robust), robust),
        }
        tail[method] = sum(
            any(c and (c[0] == 6 if robust else c[0] >= 5) for c in r.cells)
            for r in rows
        )
    return {
        "schema": "ton-final-oof-v1",
        "tape": PIN,
        "retrospective": True,
        "execution_allowed": False,
        "source": "historical_development",
        "first": iso(rows[0].t0),
        "last": iso(rows[-1].t0),
        "calendar": len(rows),
        "active": len(active),
        "eligible_profiles": sum(bool(c) for r in rows for c in r.cells),
        "launches_with_success": tail,
        "seven": seven(active),
        **results,
    }


def extract(rows, start=None, stop=None):
    """Historical output with separate predictions and outcomes, in chronological order."""
    cuts = lagged(rows)
    for r in rows:
        if (start is not None and r.t0 < start) or (stop is not None and r.t0 >= stop):
            continue
        n, threshold, passed = cuts.get(r.key, (None, None, None))
        profiles = {}
        for k, c in zip(KEYS, r.cells, strict=True):
            profiles[k] = (
                None
                if c is None
                else {
                    "p_up20": c[1],
                    "p_up20_delay_5_10": c[2][6],
                    "events": dict(zip(EVENTS, c[2], strict=True)),
                    "outcome": EVENTS[c[0]],
                    "extra_001_gain": bool(c[3]),
                    "extra_001_robust": bool(c[4]),
                }
            )
        yield {
            "schema": "ton-final-replay-v1",
            "source": "historical_development",
            "token_sha256": r.key,
            "t0": r.t0,
            "decision_at": r.t0 + 15,
            "label_available": r.t0 + 1025,
            "historical_only": True,
            "execution_allowed": False,
            "profiles": profiles,
            "lagged_threshold": threshold,
            "past_eligible": n,
            "above_lagged_threshold": passed,
        }
