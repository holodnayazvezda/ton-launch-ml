"""Source-independent adapter for the fixed response engine on new, verified launch windows."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections import Counter
from itertools import product

from . import response_bounds as rb
from . import scenario_curve as c
from .core import TON, require
from .entry_audit import threshold
from .pilot_execution_replay import Call, transact, uint
from .response_bounds_replay import Path


class FreshPath(Path):
    """Reuse the frozen rank arithmetic with the clock and identity certified by the caller."""

    def __init__(self, row, s):
        master, records, self.tail, self.failure = row
        self.signal = s
        self.p = p = s["parameters"]
        require(
            master == s["jetton"] and bool(self.tail) == bool(self.failure), "Invalid launch or failure"
        )
        self.eligible = c.eligible(s, TON)
        self.limit = threshold(s, rb.CAP) if self.eligible else None
        self.visible = self.eligible and transact(p, (s["s60"], s["r60"]), True, TON)[0] >= self.limit
        self.ages = []
        self.states = [(0, 0)]
        self.calls = []
        last = 0
        for age, lt, buy, amount, minimum, partner, actor, observed in records:
            require(
                uint(age)
                and age <= rb.EXIT
                and uint(lt, last + 1)
                and type(buy) is bool
                and uint(amount, 1)
                and uint(minimum)
                and partner in (0, 60)
                and uint(partner)
                and uint(actor)
                and (observed is None or (uint(observed, 1) and actor > 0)),
                "Malformed fresh request",
            )
            last = lt
            out, after = transact(p, self.states[-1], buy, amount, partner)
            require(
                out is not None and (out if out >= minimum else None) == observed,
                "Unverified original fill",
            )
            if observed is None:
                after = self.states[-1]
            self.states.append(after)
            self.calls.append(Call(age, lt, buy, amount, minimum, partner, actor, observed, *after))
            self.ages.append(age)
        require(not self.ages or not self.tail or self.ages[-1] < self.tail[0], "Bad support boundary")
        self.ages.extend(self.tail)
        require(
            self.ages == sorted(self.ages) and all(uint(age) and age <= rb.EXIT for age in self.tail),
            "Wrong replay order",
        )
        for t in (rb.DECISION, rb.ENTRY, rb.EXIT):
            i = bisect_left(self.ages, t)
            if i < len(self.states):
                require(self.states[i] == (s[f"s{t}"], s[f"r{t}"]), "Inconsistent observed state")

    def labels(self):
        """Aggregate positions without invoking the historical calendar or changing the frozen release."""
        s = self.signal
        entries, exits = self.indices(rb.ENTRY), self.indices(rb.EXIT)
        n = len(entries) * len(exits)
        by_entry = [self.quantity(i) for i in entries]
        margins = [(q - self.limit) * 10_000 // self.limit for q in by_entry if q is not None]
        misses = sum(v < 0 for v in margins) * len(exits)
        reasons = Counter()
        opened = Counter()
        beginnings = []
        low = high = strict = None
        if not self.eligible:
            opened["ineligible"] = reasons["ineligible"] = n
        elif misses == n:
            reasons["miss"] = n
            low = high = 0
        elif n > rb.MAX_PAIRS or n * max(1, len(self.ages)) > rb.MAX_STEPS:
            margins = []
            opened["budget"] = reasons["budget"] = n - misses
            if misses:
                reasons["miss"] = misses
        else:
            for i, j in product(entries, exits):
                path = self.at(i, j)
                box = self.enclose(i, j, path)
                if path.conflict is not None:
                    beginnings.append(self.calls[path.conflict].age)
                elif self.tail and path.reason == self.failure:
                    beginnings.append(self.tail[0])
                reasons[box.reason or path.reason] += 1
                if box.reason:
                    opened[box.reason] += 1
                    continue
                require(
                    box.lower <= box.upper and (path.reason != "miss" or box.lower == box.upper == 0),
                    "Open or inconsistent interval",
                )
                low = box.lower if low is None else min(low, box.lower)
                high = box.upper if high is None else max(high, box.upper)
        if opened:
            status = cap = "unknown"
            low = high = None
            reason = next(iter(opened))
        elif misses == n:
            status, cap, reason = "miss", "no", "below_limit"
        elif n == 1 and reasons["known"]:
            status, cap, reason = "strict", "yes", "known"
            strict = low
        else:
            status, cap = "bounded", "mixed" if misses else "yes"
            ties = [key for key, options in (("entry", entries), ("exit", exits)) if len(options) > 1]
            reason = "mixed" if misses else "_".join([*ties, "tie"]) if ties else next(iter(reasons))
        complete = len(margins) == len(entries)
        result = dict(
            jetton=s["jetton"],
            t0=s["t0"],
            source=s["source"],
            split=s["split"],
            eligible_base=c.eligible(s, TON // 10),
            eligible=self.eligible,
            visible=self.visible,
            min_out_raw=self.limit,
            entry_ranks=len(entries),
            exit_ranks=len(exits),
            ranks=n,
            misses=misses,
            open_ranks=sum(opened.values()),
            min_margin_bps=min(margins) if complete else None,
            max_margin_bps=max(margins) if complete else None,
            status=status,
            cap=cap,
            reason=reason,
            reason_counts=dict(reasons),
            first_conflict_age=min(beginnings, default=None),
            low_nt=low,
            high_nt=high,
            strict_nt=strict,
            includes_zero=low is None or low <= 0 <= high,
        )
        require(
            set(result) == set(rb.FIELDS)
            and n == sum(reasons.values())
            and reasons["miss"] == misses
            and (not misses or result["includes_zero"])
            and ((status == "unknown") == (result["open_ranks"] > 0))
            and (cap != "mixed" or low <= 0 <= high and 0 < misses < n),
            "Inconsistent fresh bounds",
        )
        return result


def historical():
    """Acceptance test against every frozen response label, with no new training or future reads."""
    records = rb.unpack(rb.TAPE, rb.TAPE_SHA)
    n = 0
    for line, s, reference in zip(records.splitlines(), c.rows(), rb.rows(), strict=True):
        result = FreshPath(json.loads(line), s).labels()
        require(result == reference, "Fresh adapter differs from a frozen response")
        n += 1
    require(n == rb.N, "Missing historical response")
    return n


def project(window, launch, events, ages, params, reader, rejected):
    """Use the original, uncapped strict interpreter and independent bounded-order calculations."""
    from ton_dedust import EvidenceError
    from ton_uranus_replay import replay_path

    from .response_bounds_source import projection

    start = launch["activation_utc"]
    amount = reason = None
    try:
        calls = reader(start + rb.EXIT)
        outcome = replay_path(params, calls, start + rb.ENTRY, start + rb.EXIT, TON)
    except EvidenceError as exc:
        reason = str(exc)
    else:
        require(outcome["entry_gross_nanoton"] == TON, "Wrong fresh oracle size")
        amount = outcome["exit_net_curve_nanoton"] - TON - rb.COST
    expected = dict(jetton=launch["account"], strict180=amount, strict_reason=reason)
    proof = projection(params, start, ages, reader, rejected, expected)
    s = c.from_events(launch, events, split=window, source="ton_day")
    output = FreshPath(proof, s).labels()
    require(
        output["status"] != "strict" or output["strict_nt"] == amount,
        "Uncapped replay differs on strict key",
    )
    return dict(**output, strict180=amount, strict_reason=reason)
