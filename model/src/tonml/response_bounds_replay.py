"""Reprice the complete frozen master cohort. Input labels are never filled by inference."""

from __future__ import annotations

import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import product

from . import entry_model, pilot_execution, price, sizes
from . import response_bounds as rb
from . import scenario_curve as c
from .core import TON, digest, read, require
from .entry_audit import threshold
from .pilot_execution_replay import Call, Case, project_reason, transact, uint
from .response_bounds_source import ERRORS


class Path(Case):
    """Same rank engine as the pre-registered pilot, with a tighter +245 read boundary."""

    def __init__(self, row, s, old):
        key, calls, self.tail, self.failure = row
        self.signal = s
        self.p = p = s["parameters"]
        require(
            key == s["jetton"] == old["jetton"]
            and s["t0"] == old["t0"]
            and rb.allowed(s["t0"])
            and s["source"] == old["source"]
            and s["split"] == old["split"],
            "Different source identity",
        )
        self.eligible = c.eligible(s, TON)
        self.limit = threshold(s, rb.CAP) if self.eligible else None
        self.visible = False
        if self.eligible:
            current, _ = transact(p, (s["s60"], s["r60"]), True, TON)
            self.visible = current >= self.limit
            offered, *_, query = entry_model.context(s, TON, [(10000 + rb.CAP, 10000)])
            require(offered and (self.limit, self.visible) == query[0][:2], "Decision quote differs")
        require(self.eligible == bool(old["eligible"]), "Changed eligibility")
        self.states = [(0, 0)]
        self.ages = []
        self.calls = []
        previous = 0
        for age, lt, buy, amount, minimum, partner, who, observed in calls:
            require(
                uint(age)
                and age <= rb.EXIT
                and uint(lt, previous + 1)
                and type(buy) is bool
                and uint(amount, 1)
                and uint(minimum)
                and uint(partner)
                and partner in (0, 60)
                and uint(who)
                and (observed is None or (uint(observed, 1) and who > 0)),
                "Bad request terms",
            )
            previous = lt
            out, next_state = transact(p, self.states[-1], buy, amount, partner)
            require(
                out is not None and (out if out >= minimum else None) == observed,
                "Invalid observed request or quote",
            )
            after = self.states[-1] if observed is None else next_state
            self.calls.append(Call(age, lt, buy, amount, minimum, partner, who, observed, *after))
            self.states.append(after)
            self.ages.append(age)
        require(
            (self.failure in ERRORS.values() if self.tail else self.failure is None)
            and all(uint(age) and age <= rb.EXIT for age in self.tail)
            and (not self.ages or not self.tail or self.ages[-1] < self.tail[0]),
            "Invalid suffix",
        )
        self.ages.extend(self.tail)
        require(self.ages == sorted(self.ages), "Nonchronological requests")
        for age in (rb.DECISION, rb.ENTRY, rb.EXIT):
            n = bisect_left(self.ages, age)
            if n < len(self.states):
                require(self.states[n] == (s[f"s{age}"], s[f"r{age}"]), "Archived state changed")
        expected = old["strict_reason"]
        issue = expected.split(" at ")[0] if expected else None
        if self.tail:
            require(
                self.failure == ERRORS[issue] and old["strict180"] is None,
                "Different unsupported branch",
            )
        else:
            require(self.eligible, "An ineligible launch unexpectedly has an ordinary complete history")
            check = self.clock(rb.ENTRY, rb.EXIT, oracle=True)
            reason = "tie" if check.reason in ("entry_tie", "exit_tie") else check.reason
            require(
                (check.net, reason) == (old["strict180"], project_reason(expected)),
                "Independent uncapped replay differs",
            )
        if self.eligible:
            i = bisect_left(self.ages, rb.ENTRY)
            if i < len(self.states):
                units, _ = transact(p, self.states[i], True, TON)
                require(
                    (units is not None and units >= self.limit)
                    == price.within(price.entry_ratio(s, TON), 10000 + rb.CAP, 10000),
                    "Static pre-entry price differs",
                )

    def indices(self, age):
        return range(bisect_left(self.ages, age), bisect_right(self.ages, age) + 1)

    def quantity(self, i):
        if not self.eligible or i >= len(self.states):
            return None
        return transact(self.p, self.states[i], True, TON)[0]

    def response(self, checks):
        entries = self.indices(rb.ENTRY)
        exits = self.indices(rb.EXIT)
        ranks = len(entries) * len(exits)
        quantities = [self.quantity(i) for i in entries]
        misses = sum(q is not None and q < self.limit for q in quantities) * len(exits)
        over = ranks > rb.MAX_PAIRS or ranks * max(1, len(self.ages)) > rb.MAX_STEPS
        complete = all(q is not None for q in quantities) and (not over or misses == ranks)
        margins = [(q - self.limit) * 10_000 // self.limit for q in quantities] if complete else []
        s = self.signal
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
            ranks=ranks,
            misses=misses,
            min_margin_bps=min(margins, default=None),
            max_margin_bps=max(margins, default=None),
        )
        reasons = Counter()
        opened = Counter()
        conflicts = []
        low = high = None
        if not self.eligible:
            reasons["ineligible"] = opened["ineligible"] = ranks
        elif misses == ranks:
            reasons["miss"] = ranks
            low = high = 0
        elif over:
            if misses:
                reasons["miss"] = misses
            reasons["budget"] = opened["budget"] = ranks - misses
        else:
            for i, j in product(entries, exits):
                out = self.at(i, j)
                box = self.enclose(i, j, out)
                if out.conflict is not None:
                    conflicts.append(self.calls[out.conflict].age)
                elif self.tail and out.reason == self.failure:
                    conflicts.append(self.tail[0])
                reasons[box.reason or out.reason] += 1
                if box.reason:
                    opened[box.reason] += 1
                    continue
                require(
                    box.lower <= box.upper and (out.reason != "miss" or box.lower == box.upper == 0),
                    "Entry miss absent from enclosure",
                )
                low = box.lower if low is None else min(low, box.lower)
                high = box.upper if high is None else max(high, box.upper)
                if (
                    out.conflict is not None
                    and j - out.conflict <= rb.MAX_SUFFIX
                    and checks["checked_ranks"] < rb.VALIDATE
                ):
                    checks["checked_ranks"] += 1
                    for cash in self.exact_subsets(i, j, out.conflict):
                        require(box.lower <= cash <= box.upper, "Exact subset escaped enclosure")
                        checks["terminal_states"] += 1
        strict = None
        if opened:
            status, cap, reason = "unknown", "unknown", next(iter(opened))
            low = high = None
        elif misses == ranks:
            status, cap, reason = "miss", "no", "below_limit"
        elif ranks == 1 and reasons["known"] == 1:
            status, cap, reason = "strict", "yes", "known"
            strict = low
        else:
            status = "bounded"
            cap = "mixed" if misses else "yes"
            reason = (
                "mixed"
                if misses
                else "entry_exit_tie"
                if len(entries) > 1 and len(exits) > 1
                else "entry_tie"
                if len(entries) > 1
                else "exit_tie"
                if len(exits) > 1
                else next(iter(reasons))
            )
        result.update(
            status=status,
            cap=cap,
            reason=reason,
            reason_counts=dict(reasons),
            open_ranks=sum(opened.values()),
            first_conflict_age=min(conflicts, default=None),
            low_nt=low,
            high_nt=high,
            strict_nt=strict,
            includes_zero=low is None or low <= 0 <= high,
        )
        rb.validate(result)
        return result


def compare_pilot(rows):
    by_key = {x["jetton"]: x for x in rows}
    pin = read(pilot_execution.OUT / "seal.json", pilot_execution.LOCK)
    path = pilot_execution.OUT / "signals.csv"
    require(digest(path) == pin["signals"], "Prior execution audit changed")
    keys = set()
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            a = record["jetton"]
            if a in keys:
                continue
            keys.add(a)
            x = by_key[a]
            require(
                (x["low_nt"], x["high_nt"], x["ranks"])
                == (
                    int(record["nominal_low_nt"]) if record["nominal_low_nt"] else None,
                    int(record["nominal_high_nt"]) if record["nominal_high_nt"] else None,
                    int(record["nominal_n"]),
                ),
                "Pilot interval mismatch",
            )
            if record["strict_nt"]:
                require(x["strict_nt"] == int(record["strict_nt"]), "Pilot strict amount changed")
    require(len(keys) == 116, "Incomplete pilot cross-check")
    return len(keys)


def replay(raw):
    spec = rb.design()["inputs"]
    require(
        (spec["sizes_plan"], spec["sizes_labels"], spec["curve_states"], spec["pilot"])
        == (sizes.PLAN_SHA, sizes.LABELS_SHA, c.TAPE_SHA, pilot_execution.LOCK),
        "Changed execution law or roster",
    )
    old = sizes.load_rows(size_nanoton=TON)
    states = c.rows()
    checks = Counter()
    result = []
    for line, s, reference in zip(raw.splitlines(), states, old, strict=True):
        data = json.loads(line)
        path = Path(data, s, reference)
        label = path.response(checks)
        checks["oracle_matches"] += 1
        checks["requests"] += len(path.calls)
        checks["tail_transactions"] += len(path.tail)
        checks["unverified_suffixes"] += bool(path.tail)
        result.append(label)
    require(
        len(result) == rb.N and result == sorted(result, key=lambda r: (r["t0"], r["jetton"])),
        "Incomplete activation ordering",
    )
    checks["pilot_matches"] = compare_pilot(result)
    return result, dict(checks)
