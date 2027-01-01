"""Second implementation of integer request replay. Every value is before wallet settlement."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import product
from typing import NamedTuple

from . import wallet_limits as bounds
from .core import TON, require
from .entry_audit import threshold
from .pilot_execution import CAP, ENTRIES, EXITS, NOMINAL, c


class Call(NamedTuple):
    age: int
    lt: int
    buy: bool
    amount: int
    minimum: int
    partner: int
    actor: int
    observed: int | None
    supply: int
    raised: int


class Replay(NamedTuple):
    reason: str
    cap: bool | None = None
    net: int | None = None
    conflict: int | None = None


def uint(x, minimum=0):
    return type(x) is int and x >= minimum


def transact(p, state, buy, amount, partner=0):
    """Integer curve arithmetic. Reject any unsupported branch or impossible reserve."""
    s, r = state
    u, v = p["alpha"] - s, p["beta"] + r
    fee = 10000 + p["base_fee_bps"] + partner
    if buy:
        credit = amount * 10000 // fee
        out = u * credit // (v + credit)
        post = s + out, r + credit
    else:
        gross = v * amount // (u + amount)
        out = gross * 10000 // fee
        post = s - amount, r - gross
    if (
        out <= 0
        or post[0] < 0
        or post[1] < 0
        or post[0] >= p["on_sell_supply"]
        or post[1] >= p["raising_funds"]
    ):
        return None, None
    require((p["alpha"] - post[0]) * (p["beta"] + post[1]) >= u * v, "Decreasing reserve product")
    return out, post


def project_reason(error):
    return (
        {
            "unmodelled operation before exit": "unsupported_call",
            "unverified Uranus referrer branch": "referrer",
            "the simulated entry changes the slippage outcome of an observed request": "minimum_changed",
            "later sale depends on a wallet that could have received fewer tokens": "seller_dependency",
            "a recorded request shares the planned entry or exit second": "tie",
        }[error.split(" at ")[0]]
        if error
        else "known"
    )


class Case:
    def __init__(self, row, s, reference):
        self.signal = row["signal"]
        self.p = p = s["parameters"]
        self.limit = threshold(s, CAP)
        self.calls = tuple(Call(*data) for data in row["calls"])
        self.failure = project_reason(row["error"]) if row["error"] else None
        self.states = [(0, 0)]
        self.ages = []
        previous_lt = 0
        for o in self.calls:
            require(
                uint(o.age)
                and o.age <= max(EXITS)
                and uint(o.lt, previous_lt + 1)
                and type(o.buy) is bool
                and uint(o.minimum)
                and uint(o.amount, 1)
                and uint(o.partner)
                and o.partner in (0, 60)
                and uint(o.actor)
                and (o.observed is None or (uint(o.observed, 1) and o.actor > 0))
                and uint(o.supply)
                and uint(o.raised),
                "Malformed request",
            )
            previous_lt = o.lt
            self.ages.append(o.age)
            out, after = transact(p, self.states[-1], o.buy, o.amount, o.partner)
            require(
                out is not None and (out if out >= o.minimum else None) == o.observed,
                "Request amount or historical minimum changed",
            )
            state = self.states[-1] if o.observed is None else after
            require(state == (o.supply, o.raised), "Wrong historical state")
            self.states.append(state)

        self.tail = row["unverified"]
        require(
            bool(self.tail) == bool(self.failure)
            and all(uint(age) and age <= max(EXITS) for age in self.tail)
            and (not self.tail or not self.ages or self.ages[-1] < self.tail[0]),
            "Invalid evidence boundary",
        )
        self.ages.extend(self.tail)
        require(self.ages == sorted(self.ages), "Nonchronological requests")
        for age in (60, *NOMINAL):
            n = bisect_left(self.ages, age)
            if n < len(self.states):
                require(self.states[n] == (s[f"s{age}"], s[f"r{age}"]), "Different archived state")
        self.oracle = row["oracle"]
        require(
            tuple(self.oracle[0]) == (reference["strict180"], reference["strict_reason"]),
            "Wrong nominal raw outcome",
        )
        for (exit_age, entry_age), (value, why) in zip(
            product(EXITS, ENTRIES), self.oracle, strict=True
        ):
            actual = self.clock(entry_age, exit_age, oracle=True)
            reason = "tie" if actual.reason in ("entry_tie", "exit_tie") else actual.reason
            require(
                (actual.net, reason) == (value, project_reason(why)), "Raw and portable replays disagree"
            )
        self._mark_parity()

    def _mark_parity(self):
        i = bisect_left(self.ages, NOMINAL[0])
        j = bisect_left(self.ages, NOMINAL[1])
        if i < len(self.states):
            qty, after = transact(self.p, self.states[i], True, TON)
            require((qty is not None and qty >= self.limit) == self.signal["cap"], "Wrong cap reference")
            if j < len(self.states) and qty is not None:
                ds, dr = qty, after[1] - self.states[i][1]
                crossed = any(
                    s + ds >= self.p["on_sell_supply"] or r + dr >= self.p["raising_funds"]
                    for s, r in self.states[i : j + 1]
                )
                s, r = self.states[j]
                out, _ = transact(self.p, (s + ds, r + dr), False, ds)
                mark = None if crossed or out is None else out - TON - c.COST
                require(mark == self.signal["mark"], "Wrong static mark")

    def clock(self, entry, exit_age, *, oracle=False):
        """One timed request pair. A verified cap miss has priority over later exit issues."""
        require(entry in ENTRIES and exit_age in EXITS, "Unregistered clock")
        i = bisect_left(self.ages, entry)
        j = bisect_left(self.ages, exit_age)
        if oracle and self.tail and self.tail[0] <= exit_age:
            return Replay(self.failure)
        if self.tail and self.tail[0] <= entry:
            return Replay(self.failure)
        if bisect_right(self.ages, entry) > i:
            return Replay("entry_tie")
        problem = None
        if self.tail and self.tail[0] <= exit_age:
            problem = self.failure
        elif bisect_right(self.ages, exit_age) > j:
            problem = "exit_tie"
        return self.at(i, j, oracle=oracle, problem=problem)

    def at(self, i, j, *, oracle=False, problem=None):
        require(0 <= i <= j <= len(self.ages), "Invalid request ranks")
        if i >= len(self.states):
            return Replay(self.failure)
        qty, changed = transact(self.p, self.states[i], True, TON)
        if qty is None:
            return Replay("entry_branch")
        cap = qty >= self.limit
        if not cap and not oracle:
            return Replay("miss", False)
        if problem or j >= len(self.states):
            return Replay(problem or self.failure, cap)
        reduced = set()
        for k in range(i, j):
            o = self.calls[k]
            actor = 0 if oracle and o.observed is None else o.actor
            if not o.buy and (actor in reduced or (not actor and reduced and not oracle)):
                return Replay("seller_dependency" if actor else "unknown_seller", cap, None, k)
            out, after = transact(self.p, changed, o.buy, o.amount, o.partner)
            if out is None or (not oracle and after[0] < qty):
                return Replay("request_branch", cap, None, k)
            if (out >= o.minimum) != (o.observed is not None):
                return Replay("minimum_changed", cap, None, k)
            if o.observed is not None:
                if o.buy and out < o.observed:
                    reduced.add(o.actor)
                changed = after
        out, _ = transact(self.p, changed, False, qty)
        if out is None:
            return Replay("exit_branch", cap)
        return Replay("known", cap, out - TON - c.COST)

    def placements(self, wide):
        windows = (ENTRIES, EXITS) if wide else tuple((k,) for k in NOMINAL)
        positions = [
            range(bisect_left(self.ages, min(t)), bisect_right(self.ages, max(t)) + 1) for t in windows
        ]
        for i, j in product(*positions):
            yield i, j, self.at(i, j)

    def ranks(self):
        outcomes = [r for _, _, r in self.placements(True)]
        cash = [r.net for r in outcomes if r.net is not None]
        n = len(outcomes)
        misses = sum(r.reason == "miss" for r in outcomes)
        return dict(
            n=n,
            known=len(cash),
            positive=sum(v > 0 for v in cash),
            up20=sum(5 * v >= TON for v in cash),
            misses=misses,
            unknown=n - len(cash) - misses,
            min_nt=min(cash, default=None),
            max_nt=max(cash, default=None),
            reasons=dict(Counter(r.reason for r in outcomes)),
        )

    def mechanism(self):
        """Explanations for *unresolved* nominal paths, never part of strict accounting."""
        replay = self.clock(*NOMINAL)
        if replay.reason not in ("minimum_changed", "seller_dependency"):
            return None
        i, j = (bisect_left(self.ages, t) for t in NOMINAL)
        k = replay.conflict
        culprit = self.calls[k]
        qty, entry = transact(self.p, self.states[i], True, TON)
        state = entry
        actual = Counter()
        revised = Counter()
        reduced = set()
        skipped = 0
        for n, o in enumerate(self.calls[:j]):
            if n == k:
                out, _ = transact(self.p, state, False, qty)
                cutoff = None if out is None else out - TON - c.COST
                due = actual[o.actor] - o.amount if not o.buy else None
                revised_due = revised[o.actor] - o.amount if not o.buy else None
                changed, _ = transact(self.p, state, o.buy, o.amount, o.partner)
                require(changed is not None, "Conflict precedes unsupported operation")
            if n < i:
                if o.observed is not None:
                    actual[o.actor] += o.observed if o.buy else -o.amount
                    revised[o.actor] = actual[o.actor]
                continue
            if not o.buy and o.actor in reduced:
                require(n >= k, "Earlier dependent sale")
                skipped += 1
                continue
            out, after = transact(self.p, state, o.buy, o.amount, o.partner)
            if out is None or after[0] < qty or (not o.buy and not o.actor and reduced):
                require(n >= k, "Broken prefix")
                state = None
                break
            if o.observed is not None:
                actual[o.actor] += o.observed if o.buy else -o.amount
            if out < o.minimum:
                if o.buy and o.observed is not None:
                    reduced.add(o.actor)
                continue
            if o.buy and o.observed is not None and out < o.observed:
                reduced.add(o.actor)
            revised[o.actor] += out if o.buy else -o.amount
            state = after
        exit_amount = transact(self.p, state, False, qty)[0] if state is not None else None
        alternative = None if exit_amount is None else exit_amount - TON - c.COST
        interval = self.enclose(i, j, replay)
        if interval.reason is None:
            require(
                all(
                    interval.lower <= x <= interval.upper for x in (cutoff, alternative) if x is not None
                ),
                "Illustration outside enclosure",
            )
        return dict(
            reason=replay.reason,
            age=culprit.age,
            buy=culprit.buy,
            lt=culprit.lt,
            minimum=culprit.minimum,
            observed=culprit.observed,
            revised=changed,
            amount=culprit.amount,
            first_sale_direct_remaining=due,
            first_sale_revised_remaining=revised_due,
            enclosure=interval._asdict(),
            sign=interval.sign,
            cancel_later_nt=cutoff,
            skip_affected_sales_nt=alternative,
            skipped=skipped,
        )

    def enclose(self, i, j, replay):
        if replay.reason == "known":
            return bounds.Interval(replay.net, replay.net)
        if replay.reason == "miss":
            return bounds.Interval(0, 0)
        if replay.reason not in ("minimum_changed", "seller_dependency"):
            return bounds.Interval(None, None, replay.reason)
        p = bounds.Curve(**self.p)
        qty, entry = transact(self.p, self.states[i], True, TON)
        pos = bounds.Position(p.alpha - entry[0], p.beta + entry[1], qty)
        orders = [bounds.Order(*o[:8]) for o in self.calls[i:j]]
        first = self.calls[replay.conflict].lt
        return bounds.limits(
            p, pos, orders, optional_buys=True, fixed_before=first, cost_basis=TON + c.COST
        )

    def exact_subsets(self, i, j, start):
        """Small-suffix cross-check. Keep or drop each original request from first conflict."""
        qty, entry = transact(self.p, self.states[i], True, TON)
        states = {entry}
        for n in range(i, j):
            o = self.calls[n]
            varied = set(states) if n >= start else set()
            for state in states:
                out, after = transact(self.p, state, o.buy, o.amount, o.partner)
                if out is None or after[0] < qty:
                    require(n >= start, "Invalid mandatory prefix")
                    continue
                varied.add(state if out < o.minimum else after)
            states = varied
        for state in states:
            out, _ = transact(self.p, state, False, qty)
            require(out is not None, "Terminal quote not enclosed")
            yield out - TON - c.COST

    def corridor(self, *, wide):
        """Hull over ranks. One open branch invalidates the combined interval."""
        errors = Counter()
        checks = verified = 0
        lows, highs = [], []
        for i, j, outcome in self.placements(wide):
            interval = self.enclose(i, j, outcome)
            if interval.reason is not None:
                errors[interval.reason] += 1
                continue
            lows.append(interval.lower)
            highs.append(interval.upper)
            k = outcome.conflict
            if k is not None and j - k <= 7:
                checks += 1
                for value in self.exact_subsets(i, j, k):
                    require(interval.lower <= value <= interval.upper, "Exact subset outside bounds")
                    verified += 1
        return dict(
            n=len(lows) + sum(errors.values()),
            open=dict(errors),
            checks=checks,
            values=verified,
            low_nt=None if errors else min(lows),
            high_nt=None if errors else max(highs),
        )
