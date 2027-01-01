"""Partial identification of 0.1 TON curve outcomes for the wallet blocker.

python3 -m tonml.wallet_limits                 # portable, stdlib only
python3 -m tonml.wallet_limits --extract       # verify with the original archives

Prices and model weights are neither read nor changed by the portable check.
The compact tapes contain integer request terms and within-launch actor IDs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from typing import NamedTuple

from .core import HOME, digest, encode, put, read, require, utc

OUT = HOME / "wallet_validation"
PLAN_SHA = "05f0392dcbfb78a6e696f62a7c003fdacc8aeda57867fa55686a149fa5c727cd"
TAPES_SHA = "4982c0870dd1768e3a561bb4d28d640873fa0db18f8a25e35a67580ad91611d4"
TAPES = OUT / "requests.jsonl.gz"
SUMMARY = OUT / "limits.json"
D = 10_000
STAKE, COST = 100_000_000, 6_967_256
ENTRY, EXIT = 65, 245
REGIMES = ("optional_sells", "optional_orders", "from_dependency")
SPLITS = {
    "development": (utc("2026-06-01"), utc("2026-10-01")),
    "later": (utc("2026-10-01"), utc("2026-11-28")),
    "dec13": (utc("2026-12-13"), utc("2026-12-24")),
    "dec24": (utc("2026-12-24"), utc("2026-12-28")),
}
PILOT = utc("2026-11-16")
ADDRESS = re.compile("0:[0-9A-F]{64}")


def plan():
    spec = read(OUT / "plan.json", PLAN_SHA)
    require(
        (spec["stake"], spec["cost"], spec["entry"], spec["exit"])
        == (STAKE, COST, ENTRY, EXIT)
        and tuple(spec["intervals"]) == REGIMES,
        "Wallet plan changed",
    )
    return spec


def frozen(path, raw):
    if not path.exists():
        put(path, raw)
    require(not path.is_symlink() and path.read_bytes() == raw, "Frozen file changed")


def packed(path, raw, expected, *, build=False):
    """Pin the logical bytes, independently of platform gzip headers."""
    require(sha256(raw).hexdigest() == expected, "Unexpected compact projection")
    if build and not path.exists():
        put(path, gzip.compress(raw, compresslevel=6, mtime=0))
    require(unpack(path, expected) == raw, "Archive differs from reconstruction")


def unpack(path, expected, limit=32_000_000):
    require(not path.is_symlink() and 0 < path.stat().st_size <= limit, "Bad archive")
    with gzip.GzipFile(fileobj=BytesIO(path.read_bytes())) as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit and sha256(raw).hexdigest() == expected, "Archive digest")
    return raw


class Curve(NamedTuple):
    alpha: int
    beta: int
    on_sell_supply: int
    raising_funds: int
    base_fee_bps: int


class Order(NamedTuple):
    age: int
    lt: int
    buy: bool
    amount: int
    minimum: int
    partner: int
    actor: int
    observed: int | None


class Position(NamedTuple):
    u: int  # alpha minus circulating units
    v: int  # beta plus raised nanotons
    held: int


@dataclass(frozen=True)
class Tape:
    jetton: str
    t0: int
    split: str
    source: str
    curve: Curve
    orders: tuple[Order, ...]


class Interval(NamedTuple):
    lower: int | None
    upper: int | None
    reason: str | None = None

    @property
    def sign(self):
        if self.reason:
            return self.reason
        if self.lower > 0:
            return "positive"
        if self.upper <= 0:
            return "nonpositive"
        return "straddles_zero"


def in_window(split, t):
    lo, hi = SPLITS[split]
    return (
        type(t) is int
        and lo <= t < t + EXIT < hi
        and (t + EXIT < PILOT or t >= PILOT + 86400)
    )


def parse(row):
    t = Tape(*row[:4], Curve(*row[4]), tuple(Order(*x) for x in row[5]))
    p = t.curve
    require(
        len(row) == 6
        and ADDRESS.fullmatch(t.jetton)
        and in_window(t.split, t.t0)
        and t.source
        == (
            t.split
            if t.split.startswith("dec")
            else "jun_jul"
            if t.t0 < utc("2026-08-01")
            else "aug_nov"
        )
        and all(type(v) is int for v in p)
        and 0 < p.on_sell_supply < p.alpha
        and p.beta > 0
        and p.raising_funds > 0
        and 0 <= p.base_fee_bps < D,
        "Invalid master, window or curve",
    )
    prev_lt, prev_age = 0, 0
    for o in t.orders:
        require(
            type(o.buy) is bool
            and all(
                type(x) is int
                for x in (o.age, o.lt, o.amount, o.minimum, o.partner, o.actor)
            )
            and prev_lt < o.lt
            and prev_age <= o.age < EXIT
            and o.age != ENTRY
            and o.amount > 0
            and o.minimum >= 0
            and o.partner in (0, 60)
            and (
                (o.observed is None and o.actor == 0)
                or (type(o.observed) is int and o.observed > 0 and o.actor > 0)
            ),
            "Invalid, tied or unordered request",
        )
        prev_lt, prev_age = o.lt, o.age
    return t


def _ceil(n, d):
    return (n + d - 1) // d


def _single(p, u, v, o):
    fee = D + p.base_fee_bps + o.partner
    if o.buy:
        c = o.amount * D // fee
        out = u * c // (v + c)
        return out, u - out, v + c
    gross = v * o.amount // (u + o.amount)
    return gross * D // fee, u + o.amount, v - gross


def _ordinary(p, u, v):
    return (
        p.alpha - p.on_sell_supply < u <= p.alpha
        and p.beta <= v < p.beta + p.raising_funds
    )


def enter(tape):
    """Check all ordinary historical orders against the compact, pinned tape."""
    p = tape.curve
    u, v = entry = (p.alpha, p.beta)
    for o in tape.orders:
        out, a, b = _single(p, u, v, o)
        require(out > 0 and _ordinary(p, a, b), "Unsupported recorded quote")
        require(
            (out if out >= o.minimum else None) == o.observed,
            "Historical amount or minimum differs",
        )
        if o.observed is not None:
            u, v = a, b
        if o.age < ENTRY:
            entry = (u, v)
    held, u, v = _single(p, *entry, Order(ENTRY, 0, True, STAKE, 0, 0, 0, None))
    require(held > 0 and _ordinary(p, u, v), "Unsupported virtual entry")
    return Position(u, v, held)


def limits(
    p, position, orders, *, optional_buys=False, fixed_before=0, cost_basis=STAKE + COST
):
    """An outer enclosure, not a pair of executable paths.

    At each step we bound the virtual reserves by a rectangle. Both post-trade
    reserve coordinates are increasing in both prior reserves, separately.
    The minimum and maximum *outputs* use opposite corners. Every trade can
    only increase the integer product U*V. No external sale can use our units.
    The union with the prior box includes every optional or ambiguous non-fill.
    """
    u, v, n = position
    require(
        all(type(x) is int for x in (*position, fixed_before, cost_basis))
        and _ordinary(p, u, v)
        and 0 < n <= p.alpha - u
        and u * v >= p.alpha * p.beta
        and fixed_before >= 0
        and cost_basis >= 0,
        "Invalid position",
    )
    k = u * v
    ul = uh = u
    vl = vh = v
    for o in orders:
        fee = D + p.base_fee_bps + o.partner
        mandatory = o.lt < fixed_before
        threshold = max(1, o.minimum)
        if o.buy:
            c = o.amount * D // fee
            smallest = ul * c // (vh + c)
            largest = uh * c // (vl + c)
            # Even a potential graduation takes priority over a refusal:
            # the graduation branch can have different price semantics.
            low_u = max(_ceil(ul * vl, vl + c), _ceil(k, vh + c))
            if (
                low_u <= p.alpha - p.on_sell_supply
                or vh + c >= p.beta + p.raising_funds
            ):
                return Interval(None, None, "possible_graduation")
            if largest < threshold:
                continue
            skip = (optional_buys and not mandatory) or smallest < threshold
            ul, uh = low_u, uh if skip else _ceil(uh * vh, vh + c)
            vl, vh = vl if skip else vl + c, vh + c
        else:
            amount = o.amount
            if ul + amount > p.alpha - n:
                if mandatory:
                    return Interval(None, None, "infeasible_fixed_sale")
                continue
            largest = (vh * amount // (ul + amount)) * D // fee
            if largest < threshold:
                continue
            smallest = (vl * amount // (uh + amount)) * D // fee
            skip = not mandatory or smallest < threshold or uh + amount > p.alpha - n
            min_v, max_v = _ceil(vl * ul, ul + amount), _ceil(vh * uh, uh + amount)
            ul, uh = ul if skip else ul + amount, min(p.alpha - n, uh + amount)
            vl, vh = max(min_v, _ceil(k, uh)), vh if skip else max_v
        require(
            0 < ul <= uh <= p.alpha - n and p.beta <= vl <= vh, "Empty reserve bounds"
        )
    low = (vl * n // (uh + n)) * D // (D + p.base_fee_bps)
    high = (vh * n // (ul + n)) * D // (D + p.base_fee_bps)
    if low <= 0:
        return Interval(None, None, "possible_exit_rounding")
    require(low <= high, "Inverted proceeds")
    return Interval(low - cost_basis, high - cost_basis)


def screen(tape, pos):
    """Direct event flow only, deliberately independent of the interval calculation."""
    p = tape.curve
    u, v, n = pos
    actual, varied = Counter(), Counter()
    reduced = set()
    dependent = set()
    first = None
    count, status = 0, "complete"
    postings = []
    for o in tape.orders:
        who = o.actor
        out = o.observed
        if o.age > ENTRY:
            if not o.buy and who in reduced:
                before = actual[who] - o.amount
                after = varied[who] - o.amount
                count += 1
                dependent.add(who)
                if first is None:
                    group = (
                        "all_flow"
                        if before == 0
                        else "negative_prior_flow"
                        if before < 0
                        else "partial_short"
                        if after < 0
                        else "partial_enough"
                    )
                    first = (o.lt, group)
                if after < 0:
                    status = "short_flow"
                    break
            quote, a, b = _single(p, u, v, o)
            if quote <= 0 or not _ordinary(p, a, b):
                status = "unsupported"
                break
            if (quote >= o.minimum) != (out is not None):
                status = "changed_minimum"
                break
            if out is None:
                continue
            if o.buy and quote < out:
                reduced.add(who)
            u, v = a, b
        else:
            if out is None:
                continue
            quote = out
        actual[who] += out if o.buy else -o.amount
        varied[who] += quote if o.buy else -o.amount
        postings.append((who, o, quote if o.buy else o.amount))
    require(first is not None, "No wallet dependency in registered tape")
    if status == "complete":
        if u + n > p.alpha or (v * n // (u + n)) * D // (D + p.base_fee_bps) <= 0:
            status = "unsupported"
        elif any(
            not o.buy and o.observed is None and o.age > ENTRY for o in tape.orders
        ):
            status = "rejected_debit"
    return {
        "first_lt": first[0],
        "first": first[1],
        "status": status,
        "sales": count,
        "actors": sorted(dependent),
        "postings": postings,
    }


def evaluate(tape):
    pos = enter(tape)
    flow = screen(tape, pos)
    later = [o for o in tape.orders if o.age > ENTRY]
    return flow, {
        "optional_sells": limits(tape.curve, pos, later),
        "optional_orders": limits(tape.curve, pos, later, optional_buys=True),
        "from_dependency": limits(
            tape.curve, pos, later, fixed_before=flow["first_lt"]
        ),
    }


def tapes():
    raw = unpack(TAPES, TAPES_SHA)
    seen, counts, previous = set(), Counter(), None
    for line in raw.splitlines():
        t = parse(json.loads(line))
        order = (t.t0, t.jetton)
        require(
            t.jetton not in seen and (previous is None or order > previous),
            "Repeated or unordered tape",
        )
        seen.add(t.jetton)
        previous = order
        counts[t.split] += 1
        yield t
    require(dict(counts) == plan()["wallet_by_split"], "Wrong cohort")


def summarize(items):
    counts = Counter()
    groups = {
        k: {
            "rows": 0,
            "first": Counter(),
            "screen": Counter(),
            **{mode: Counter() for mode in REGIMES},
        }
        for k in ("all", *SPLITS)
    }
    for t in items:
        flow, bands = evaluate(t)
        for k in ("all", t.split):
            g = groups[k]
            g["rows"] += 1
            g["first"][flow["first"]] += 1
            g["screen"][flow["status"]] += 1
            for key, band in bands.items():
                g[key][band.sign] += 1
        if flow["status"] == "complete":
            counts["launches"] += 1
            counts["wallets"] += len(flow["actors"])
            counts["single"] += len(flow["actors"]) == 1
            counts["single_debit"] += flow["sales"] == 1
    spec = plan()
    require(
        counts["single"] == spec["single"]
        and counts["launches"] == spec["launches_to_check"]
        and counts["wallets"] == spec["wallets"],
        "Selection drift",
    )
    return {
        "plan_sha256": PLAN_SHA,
        "tapes_sha256": TAPES_SHA,
        "all_launches": spec["all_launches"],
        "original_unknown": spec["unknown"],
        "groups": groups,
        "wallet_candidates": counts,
        "meaning": "Conditional signs after fees and a single fixed debit. No observed wallet result or replacement label.",
    }


def compact(r, p, steps):
    """Compress validated Step records, assigning consecutive per-launch actor IDs."""
    actors = {}
    orders = []
    for o, _ in steps:
        key = (
            actors.setdefault(o.trader, len(actors) + 1) if o.trader is not None else 0
        )
        orders.append(
            Order(
                o.utc - r["t0"],
                o.lt,
                o.side == "buy",
                o.amount,
                o.minimum,
                o.partner_bps,
                key,
                o.actual_output,
            )
        )
    return [r["jetton"], r["t0"], r["split"], r["source"], Curve(**vars(p)), orders]


def source_rows(only=None):
    """Heavy local reconstruction of the pinned 1,317 tapes, or a vetted subset."""
    import ton_ml_curve_audit as native
    import ton_ml_indexed_replay as ar
    from ton_dedust import EvidenceError
    from ton_uranus_replay import checked_steps, replay_path

    from . import sizes as s

    spec = plan()
    require(
        digest(s.__file__) == spec["sizes_code_sha256"]
        and s.PLAN_SHA == spec["sizes_plan_sha256"]
        and s.LABELS_SHA == spec["sizes_uncompressed_sha256"],
        "Source release differs",
    )
    expected, _, sha = s.references(s.plan())
    baseline = s.load_rows(size_nanoton=STAKE)
    require(
        len(baseline) == spec["all_launches"]
        and sum(r["strict180"] is None for r in baseline) == spec["unknown"],
        "Prior population changed",
    )
    by_id = {r["jetton"]: r for r in baseline if r["strict_reason"] == spec["blocker"]}
    require(
        Counter(r["split"] for r in by_id.values()) == spec["wallet_by_split"],
        "Different blocker set",
    )
    wanted = set(by_id) if only is None else set(only)
    require(wanted and wanted <= by_id.keys(), "Outside approved cohort")
    ar.verified_library()

    def checked(launch, p, steps, history):
        key = launch["account"]
        wanted.remove(key)
        r = by_id[key]
        s._verify_launch(expected[key], r["source"], launch)
        require(
            launch["activation_utc"] == r["t0"] and in_window(r["split"], r["t0"]),
            "Bad scope",
        )
        try:
            replay_path(p, steps, r["t0"] + ENTRY, r["t0"] + EXIT, STAKE)
        except EvidenceError as exc:
            require(str(exc) == spec["blocker"], "Different first blocker")
        else:
            raise ValueError("Unexpected strict resolution")
        return compact(r, p, steps), steps, history

    for source, root in s.INDEXED.items():
        m = read(root / "manifest.json", sha[source])
        for launch, txs, ev in ar.accounts(ar.idx.PERIODS[source], m):
            a = launch["account"]
            if a not in wanted:
                continue
            require(by_id[a]["source"] == source, "Wrong indexed ledger")
            p = ar.CurveParameters(**launch["parameters"])
            end = by_id[a]["t0"] + EXIT
            steps = ar.checked_index_steps(
                p, txs, ar.checked_ledger(launch, txs, ev), a, end
            )
            yield checked(
                launch, p, steps, {tx["lt"]: tx for tx in txs if tx["utime"] <= end}
            )

    for name, root in s.NATIVE.items():
        require(digest(root / "manifest.json") == sha[name], "Native manifest changed")
        source, m = native._source(root)
        pages = {}
        candidates, heads = native._factory(root, source, m, pages)
        for candidate in candidates:
            a = candidate["destination"]
            if a not in wanted:
                continue
            require(by_id[a]["source"] == name, "Wrong native ledger")
            launch, raw, history = native._prefix(
                root, source, candidate, pages, heads[a]
            )
            end = by_id[a]["t0"] + EXIT
            txs = native.checked_loader(
                raw, lambda _a, z, values=history: [tx for tx in values if tx.now <= z]
            )(a, end)
            p = ar.CurveParameters(**launch["parameters"])
            steps = checked_steps(p, txs, a, end)
            yield checked(launch, p, steps, {tx.lt: tx for tx in txs})
        require(
            all(m["pages"][k] == v for k, v in pages.items()),
            "Different native source pages",
        )
    require(not wanted, "Missing ledger")


def rebuild():
    items = sorted((r for r, _, _ in source_rows()), key=lambda r: (r[1], r[0]))
    return b"".join(encode(r) for r in items)


def run(*, extract=False):
    if extract:
        packed(TAPES, rebuild(), TAPES_SHA, build=True)
    stats = summarize(tapes())
    if extract:
        frozen(SUMMARY, encode(stats, pretty=True))
    require(
        SUMMARY.read_bytes() == encode(stats, pretty=True), "Changed interval results"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract", action="store_true", help="verify the original local histories"
    )
    print(
        encode(
            run(extract=parser.parse_args().extract)["groups"]["all"], pretty=True
        ).decode()
    )
