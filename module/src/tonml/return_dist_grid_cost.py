"""Did conditional net forecasts beat the known cost of an unchanged TON curve?"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import NamedTuple

from . import return_dist_grid_execution as dx
from . import return_dist_grid_execution_check as check
from . import return_dist_grid_execution_stats as cash
from .core import HOME, TON, digest, encode, read, require, save
from .pilot_execution_replay import transact

BASE = HOME / "return_dist_grid_cost"
PLAN = "00231df7f3f55e579cfde8dfa50d4c7dbd894361b5b4cc9990d034e5f72b04f7"
SEAL = "4ed77fe31ae813efb1bcf08947987269888a41d88fdc317516439ea7f147ad0b"
WINDOWS = (*dx.A.prior.FOLDS, "december")
METHODS = (*dx.METHODS, "donor_delta")
g = dx.g


class Observation(NamedTuple):
    row: cash.Trial
    cost_nt: int
    phase: str | None = None

    @property
    def t0(self):
        return self.row.r.t0

    @property
    def key(self):
        return self.row.r.key


def design(*, root=BASE, pin=PLAN, payout=None):
    """Reading a different outcome definition always requires a separate binding and release."""
    spec = read(root / "plan.json", pin)
    sources = dict(
        means=dx.MEANS, metrics=dx.SEAL, projection=g.surface.j.o.c.TAPE_SHA, refined=dx.refined.SEAL
    )
    if payout is not None:
        sources["payout"] = payout
    kind = "cost" if payout is None else "payout"
    require(
        spec["schema"] == f"ton-return-dist-grid-{kind}-1"
        and spec["sources"] == sources
        and spec["conditional_payout"] is (payout is not None)
        and spec["n"] == dx.N
        and spec["eligible"] == dx.CELLS
        and spec["execution_allowed"] is False
        and spec["cost"] == g.COST
        and tuple(spec["clock"]) == dx.anchor.CLOCK
        and tuple(spec["amounts"]) == dx.SIZES
        and tuple(spec["caps"]) == dx.CAPS,
        "Wrong benchmark protocol, forecasts or outcome definition",
    )
    return spec


def immediate(minute, size):
    """Cost of an immediate buy then sale. No time, actor, or balance beyond the minute is used."""
    p = minute["parameters"]
    start = (minute["s60"], minute["r60"])
    if minute["graduated_60s"]:
        return (None,) * 3
    x, y = p["alpha"] - start[0], p["beta"] + start[1]
    require(x > 0 and y > 0, "Invalid decision reserves")
    fee = 10000 + p["base_fee_bps"]
    credit = size * 10000 // fee
    units = x * credit // (y + credit)
    if units <= 0 or start[0] + units >= p["on_sell_supply"] or start[1] + credit >= p["raising_funds"]:
        return (None,) * 3
    # After our immediate sale the denominator is x-units+units. Gross <= credited TON.
    gross = (y + credit) * units // x
    debt = size + g.COST - (gross * 10000 // fee)
    held, after = transact(p, start, True, size)
    require(held == units and after == (start[0] + units, start[1] + credit), "Wrong immediate purchase")
    proceeds, end = transact(p, after, False, held)
    require(
        0 < gross <= credit
        and proceeds is not None
        and proceeds - size - g.COST == -debt <= -g.COST
        and end == (start[0], start[1] + credit - gross),
        "Wrong immediate exit",
    )
    prices = []
    for b in dx.CAPS:
        d = y * (10000 + b)
        threshold = (size * x * 10000 + d - 1) // d
        prices.append((threshold, -debt if units >= threshold else 0))
    return tuple(prices)


def reference(state):
    """Strip the full history down to the four allowed fields before doing any arithmetic."""
    minute = {key: state[key] for key in ("parameters", "s60", "r60", "graduated_60s")}
    return tuple(q for size in dx.SIZES for q in immediate(minute, size))


def trial_grid(labels):
    leaders = {r.key: r for r in dx.forecasts()}
    groups = [[] for _ in dx.TAG]
    for (asset, t0, cells, old, phase), state in zip(labels, g.surface.j.o.c.rows(), strict=True):
        require((asset, t0) == (state["jetton"], state["t0"]), "Benchmark table changed clock")
        f = leaders.pop(dx.A.checksum(asset), None)
        if f is None:
            continue
        require(f.t0 == t0, "Prediction clock changed")
        baseline = reference(state)
        for k, (fixed, mark, q, a) in enumerate(
            zip(baseline, check.nominal(state), cells, old, strict=True)
        ):
            require(
                (fixed is not None)
                == (f.half[k] is not None)
                == (mark is not None)
                == q.allowed
                == a.allowed,
                "Unmatched baseline eligibility",
            )
            if fixed is None:
                continue
            minimum, value = fixed
            require(
                minimum == q.min_out == a.min_out and (value < 0) == q.visible == a.visible,
                "Static cost contradicts observed decision price",
            )
            groups[k].append(Observation(cash.Trial(f, *mark, a, q), value, phase))
    require(not leaders and sum(map(len, groups)) == dx.CELLS, "Incomplete forecast or outcome table")
    for group in groups:
        group.sort(key=lambda x: (x.t0, x.key))
    return groups


def errors(prediction, benchmark, value):
    raw = abs(prediction - value) - abs(benchmark - value)
    squared = (prediction - benchmark) * (prediction + benchmark - 2 * value)
    return raw, squared


def interval(prediction, benchmark, q):
    """Endpoint extrema of paired absolute and squared errors, in nanoton and nanoton squared."""
    require(q.allowed, "Ineligible baseline")
    if q.status == "unknown":
        d = abs(prediction - benchmark)
        return -d, d, None, None
    a, b = errors(prediction, benchmark, q.low)
    c, d = errors(prediction, benchmark, q.high)
    return min(a, c), max(a, c), min(b, d), max(b, d)


def score(rows, k, method):
    z = dx.TAG[k][0]
    lo = hi = sql = sqh = priced = closed = nominal = nominal_sq = visible = 0
    bench_total = predicted_total = 0
    for obs in rows:
        trial = obs.row
        forecast = trial.r.half if method == "half" else trial.r.donor
        pred = round(z * forecast[k])
        base = round(z * trial.r.half[k]) if method == "donor_delta" else obs.cost_nt
        l, h, a, b = interval(pred, base, trial.refined)
        lo += l
        hi += h
        if a is not None:
            sql += a
            sqh += b
            closed += 1
        if trial.mark is not None:
            delta, ds = errors(pred, base, trial.mark)
            nominal += delta
            nominal_sq += ds
            priced += 1
        bench_total += base
        predicted_total += pred
        visible += obs.cost_nt < 0
    return dict(
        n=len(rows),
        visible=visible,
        baseline_nt=bench_total,
        predicted_nt=predicted_total,
        mae_delta_sum_nt=[lo, hi],
        closed_n=closed,
        squared_delta_sum_nt2=[sql, sqh],
        nominal_n=priced,
        nominal_abs_delta_nt=nominal,
        nominal_sq_delta_nt2=nominal_sq,
    )


def detail(rows, k, method):
    full = score(rows, k, method)
    parts = {
        name: score([obs for obs in rows if obs.row.r.period == name], k, method)
        for name in dx.A.prior.FOLDS
    }
    require(sum(v["n"] for v in parts.values()) == full["n"], "Lost historical benchmark sample")
    parts["december"] = score([obs for obs in rows if obs.row.r.period.startswith("dec")], k, method)
    return {**full, "periods": parts}


def evaluate(rows, k, reference_panel):
    out = {m: {"all_eligible": detail(rows, k, m)} for m in METHODS}
    require(reference_panel["n"] == len(rows), "Different benchmark population")
    for method in dx.METHODS:
        selected = [x for x in rows if getattr(x.row.r, method)[k] > 0]
        for tag in dx.CAPACITY:
            admitted = cash.admit(selected, tag == "one")
            result = detail(admitted, k, method)
            panel = reference_panel[method][tag]
            require(
                result["n"] == panel["n"]
                and result["nominal_n"] == panel["n"] - panel["nominal"]["unpriced"]
                and all(result["periods"][p]["n"] == panel["periods"][p]["n"] for p in WINDOWS),
                "Different positive-mean schedule",
            )
            out[method][tag] = result
    return out


def conclusion(by):
    results = {}
    for method in METHODS:
        results[method] = {}
        for tag in by[next(iter(by))][method]:
            items = [entry[method][tag] for entry in by.values()]
            recap = {}
            for field in ("mae_delta_sum_nt", "squared_delta_sum_nt2"):
                c = Counter(
                    "lower"
                    if r[field][1] < 0
                    else "higher"
                    if r[field][0] > 0
                    else "tie"
                    if r[field] == [0, 0]
                    else "unknown"
                    for r in items
                )
                recap[field] = {k: c[k] for k in ("lower", "higher", "tie", "unknown")}
            results[method][tag] = recap
    return results


def compute():
    design()
    old = dx.report()["by"]
    sample = trial_grid((a, t, c, c, None) for a, t, c in dx.refined.rows())
    by = {
        f"{z}_{b}": evaluate(rows, k, old[f"{z}_{b}"])
        for k, ((z, b), rows) in enumerate(zip(dx.TAG, sample, strict=True))
    }
    return dict(
        plan=PLAN,
        rows=dx.N,
        cells=dx.CELLS,
        by=by,
        counts=conclusion(by),
        execution_allowed=False,
        conditional_payout=False,
    )


def publish():
    require(not SEAL and not (BASE / "seal.json").exists(), "Benchmark frozen")
    doc = compute()
    save(BASE / "report.json", doc)
    card = dict(
        plan=PLAN, report=digest(BASE / "report.json"), execution_allowed=False, conditional_payout=False
    )
    save(BASE / "seal.json", card)
    print("SHA-256", digest(BASE / "seal.json"))
    return doc


def report():
    design()
    require(SEAL, "No cost comparison release")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["execution_allowed"] is False
        and card["conditional_payout"] is False,
        "Wrong benchmark report",
    )
    return read(BASE / "report.json", card["report"])


def verify():
    doc = report()
    require(doc == compute(), "Benchmark result changed")
    return doc


def bounds(item, z):
    return [100 * x / z / item["n"] for x in item["mae_delta_sum_nt"]] if item["n"] else None


def show(by, method, slot):
    print("Ошибки прогнозов в сравнении с расходами при неизменных резервах.")
    print(" TON  Лимит    Число      Разность MAE в п.п.")
    for z, b in dx.TAG:
        item = by[f"{z}_{b}"][method][slot]
        values = bounds(item, z)
        suffix = "нет данных" if values is None else f"[{values[0]:+7.3f}, {values[1]:+7.3f}]"
        print(f"{z / TON:5g} {b / 100:5g}% {item['n']:8}     {suffix}")
    print("Отрицательная разность соответствует меньшей ошибке прогноза.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--method", choices=dx.METHODS, default="half")
    parser.add_argument("--slots", choices=("all_eligible", *dx.CAPACITY), default="all_eligible")
    args = parser.parse_args()
    doc = verify() if args.verify else report()
    if args.json:
        print(encode(doc).decode(), end="")
    else:
        show(doc["by"], args.method, args.slots)


if __name__ == "__main__":
    main()
