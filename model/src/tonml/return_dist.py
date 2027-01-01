"""Full conditional net distributions for projected TON quotes. No wallet access or order API."""

from __future__ import annotations

import argparse
import math
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256

from . import surface as surface
from .core import HOME, TON, encode, iso, read, require

BASE = HOME / "return_dist"
PLAN = "a48a22c2db0a37a661ee10cd0f1af40465c54da7d30246f560da3cc1b4853455"
SEAL = "8d256fbe2abf10bb8d91973070e4f9617ec968d0e4f69812fbad8ea6cc54ee4c"
SIZES = surface.SIZES
LIMITS = surface.LIMITS
CAPS = surface.CAPS
COST = surface.COST
REFUSAL = 388735
QUANTILES = (0.05, 0.5, 0.95)
SCHEMA = "ton-return-dist-1"


def design():
    doc = read(BASE / "plan.json", PLAN)
    require(
        doc["schema"] == SCHEMA
        and doc["pins"]["surface"] == surface.SEAL
        and doc["pins"]["fit"] == surface.FIT
        and tuple(doc["amounts_nt"]) == SIZES
        and tuple(doc["caps_bps"]) == CAPS
        and doc["clock_s"] == [60, 65, 245]
        and doc["pair_cost_nt"] == COST
        and doc["refusal_stress_nt"] == REFUSAL
        and doc["miss_nt"] == 0
        and doc["methods"] == ["forest", "half"]
        and doc["n"] == 9886
        and doc["execution_allowed"] is False,
        "Incorrect terminal-return design",
    )
    return doc


def load(*, history=None, expected=None, no_memory=False):
    design()
    return surface.load(history=history, expected=expected, no_memory=no_memory)


def quantile_levels(values):
    require(
        isinstance(values, (list, tuple))
        and 0 < len(values) <= 25
        and all(type(x) in (float, int) and math.isfinite(x) and 0 < x < 1 for x in values)
        and all(a < b for a, b in zip(values, values[1:])),
        "Use strictly increasing quantiles in (0,1)",
    )
    return tuple(values)


def summarize(known, missed, unmarked, size, quantiles=QUANTILES):
    """Known input contains only eligible, marked entries. A miss adds an atom at zero."""
    levels = quantile_levels(quantiles)
    require(
        all(type(k) is int and k > -(size + COST) for k in known)
        and all(math.isfinite(v) and v >= 0 for v in (missed, unmarked, *known.values())),
        "Bad scenario",
    )
    marked = math.fsum(known.values())
    total = math.fsum([marked, missed, unmarked])
    require(abs(total - 1) < 1e-10, "Distribution missing mass")
    known_mass = (marked + missed) / total
    open_mass = unmarked / total
    cash = {k: v / total for k, v in known.items() if v}
    if missed:
        cash[0] = cash.get(0, 0.0) + missed / total
    amounts = sorted(cash)
    cumulative = []
    weight = 0.0
    for k in amounts:
        weight += cash[k]
        cumulative.append(weight)

    def inverse(u):
        if not amounts:
            return None
        return amounts[min(len(amounts) - 1, bisect_left(cumulative, u))]

    # Missing outcomes can lie on either side of every finite quote.
    central = [inverse(q * known_mass) for q in levels]
    bounds = [
        [None if q <= open_mass else inverse(q - open_mass), inverse(q) if q <= known_mass else None]
        for q in levels
    ]
    mean = math.fsum(v * cash[v] for v in cash)
    return dict(
        p_miss=missed / total,
        p_marked=marked / total,
        p_unmarked=open_mass,
        p_positive=math.fsum(p for v, p in cash.items() if v > 0),
        p_up20=math.fsum(p for v, p in cash.items() if 5 * v >= size),
        known_mean_nt=mean / known_mass if known_mass else None,
        known_quantiles_nt=central,
        bounds_nt=bounds,
        loss_stress_mean_nt=mean - open_mass * (size + COST),
        refusal_known_mean_nt=(mean - missed / total * REFUSAL) / known_mass if known_mass else None,
    )


def quote(s, size, caps, paths, posterior, near, quantiles=QUANTILES):
    """A single forecast law, distinct missing-exit and no-entry mass at each price."""
    ctx = surface.j.o.context(s, size, caps)
    info = dict(amount_nanoton=size, eligible=ctx[-2], verified_grid_amount=size in SIZES)
    if not ctx[-2]:
        return dict(**info, limits=[])
    n = len(caps)
    grouped = [defaultdict(float) for _ in range(n + 1)]
    powers = [0.0] * (n + 1)
    local = [0] * (n + 1)
    nearby20 = [0] * (n + 1)
    cache = {}
    for i, (atom, p) in enumerate(zip(paths, posterior, strict=True)):
        if atom not in cache:
            units, out = surface.j.o.project(ctx, atom)
            cache[atom] = (surface.j.band(ctx, units), out)
        j, v = cache[atom]
        grouped[j][v] += p
        powers[j] += p * p
        if p > 0 and i in near:
            local[j] += 1
            nearby20[j] += int(v is not None and 5 * v >= size)
    limits = []
    known = defaultdict(float)
    opened = 0.0
    power = 0.0
    for j, ((a, b), (units, now, blocked)) in enumerate(zip(caps, ctx[-1], strict=True)):
        for v, p in grouped[j].items():
            if v is None:
                opened += p
            else:
                known[v] += p
        misses = math.fsum(v for later in grouped[j + 1 :] for v in later.values())
        result = summarize(known, misses, opened, size, quantiles)
        accepted = math.fsum(known.values()) + opened
        power += powers[j]
        require(not blocked or accepted == 0, "Impossible entry")
        support = dict(
            effective=accepted * accepted / power if power else 0.0,
            nearby=sum(local[: j + 1]),
            nearby20=sum(nearby20[: j + 1]),
        )
        limits.append(
            dict(
                ratio=[a, b],
                minimum_raw=units,
                snapshot_passes=now,
                blocked=blocked,
                support=support,
                thin=support["effective"] < 50 or support["nearby20"] < 5,
                verified_grid=size in SIZES and any(a * d == b * c for c, d in LIMITS),
                **result,
            )
        )
    return dict(**info, limits=limits)


def forecast(prefix, bundle, *, amounts=SIZES, caps=LIMITS, quantiles=QUANTILES):
    """Quantiles of net P&L in integer nanotons, conditional on known outcomes including price misses."""
    surface.boundary(prefix)
    limits = surface.requests(amounts, caps)
    qs = quantile_levels(quantiles)
    x = surface.market_inputs(prefix)
    s = surface.j.o.em.state(prefix)
    plain = isinstance(bundle["net"], surface.pn.Bundle)
    if plain:
        require(bundle["net"].tag == "plain" and not bundle["passed"], "Unknown network")
    base = (surface.pn if plain else surface.risk).forecast(prefix, bundle["net"])
    require(
        base["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and base["jetton"] == x["jetton"]
        and not base["execution_allowed"]
        and base["amount_nanoton"] == TON
        and base["cap_bps"] == surface.AI,
        "Different anchor",
    )
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=base["prefix_sha256"],
        schema=SCHEMA,
        method="no_memory" if plain else "half",
        decision=iso(x["t0"] + 60),
        version=dict(**surface.pins(bundle), distribution_plan=PLAN, distribution_seal=SEAL or None),
        age_entry=65,
        age_exit=245,
        cost_nanoton=COST,
        miss_cost_nanoton=0,
        refusal_stress_nanoton=REFUSAL,
        quantiles=list(qs),
        anchor_nanoton=TON,
        anchor_bps=surface.AI,
        anchor_history=base.get("history"),
        surface_criterion=bundle["passed"],
        execution_allowed=False,
        verified_on_chain=False,
    )
    if base["status"] != "ok":
        return dict(**result, status="unavailable", amounts=[], reason=base["reason"])
    model = bundle["forest"]
    require(x["jetton"] not in model["jettons"], "Training token cannot be fresh")
    posterior, near, excluded = surface.weights(model, x, s, base["hist"])
    rows = [quote(s, z, limits, model["support"], posterior, near, qs) for z in amounts]
    return dict(**result, status="ok", unsupported_target_mass=excluded, amounts=rows)


def projection(pin):
    import gzip
    import json

    from .core import digest

    path = BASE / "audit.json.gz"
    require(
        path.resolve() == path and path.stat().st_size <= 20_000_000 and digest(path) == pin,
        "Modified validation data",
    )
    with gzip.open(path, "rb") as stream:
        raw = stream.read(32_000_001)
    require(len(raw) <= 32_000_000, "Oversized validation data")
    return json.loads(raw)


def manifest():
    design()
    require(SEAL, "Unsealed distribution study")
    doc = read(BASE / "seal.json", SEAL)
    require(
        doc["plan"] == PLAN and doc["surface"] == surface.SEAL and doc["execution_allowed"] is False,
        "Changed observation or prediction model",
    )
    return doc


def report():
    return read(BASE / "report.json", manifest()["report"])


def verify(*, sources=False):
    from . import return_dist_assess as assess

    run = report()
    table = projection(manifest()["projection"])
    if sources:
        from . import return_dist_fit as fit

        require(fit.reconstruct(progress=False) == table, "Held full-value replay differs")
    require(assess.summary(table) == run, "Distribution study changed")
    return run


def show(doc):
    print("Historical TON estimates only. No wallet execution.")
    print("Score                forest       half      delta        95% block interval")
    for k in ("score", "crps", "brier_unmarked", "loss_stress", "refusal_stress"):
        p = doc["paired"][k]
        x = doc["primary"]
        print(
            f"{k:18} {x['forest'][k]:.7f} {x['half'][k]:.7f} {p['delta']:+.7f}   [{p['q025']:+.7f}, {p['q975']:+.7f}]"
        )
    print("Conditional mean ROI, predicted and observed; coverage of 5–95% quantiles")
    for m in ("forest", "half"):
        g = doc["primary"][m]
        print(f"{m:18} {g['known_mean']:+.4%} {g['known_observed']:+.4%} {g['known_coverage90']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", action="store_true", help="Reconstruct all seven historical projection forests"
    )
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    opts = parser.parse_args()
    result = verify(sources=opts.sources)
    if opts.json:
        print(encode(result).decode(), end="")
    else:
        show(result)


if __name__ == "__main__":
    main()
