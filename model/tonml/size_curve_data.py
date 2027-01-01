"""Keep entire launches together. Separate training sizes from reserved evaluations."""

from __future__ import annotations

from hashlib import sha256

from . import domain as u
from . import domain_data as ds
from . import price_data as pd
from . import scenario_curve as c
from . import size_curve as sc
from .core import END, encode, iso, require


def observation(source, *, audit=False):
    x, s = source["x"], source["state"]
    origin = source["domain"]
    require(
        x["jetton"] == s["jetton"]
        and x["t0"] == s["t0"]
        and origin in ("v31", *sc.LEGACY)
        and x["available"] == x["t0"] + (END if origin == "v31" else 1800)
        and x["eligible"]
        and all(c.eligible(s, stake) for stake in sc.m.SIZES)
        and x["base_fee_bps"] == s["parameters"]["base_fee_bps"],
        "Size state or membership mismatch",
    )
    amounts = sc.SIZES + (sc.BETWEEN if origin == "v31" else ())
    order = c.batch(s, amounts)
    active = tuple(c.eligible(s, stake) for stake in amounts)
    if audit:
        for i, size in enumerate(amounts):
            label = c.evaluate(s, size)
            require(
                label["net_main"] == order[i] and active[i] == bool(label["eligible"]),
                "Scenario and accounting disagree",
            )
            if size in sc.p.SIZES:
                for k in sc.m.LEVELS:
                    require(
                        source["y"][sc.p.column(size, k)] == int(sc.p.observed(order[i], size, k)),
                        "Different historical outcome",
                    )
    return dict(
        **{
            k: x[k]
            for k in (
                "period",
                "jetton",
                "t0",
                "available",
                "eligible",
                "no_entry",
                "graduated_60s",
                *sc.COLUMNS,
                "reserve_ton",
            )
        },
        domain=origin,
        nets=tuple(order[: len(sc.SIZES)]),
        offered=active[: len(sc.SIZES)],
        extra=tuple(order[len(sc.SIZES) :]),
        extra_offered=active[len(sc.SIZES) :],
    )


def load(*, audit=False):
    doc = sc.design()
    rows = [observation(x, audit=audit) for x in pd.load("plus_all")]
    require(
        len(rows) == doc["n"]
        and len({x["jetton"] for x in rows}) == len(rows)
        and sum(x["domain"] == "v31" for x in rows) == 14315,
        "Unexpected size roster",
    )
    return rows


def training(row):
    return {k: v for k, v in row.items() if k not in ("extra", "extra_offered")}


def folds(rows):
    for name, start, train, test in ds.folds(rows):
        yield name, start, [training(t) for t in train], test


def hits(v, size, grid):
    return tuple(int(sc.p.observed(v, size, k)) for k in grid)


def observed(row):
    return dict(
        zip(
            sc.SIZES + sc.BETWEEN,
            zip(row["offered"] + row["extra_offered"], row["nets"] + row["extra"], strict=True),
            strict=True,
        )
    )


def metadata(fit, cutoff, tag):
    require(
        fit and all(set(x).isdisjoint(("extra", "extra_offered")) for x in fit),
        "Reserved size outcomes must not enter fit()",
    )
    info = ds.metadata(fit, "flow", cutoff)
    grid = sc.levels(tag)
    support = []
    for i, amount in enumerate(sc.SIZES):
        nets = [x["nets"][i] for x in fit if x["offered"][i]]
        known = [v for v in nets if v is not None]
        count = [sum(sc.p.observed(v, amount, k) for v in known) for k in grid]
        support.append(dict(size=amount, eligible=len(nets), known=len(known), hits=count))
    mu, sd = u.normalize([u.vector(x, sc.COLUMNS) for x in fit])
    info.update(
        plan=sc.PLAN,
        base=u.SEAL,
        tag=tag,
        columns=sc.columns(tag),
        sizes=list(sc.SIZES),
        center=mu,
        scale=sd,
        support=support,
        outcome_sha256=sha256(b"".join(encode([x["offered"], x["nets"]]) for x in fit)).hexdigest(),
    )
    return info


def progress(name, model, n):
    return dict(
        period=name,
        method=model["tag"],
        fit_n=model["fit_n"],
        valid=n,
        dimensions=len(model["columns"]),
        steps=len(model["steps"]),
        domains=model["domains"],
        start=iso(model["cutoff"]),
        last_outcome=iso(model["latest_available"]),
        iterations=model["iterations"],
        gradient=model["max_gradient"],
        amounts=model["sizes"],
        joint_exposure=model["exposure"],
        launches=model["keys_sha256"],
        execution_allowed=False,
    )
