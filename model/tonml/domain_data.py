"""Mature v3.1 and prior-generation risk sets, keyed by immutable master address."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

from . import domain as u
from . import ladder as m
from . import price_data as ds
from . import scenario_curve as c
from .core import END, encode, require
from .rolling_data import folds as calendar


def load():
    data = ds.load("plus_all")
    names = u.columns("flow")
    out = []
    for r in data:
        x = r["x"]
        s = r["state"]
        cohort = r["domain"]
        require(
            cohort in ("v31", *u.LEGACY)
            and (x["period"] == cohort if cohort != "v31" else x["period"] not in u.LEGACY)
            and x["available"] == x["t0"] + (END if cohort == "v31" else 1800)
            and all(c.eligible(s, size) for size in m.SIZES),
            "Bad eligibility or availability",
        )
        out.append(
            {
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
                        *names,
                        "reserve_ton",
                    )
                },
                "domain": cohort,
                "nets": c.batch(s, m.SIZES),
            }
        )
    require(
        len(out) == 22923 and sum(r["domain"] == "v31" for r in out) == 14315, "Changed cohort sizes"
    )
    return out


def signature(rows):
    return sha256(b"".join(map(encode, rows))).hexdigest()


def fit(rows, cutoff):
    return [r for r in rows if r["available"] <= cutoff]


def folds(rows):
    seen = set()
    for name, cutoff, test in calendar([r for r in rows if r["domain"] == "v31"]):
        train = fit(rows, cutoff)
        require(
            not seen.intersection(r["jetton"] for r in test)
            and max(r["available"] for r in train) <= cutoff <= min(r["t0"] for r in test),
            "Repeated validation or unready training labels",
        )
        seen.update(r["jetton"] for r in test)
        yield name, cutoff, train, test
    require(len(seen) == 9886, "Different validation draw")
    yield "final", u.FINAL, fit(rows, u.FINAL), []


def metadata(rows, tag, cutoff):
    latest = max(r["available"] for r in rows)
    require(
        latest <= cutoff and len(rows) == len(set(r["jetton"] for r in rows)),
        "Immature or overlapping labels",
    )
    weights = [u.age_weight(tag, cutoff, r["t0"]) for r in rows]
    return dict(
        plan=u.PLAN,
        factory=m.FACTORY,
        tag=tag,
        cutoff=cutoff,
        fit_n=len(rows),
        columns=list(u.columns(tag)),
        domains=dict(Counter(r["domain"] for r in rows)),
        latest_available=latest,
        exposure=sum(weights),
        execution_allowed=False,
        keys_sha256=sha256(
            b"".join(encode([v["t0"], v["jetton"], v["available"]]) for v in rows)
        ).hexdigest(),
    )


def standard(train, tag):
    keys = u.columns(tag)
    raw = [u.vector(v, keys) for v in train]
    mu, sd = u.normalize(raw)
    return [m.normalize(x, mu, sd) for x in raw], mu, sd
