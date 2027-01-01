"""Audit new conditional means against each identity and every archived positive subgroup."""

from __future__ import annotations

import json
from hashlib import sha256
from math import fsum

from . import return_dist_grid_execution as study
from . import surface_crosscheck as audit
from .core import TON, digest, require

a = study.A


def archive():
    card = a.release()
    file = a.BASE / "audit.json.gz"
    require(
        file.is_file() and not file.is_symlink() and digest(file) == card["archive"],
        "Changed prior archive",
    )
    raw = study.unzip(file, 180_000_000)
    require(sha256(raw).hexdigest() == card["table"], "Changed forecast signatures")
    doc = json.loads(raw)
    require(
        doc["plan"] == a.PLAN
        and tuple(doc["fields"]) == a.COLUMNS
        and doc["execution_allowed"] is False,
        "Prior audit structure differs",
    )
    return doc


def nominal(state):
    """Match the original, mechanical post-observation quote, including free non-admission."""
    cells = []
    for z in study.SIZES:
        observed = audit.observed(state, z)
        if observed is None:
            cells.extend([None] * 3)
            continue
        band, amount = observed
        cells.extend((k >= band, amount if k >= band else 0) for k in range(3))
    return cells


def membership(r):
    scopes = {}
    eligible = [j for j, x in enumerate(r.half) if x is not None]
    for j in eligible:
        left, right = r.half[j] > 0, r.donor[j] > 0
        tags = tuple(
            v
            for v, yes in zip(
                a.SIGN,
                (left, right, left and right, right and not left, left and not right),
                strict=True,
            )
            if yes
        )
        for tag in ("grid", "main", "anchor"):
            if (tag == "main" and study.TAG[j][0] == TON) or (
                tag == "anchor" and j != study.refined.ANCHOR
            ):
                continue
            scopes.setdefault(tag, []).append(j)
            for name in tags:
                scopes.setdefault(tag + "." + name, []).append(j)
    return scopes


def confirm(records):
    doc = archive()
    early = {a.checksum(s["jetton"]): s for s in study.g.surface.j.o.c.rows()}
    totals = [[0, 0.0, 0.0, 0.0] for _ in study.TAG]
    checks = 0
    values = [0, 0]
    hits = [0, 0]
    k = study.refined.ANCHOR
    for r, old in zip(records, doc["records"], strict=True):
        groups = membership(r)
        require(tuple(old[:4]) == r[:4] and set(groups) == set(old[-1]), "Different historical groups")
        state = early.pop(r.key)
        require(state["t0"] == r.t0, "Historical forecast clock mismatch")
        quotes = nominal(state)
        for j, (z, _) in enumerate(study.TAG):
            require((r.half[j] is None) == (quotes[j] is None), "Nominal eligibility changed")
            if quotes[j] is None:
                continue
            item = totals[j]
            item[0] += 1
            item[1] += r.half[j]
            item[2] += r.donor[j]
            item[3] += (quotes[j][1] or 0) / z
            if j == k:
                for m, mu in enumerate((r.half[j], r.donor[j])):
                    if mu > 0:
                        require(quotes[j][1] is not None, "Original positive anchor quote missing")
                        hits[m] += 1
                        values[m] += quotes[j][1]
        for name, ids in groups.items():
            n, entered, unknown, entries = old[-1][name]
            require(
                n == len(ids)
                and sum(quotes[j][0] for j in ids) == entered
                and sum(quotes[j][1] is None for j in ids) == unknown,
                "Earlier cohort or coverage changed",
            )
            actual = fsum((quotes[j][1] or 0) / study.TAG[j][0] for j in ids) / n
            for estimated, recorded in zip((r.half, r.donor), entries, strict=True):
                mu = fsum(estimated[j] for j in ids) / n
                require(
                    abs(mu - recorded[a.IX["pre_mean"]]) < 1e-10
                    and abs(actual - recorded[a.IX["known_observed"]]) < 1e-10,
                    "Earlier mean or nominal quote changed",
                )
            checks += 1
    for (z, b), (n, first, second, observed) in zip(study.TAG, totals, strict=True):
        total, measure = doc["grids"][f"{z}_{b}"]
        require(
            n == total
            and all(
                abs(sum_est / n - vector[a.IX["pre_mean"]]) < 1e-10
                and abs(observed / n - vector[a.IX["known_observed"]]) < 1e-10
                for sum_est, vector in zip((first, second), measure, strict=True)
            ),
            "Per-size and cap means or quote sums changed",
        )
    require(hits == [583, 598] and values == [22864332272, 23884272568], "Different 1 TON at +5% cohort")
    return dict(subgroups=checks, grids=len(totals), n=hits, nominal_nt=values)
