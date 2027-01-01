"""Shadow-only transfer of missing marked upside cells from older TON trajectories.

Reserve ratios, not foreign prices or event frequencies, are transferred. The
first minute determines whether each older example can support a missing cell.
"""

from __future__ import annotations

import math
from collections import Counter
from hashlib import sha256

from . import surface as m
from .core import HOME, TON, encode, iso, read, require

BASE = HOME / "donors"
PLAN = "6198672993cad98b871d051d4b3f69e253a377c07f3c3316b47463e599656c28"
SEAL = "5914febadb078c28795d0af282835aa0420b2cf9e6595ced42dc93e675fc68c6"
TAGS = ("half", "donor", "full_donor")
CELLS = (4, 5, 6, 7, 12, 13, 14, 15)
MAX = 8608


def design():
    spec = read(BASE / "plan.json", PLAN)
    require(
        spec["inputs"]["parent"] == m.SEAL
        and spec["inputs"]["projection"] == m.FIT
        and spec["inputs"]["network"] == m.risk.SEAL
        and spec["clock"] == [60, 65, 245]
        and tuple(spec["amounts"]) == m.SIZES
        and tuple(spec["classes"]) == CELLS
        and tuple(spec["methods"]) == TAGS
        and spec["anchor_amount"] == TON
        and spec["anchor_limit"] == m.AI
        and spec["min_relative_reserve"] == [108, 100]
        and tuple(spec["caps"]) == m.CAPS
        and spec["cost"] == m.COST
        and spec["execution_allowed"] is False,
        "Unsupported transfer study",
    )
    return spec


def parse_paths(book, cutoff):
    require(
        book["plan"] == PLAN
        and book["cutoff"] == cutoff
        and not book["execution_allowed"]
        and type(book["latest"]) is int
        and book["latest"] <= cutoff
        and 0 < len(book["atoms"]) <= book["n"] <= MAX,
        "Older deployments unavailable at this time",
    )
    atoms = []
    for raw in book["atoms"]:
        require(
            len(raw) == 4 and all(type(v) is int and v > 0 for v in raw), "Unusable donor trajectory"
        )
        entry, _, peak, end = raw
        require(peak >= max(entry, end) and end * 100 >= 108 * entry, "Ineligible donor")
        atoms.append(tuple(raw))
    return tuple(atoms)


def release():
    require(SEAL, "Unsealed transfer comparison")
    card = read(BASE / "seal.json", SEAL)
    require(
        card["plan"] == PLAN
        and card["execution_allowed"] is False
        and card["n"] == 9886
        and card["candidate"] == "donor",
        "Invalid transfer experiment",
    )
    return card


def report():
    return read(BASE / "report.json", release()["report"])


def load(*, history=None, expected=None):
    design()
    summary = release()
    donors = read(BASE / "support.json", summary["support"])
    paths = parse_paths(donors, m.j.o.p.CUTOFF)
    return dict(model=m.load(history=history, expected=expected), extra=paths, passes=summary["passed"])


def allocate(mass, probabilities, codes, share=0.5):
    """Weights on current atoms, extra masses, and unsupported and recovered neural mass."""
    baseline, lost = m.match(mass, probabilities, share)
    require(
        len(codes) <= MAX and all(type(i) is int and 0 <= i < m.K for i in codes), "Bad donor projection"
    )
    counts = Counter(c for c in codes if c in CELLS and not mass[c] and probabilities[c])
    if not counts or not share:
        return baseline, (0.0,) * len(codes), lost, 0.0
    recovered = math.fsum(probabilities[i] for i in counts)
    common = math.fsum(p for i, p in enumerate(probabilities) if mass[i] or i in counts)
    total = math.fsum(mass)
    factors = tuple(
        (1 - share) / total + share * p / (common * v) if v else 0.0
        for v, p in zip(mass, probabilities, strict=True)
    )
    extra = tuple(share * probabilities[c] / (common * counts[c]) if c in counts else 0.0 for c in codes)
    require(
        abs(math.fsum(v * f for v, f in zip(mass, factors, strict=True)) + math.fsum(extra) - 1) < 1e-10
        and 0 <= recovered <= lost + 1e-12
        and all(v >= 0 for v in extra),
        "Unconserved donor mass",
    )
    return factors, extra, max(0.0, 1 - common), recovered


def transfer(model, x, s, hist, extra):
    ctx = m.j.o.context(s, TON)
    require(ctx[-2], "No 1 TON quote")
    paths = model["support"]
    w, bias, near = m.j.o.p.mix(model["trees"], x, len(paths), model["pseudo"])
    cache = {}

    def classify(atom):
        if atom not in cache:
            cache[atom] = m.anchor(m.j.code(ctx, atom))
        return cache[atom]

    counts = [0.0] * m.K
    for atom, p in zip(paths, w, strict=True):
        counts[classify(atom)] += p
    require(abs(math.fsum(counts) + 2 * bias - 1) < 1e-10, "Contemporary probability mass changed")
    factors, updated, lost, recovered = allocate(counts, hist, tuple(map(classify, extra)))
    add = [(a, p) for a, p in zip(extra, updated, strict=True) if p]
    posterior = [v * factors[classify(a)] for a, v in zip(paths, w, strict=True)]
    return dict(
        paths=[*paths, *(a for a, _ in add)],
        posterior=[*posterior, *(p for _, p in add)],
        near=near,
        n=len(add),
        extra=math.fsum(updated),
        lost=lost,
        recovered=recovered,
    )


def forecast(prefix, bundle, *, amounts=m.SIZES, caps=m.LIMITS):
    m.boundary(prefix)
    limits = m.requests(amounts, caps)
    x = m.market_inputs(prefix)
    s = m.j.o.em.state(prefix)
    model = bundle["model"]
    q = m.risk.forecast(prefix, model["net"])
    require(
        q["prefix_sha256"] == sha256(encode(prefix)).hexdigest()
        and q["jetton"] == x["jetton"]
        and not q["execution_allowed"]
        and q["amount_nanoton"] == TON
        and q["cap_bps"] == m.AI,
        "Changed reference forecast",
    )
    result = dict(
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=q["prefix_sha256"],
        schema="ton-price-donors-1",
        method="donor",
        decision=iso(x["t0"] + 60),
        version={**m.pins(model), "donor_seal": SEAL, "donor_plan": PLAN},
        anchor_history=q.get("history"),
        age_entry=65,
        age_exit=245,
        cost_nanoton=m.COST,
        criterion=bundle["passes"],
        execution_allowed=False,
        verified_on_chain=False,
    )
    if q["status"] != "ok":
        return dict(**result, status="unavailable", amounts=[], reason=q["reason"])
    require(x["jetton"] not in model["forest"]["jettons"], "Duplicate training master")
    paths = transfer(model["forest"], x, s, q["hist"], bundle["extra"])
    return dict(
        **result,
        status="ok",
        unsupported_target_mass=paths["lost"],
        recovered_mass=paths["recovered"],
        donor_paths=paths["n"],
        donor_probability=paths["extra"],
        amounts=[
            m.quote(s, z, limits, paths["paths"], paths["posterior"], paths["near"]) for z in amounts
        ],
    )
