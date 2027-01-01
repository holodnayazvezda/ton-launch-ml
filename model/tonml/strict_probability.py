"""First-minute diagnostic of whether a 1 TON quote can be evaluated under strict replay.

A simulated transaction may change later requests. This model predicts a refusal
to calculate a counterfactual path, not whether a real transaction will fill.
"""

from __future__ import annotations

import math
from hashlib import sha256
from pathlib import Path

from . import domain, entry_model, multihead
from .core import END, HOME, TON, encode, iso, read, require
from .market import market_inputs
from .score import compress
from .serving import boundary

BASE = HOME / "reliability"
PLAN = "7ff4a434aabc471fb5e70d928f9e645bc3af40de75dc950d41c5631ea9a52f74"
SEAL = "a3b97719c8d13d35592cde5291e04ab868519a8dff151b09b1be083e4b447c9f"
LABELS = ("miss", "tie", "slippage", "inventory", "unknown", "loss20", "moderate", "positive")
TAGS = ("constant", "bucket", "linear", "memory", "net", "context")
FEATURES = multihead.COLUMNS + ("log_reserve", "gap", "visible", "flat_loss")
COST = 6_967_256
CAP = 500
FINAL = domain.FINAL
SEEDS = (631, 2491)
WIDTH = 16
K = len(LABELS)
PROCESS = "ton-strict-replay-reliability-v1"


def design():
    d = read(BASE / "plan.json", PLAN)
    rg = d["regularization"]
    require(
        d["schema"] == "ton-reliability-v1"
        and d["population"] == 14315
        and d["n"] == 9886
        and d["stake"] == TON
        and d["clock"] == [60, 65, 245]
        and d["cost"] == COST == entry_model.c.COST
        and d["maturity"] == END
        and tuple(d["classes"]) == LABELS
        and tuple(d["variants"]) == TAGS
        and d["bps"] == CAP
        and d["inputs"]["domain"] == domain.SEAL
        and not d["execution_allowed"]
        and (rg["hidden"], tuple(rg["seeds"]), rg["linear_l2"], rg["hidden_l2"], rg["prior_mass"])
        == (WIDTH, SEEDS, 6, 14, 4),
        "Wrong strict evidence diagnostic",
    )
    return d


def before(x, s):
    """Price terms depend only on the registers visible before age 60."""
    eligible, a, b, credit, limits = entry_model.context(s, TON, ((105, 100),))
    require(
        eligible and not x["graduated_60s"] and not x["no_entry"],
        "An available minute quote is required",
    )
    needed, visible, blocked = limits[0]
    p = s["parameters"]
    units = a * credit // (b + credit)
    require(
        units > 0 and (units >= needed) == visible and p["base_fee_bps"] == x["base_fee_bps"],
        "Quote basis inconsistent",
    )
    net = ((b + credit) * units // a) * 10000 // (10000 + p["base_fee_bps"]) - TON - COST
    margin = 10000 * math.log(units * b * 105 / (a * TON * 100))
    terms = (math.log(b / TON), compress(margin), float(visible), compress(-net * 10000 / TON))
    group = 0 if x["buyers"] == 0 else 1 if x["buyers"] < 5 else 2
    slot = int(visible) * 6 + int(p["base_fee_bps"] == 300) * 3 + group
    return dict(
        raw=domain.vector(x, multihead.COLUMNS) + terms,
        visible=visible,
        blocked=blocked,
        slot=slot,
        net=net,
    )


def normalize(values, center, scale):
    result = tuple(
        max(-5.0, min(5.0, (v - m) / s)) for v, m, s in zip(values, center, scale, strict=True)
    )
    require(all(math.isfinite(v) for v in values), "Malformed reliability inputs")
    return result


def distribution(q, *, zeros=False):
    require(
        len(q) == K
        and all(
            type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1 and (zeros or v > 0) for v in q
        )
        and abs(math.fsum(q) - 1) < 1e-10,
        "Bad replay forecast",
    )
    return q


def softmax(z):
    offset = max(z)
    p = [math.exp(max(-500, v - offset)) for v in z]
    total = math.fsum(p)
    return distribution([v / total for v in p])


def project(member, features):
    def layer(row, x):
        return math.fsum(a * b for a, b in zip(row, x, strict=True))

    z = [m + layer(r, features) for m, r in zip(member["bias"], member["direct"], strict=True)]
    if member["hidden"]:
        h = [
            math.tanh(m + layer(r, features))
            for m, r in zip(member["center"], member["hidden"], strict=True)
        ]
        z = [v + layer(r, h) for v, r in zip(z, member["head"], strict=True)]
    return softmax(z)


def rates(observation, model, extra=None):
    if observation["blocked"]:
        return [1.0] + [0.0] * (K - 1)
    tag = model["tag"]
    if tag == "constant":
        return distribution(model["prior"])
    if tag == "bucket":
        return distribution(model["buckets"][observation["slot"]])
    raw = observation["raw"]
    if tag in ("memory", "context"):
        require(extra is not None and len(extra) == 16, "No dated participant inputs")
        raw = raw + tuple(extra)
    z = normalize(raw, model["center"], model["scale"])
    raw_predictions = [project(m, z) for m in model["members"]]
    return distribution([math.fsum(q) / len(q) for q in zip(*raw_predictions, strict=True)])


def summarize(p):
    distribution(p, zeros=True)
    under = math.fsum(p[1:])
    unknown = math.fsum(p[1:5])
    return dict(
        miss=p[0],
        entry=min(1.0, under),
        unresolved=min(1.0, unknown),
        known=math.fsum(p[5:]),
        unresolved_given_cap=min(1.0, unknown / under) if under > 0 else None,
        positive=p[-1],
        loss20=p[-3],
    )


def validate(model):
    tag = model["tag"]
    require(
        tag in TAGS
        and model["plan"] == PLAN
        and model["execution_allowed"] is False
        and type(model["cutoff"]) is int
        and model["latest"] <= model["cutoff"] <= FINAL
        and 0 < model["open"] <= model["fit_n"] <= 14315
        and tuple(model["labels"]) == LABELS,
        "Wrong replay model cohort or chronology",
    )
    distribution(model["prior"])
    if tag == "bucket":
        require(len(model["buckets"]) == 12, "Invalid reliability strata")
        for q in model["buckets"]:
            distribution(q)
    if tag in TAGS[:2]:
        return model
    n = len(FEATURES) + (16 if tag in ("context", "memory") else 0)
    require(
        len(model["scale"]) == len(model["center"]) == n
        and all(math.isfinite(v) for v in model["center"])
        and all(math.isfinite(v) and v > 0 for v in model["scale"]),
        "Bad reliability scaler",
    )
    units = WIDTH if tag in ("net", "context") else 0
    for m, seed in zip(model["members"], SEEDS if units else (0,), strict=True):
        require(m["seed"] == seed, "Changed initialization")
        for key, a, b in (
            ("bias", 1, K),
            ("direct", K, n),
            ("hidden", units, n),
            ("center", 1, units),
            ("head", K if units else 0, units),
        ):
            mat = [m[key]] if key in ("bias", "center") else m[key]
            require(
                len(mat) == a
                and all(len(row) == b and all(math.isfinite(x) for x in row) for row in mat),
                "Bad reliability layer",
            )
    return model


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "No reliability release")
    meta = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        meta["plan"] == PLAN and meta["execution_allowed"] is False and meta["candidate"] == "net",
        "Unregistered reliability report",
    )
    return folder, meta


def report(root=None):
    root, meta = release(root)
    return read(root / "report.json", meta["report"])


def load(root=None):
    design()
    root, meta = release(root)
    model = validate(read(root / "model.json", meta["model"]))
    require(
        model["tag"] == "net" and model["fit_n"] == 14315 and model["cutoff"] == FINAL,
        "Not the 1 TON final replay diagnostic",
    )
    return dict(model=model, pin=meta["model"], accepted=meta["selected"] == "net")


def forecast(prefix, bundle):
    boundary(prefix)
    x = market_inputs(prefix)
    s = entry_model.state(prefix)
    model = bundle["model"]
    require(
        x["t0"] >= model["cutoff"] and sha256(encode(model, pretty=True)).hexdigest() == bundle["pin"],
        "Premature or changed replay diagnostic",
    )
    row = dict(
        schema=PROCESS,
        jetton=x["jetton"],
        t0=x["t0"],
        prefix_sha256=sha256(encode(prefix)).hexdigest(),
        approach=model["tag"],
        accepted=bundle["accepted"],
        model_sha256=bundle["pin"],
        decision=iso(x["t0"] + 60),
        activation_cutoff=iso(model["cutoff"]),
        amount_nanoton=TON,
        cap_bps=CAP,
        fixed_cost_nanoton=COST,
        entry_age=65,
        exit_age=245,
        execution_allowed=False,
        verified_on_chain=False,
    )
    if x["no_entry"] or x["graduated_60s"] or not entry_model.c.eligible(s, TON):
        return dict(row, status="unavailable", probabilities=None, classes=None)
    obs = before(x, s)
    q = rates(obs, model)
    return dict(
        row,
        status="ok",
        probabilities=summarize(q),
        classes=dict(zip(LABELS, q, strict=True)),
        visible=obs["visible"],
        blocked=obs["blocked"],
    )
