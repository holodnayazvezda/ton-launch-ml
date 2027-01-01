"""An isolated conditional downside correction for the frozen 1 TON price_net.

Only the split of known nonpositive mass inside each entry side may change.
Inference uses arithmetic, three small boosted ensembles, and no scientific runtime.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from . import price_net as pn
from .core import END, TON, digest, read, require
from .score import compress, logistic

BASE = pn.BASE / "risk"
PLAN = "f31069dbb9adf60b877f596ab07da026bd8b483c44b057dc1ceb9e4d63c5d25a"
SEAL = "864fd7324705c61f48f0c47e48e8c9df14111134e9382ee315147a5c9db7e362"
WEIGHT = 0.75
SEEDS = (280033, 280037, 280039)
ROUNDS = 96
SIZE = 1 + 2 * 6
DEPTH = 3
INVENTORY = (
    "side_accepted",
    "status_changed",
    "snapshot_passes",
    "cap_slack_bps",
    "assumed_price_bps",
    "margin_no_sale",
    "margin_all_sale",
    "needed_supply_share",
    "needed_outflow_ton",
    "top_sale_margin",
    "top2_sale_margin",
    "issuer_sale_margin",
    "early_sale_margin",
    "late_sale_margin",
    "outside_sale_margin",
    "top_needed_ratio",
    "issuer_needed_ratio",
    "fresh_needed_ratio",
    "partial_needed_ratio",
    "top_has_sold",
    "top_first_age",
    "top_last_age",
    "top_profit_ton",
    "issuer_profit_ton",
    "holders_in_profit_share",
    "concentration",
    "negative_inventory",
    "sell_idle",
    "sell_last5",
    "buy_last5",
    "matched_exit_share",
    "outside_holders",
)
COLUMNS = (*pn.FLOW, *INVENTORY, *("is_" + v for v in pn.domain.LEGACY))


def design():
    doc = read(BASE / "plan.json", PLAN)
    refs = doc["inputs"]
    opts = doc["fit"]
    require(
        doc["schema"] == "ton-price-net-risk-1"
        and doc["execution_allowed"] is False
        and doc["offline_only"] is True
        and doc["clock"] == [60, 65, 245]
        and doc["cap_bps"] == pn.CAP
        and doc["amount"] == TON
        and doc["cost"] == pn.COST
        and doc["purge"] == END
        and doc["legacy_purge"] == 1800
        and tuple(doc["inventory"]) == INVENTORY
        and tuple(doc["market"]) == pn.FLOW
        and refs["price_net"] == pn.SEAL
        and refs["base_plan"] == pn.PLAN
        and refs["curve"] == pn.curve.TAPE_SHA
        and opts["weight_boost"] == WEIGHT
        and tuple(opts["seeds"]) == SEEDS
        and opts["max_iter"] == ROUNDS
        and opts["max_depth"] == DEPTH
        and 2 * opts["max_leaf_nodes"] - 1 == SIZE,
        "Unregistered conditional downside study",
    )
    return doc


class Position(NamedTuple):
    balance: int
    first: int
    last: int
    sold: bool
    cash: int


def holders(launch, events):
    """Use only the observed local trades. Transfers between wallets are not observed."""
    fee = pn.FEE + launch["parameters"]["base_fee_bps"]
    owners = {}
    negative = buy5 = sell5 = 0
    prev = last_sell = -1
    for e in events:
        age = e["event_utc"] - launch["activation_utc"]
        require(
            type(age) is int
            and 0 <= age < 60
            and age >= prev
            and e.get("age_seconds", age) == age
            and e["side"] in ("buy", "sell"),
            "Invalid first-minute inventory",
        )
        prev = age
        key = e["trader"].upper()
        q, u = e["quote_nanoton"], e["jetton_raw"]
        require(type(q) is type(u) is int and min(q, u) > 0, "Invalid hypothetical units")
        old = owners.get(key, Position(0, 60, -1, False, 0))
        if e["side"] == "buy":
            pos = Position(
                old.balance + u,
                min(old.first, age),
                age,
                old.sold,
                old.cash - (q * fee + pn.FEE - 1) // pn.FEE,
            )
            if age >= 55:
                buy5 += q
        else:
            pos = Position(old.balance - u, old.first, age, True, old.cash + q)
            last_sell = age
            if age >= 55:
                sell5 += q
        negative += pos.balance < 0
        owners[key] = pos
    return owners, negative, 59 - last_sell, sell5 / TON, buy5 / TON


class Scenario(NamedTuple):
    x: int
    y: int
    credit: int
    fee: int
    supply: int
    units: int

    def removed(self, d):
        """A simultaneous hypothetical sale, clamped to existing supply."""
        d = min(self.supply, max(0, d))
        return self.y * d // (self.x + d)

    def margin(self, d):
        """Positive when net would be strictly above -20%, at this indicative entry quantity."""
        d = min(self.supply, max(0, d))
        gross = (self.y - self.removed(d) + self.credit) * self.units // (self.x + d)
        return gross * pn.FEE // self.fee - TON - pn.COST + TON // 5

    def needed(self):
        if self.margin(0) <= 0:
            return 0
        if self.margin(self.supply) > 0:
            return self.supply + 1
        left, right = 0, self.supply
        while right - left > 1:
            mid = (left + right) // 2
            if self.margin(mid) <= 0:
                right = mid
            else:
                left = mid
        return right


def stress(owners, issuer, scenario, passed, instant, now, extra):
    def size(key):
        return max(0, owners[key].balance) if key in owners else 0

    def liquidation(key):
        if key not in owners:
            return 0
        return scenario.removed(size(key)) * pn.FEE // scenario.fee + owners[key].cash

    supply = scenario.supply
    ordered = sorted((key for key, v in owners.items() if v.balance > 0), key=size, reverse=True)
    top = ordered[0] if ordered else None
    primary = owners.get(top, Position(0, 60, 60, False, 0))
    total = sum(map(size, ordered))
    first = sum(size(k) for k in ordered if owners[k].first < 15)
    late = sum(size(k) for k in ordered if owners[k].first >= 45)
    outside = sum(size(k) for k in ordered if k != issuer)
    partial = sum(size(k) for k in ordered if owners[k].sold)
    profitable = sum(size(k) for k in ordered if liquidation(k) > 0)
    removed = scenario.needed()

    def fraction(d):
        return min(50, d / max(1, removed))

    def margin(d):
        return scenario.margin(d) / TON

    negative, idle, sell5, buy5 = extra
    return (
        int(passed),
        int(passed != now),
        int(now),
        pn.FEE * math.log(instant * scenario.y * (pn.FEE + pn.CAP) / (TON * scenario.x * pn.FEE)),
        pn.FEE * math.log(TON * scenario.x / (scenario.units * scenario.y)),
        margin(0),
        margin(supply),
        removed / max(1, supply) if removed <= supply else 2.0,
        scenario.removed(removed) / TON if removed <= supply else scenario.removed(supply) / TON + 1,
        margin(size(top)),
        margin(sum(map(size, ordered[:2]))),
        margin(size(issuer)),
        margin(first),
        margin(late),
        margin(outside),
        fraction(size(top)),
        fraction(size(issuer)),
        fraction(late),
        fraction(partial),
        int(primary.sold),
        primary.first,
        primary.last,
        liquidation(top) / TON,
        liquidation(issuer) / TON,
        profitable / max(1, total),
        sum(size(k) ** 2 for k in ordered) / max(1, total**2),
        negative,
        idle,
        sell5,
        buy5,
        sum(v.sold and v.first < 60 for v in owners.values())
        / max(1, sum(v.first < 60 for v in owners.values())),
        sum(k != issuer for k in ordered),
    )


def features(launch, events, x, source="v31"):
    """Build both hypothetical branches before any actual outcome is considered."""
    require(
        source in ("v31", *pn.domain.LEGACY) and x["t0"] == launch["activation_utc"],
        "Mismatched first minute or version",
    )
    end = events[-1] if events else {}
    p = launch["parameters"]
    state = {
        "parameters": p,
        "r60": end.get("raised_funds_nanoton", 0),
        "s60": end.get("circulating_supply_raw", 0),
        "graduated_60s": int(bool(end.get("graduated", False))),
    }
    ctx = pn.joint.o.context(state, TON)
    mask, _, _, instant = pn.bounds(ctx)
    low, now, _ = ctx[-1][pn.joint.MAIN]
    owners, *extra = holders(launch, events)
    require(sum(v.balance for v in owners.values()) == state["s60"], "Changed local holdings")
    issuer = launch["request_sender"].upper()
    primary = pn.domain.vector(x, pn.FLOW)
    versions = tuple(float(source == g) for g in pn.domain.LEGACY)
    result = []
    for passed in (True, False):
        units = max(instant, low) if passed else max(1, min(instant, low - 1))
        case = Scenario(*ctx[2:6], state["s60"], units)
        values = stress(owners, issuer, case, passed, instant, now, extra)
        z = (*primary, *map(compress, values), *versions)
        require(len(z) == len(COLUMNS) and all(map(math.isfinite, z)), "Changed inventory projection")
        result.append(z)
    return tuple(result), mask


def validate(model):
    require(
        model["plan"] == PLAN
        and model["base"] == pn.SEAL
        and model["latest_available"] <= model["cutoff"] <= pn.domain.FINAL
        and model["execution_allowed"] is False
        and model["offline_only"] is True
        and model["fit_n"] == sum(model["sides"])
        and 0 < model["fit_n"] <= model["all_n"] <= 22923
        and tuple(model["columns"]) == COLUMNS
        and len(model["sides"]) == 2,
        "Incorrect conditional training cohort",
    )
    for member, seed in zip(model["members"], SEEDS, strict=True):
        require(
            member["seed"] == seed and math.isfinite(member["bias"]) and len(member["trees"]) == ROUNDS,
            "Unregistered boosted member",
        )
        for tree in member["trees"]:
            require(1 <= len(tree) <= SIZE, "Oversized risk tree")
            seen = {0: 0}
            for i, node in enumerate(tree):
                require(i in seen and len(node) in (1, 4), "Malformed conditional node")
                if len(node) == 1:
                    require(type(node[0]) in (float, int) and math.isfinite(node[0]), "Invalid leaf")
                else:
                    j, threshold, left, right = node
                    require(
                        type(j) is int
                        and 0 <= j < len(COLUMNS)
                        and math.isfinite(threshold)
                        and type(left) is type(right) is int
                        and i < left < right < len(tree)
                        and left not in seen
                        and right not in seen
                        and seen[i] < DEPTH,
                        "Incorrect tree geometry",
                    )
                    seen[left] = seen[right] = seen[i] + 1
    return model


def leaf(tree, z):
    i = 0
    for _ in range(DEPTH + 1):
        node = tree[i]
        if len(node) == 1:
            return node[0]
        j, threshold, left, right = node
        i = left if z[j] <= threshold else right
    raise ValueError("Exceeded depth of risk estimator")


def member_score(member, z):
    total = member["bias"]
    for tree in member["trees"]:
        total += leaf(tree, z)
    return logistic(total)


def score(model, z):
    require(len(z) == len(COLUMNS) and all(map(math.isfinite, z)), "Bad risk predictors")
    return math.fsum(member_score(m, z) for m in model["members"]) / len(SEEDS)


def correct(hist, rates, mask):
    """Apply the only permitted change inside known nonpositive mass on each side."""
    require(
        len(hist) == len(mask) == 16
        and len(rates) == 2
        and abs(math.fsum(hist) - 1) <= 1e-12
        and all(0 <= p <= 1 for p in (*hist, *rates))
        and all(ok or v == 0 for ok, v in zip(mask, hist, strict=True)),
        "Invalid input distribution or mask",
    )
    out = list(hist)
    for i, rate in zip((1, 9), rates, strict=True):
        total = hist[i] + hist[i + 1]
        if total and mask[i] and mask[i + 1]:
            q = (1 - WEIGHT) * hist[i] / total + WEIGHT * rate
            out[i] = total * q
            out[i + 1] = total - out[i]
    return tuple(out)


def evaluate(model, features, hist, mask):
    rates = tuple(score(model, z) for z in features)
    return correct(hist, rates, mask)


def release(root=None):
    folder = BASE if root is None else Path(root).resolve()
    require(folder != BASE or SEAL, "Unsealed downside study")
    doc = read(folder / "seal.json", SEAL if folder == BASE else None)
    require(
        doc["plan"] == PLAN
        and doc["base"] == pn.SEAL
        and doc["held"] == 9886
        and doc["execution_allowed"] is False
        and doc["offline_only"] is True,
        "Invalid conditional risk release",
    )
    return folder, doc


def report(root=None):
    folder, meta = release(root)
    doc = read(folder / "report.json", meta["report"])
    require(
        doc["plan"] == PLAN
        and doc["criterion"]["passed"] == meta["passed"]
        and doc["execution_allowed"] is False,
        "Risk report mismatch",
    )
    return doc


class Bundle(NamedTuple):
    base: pn.Bundle
    model: MappingProxyType
    pin: str
    release: str
    passed: bool


def load(*, root=None, history=None, expected=None):
    design()
    folder, meta = release(root)
    pin = meta["files"]["model.json"]
    model = validate(read(folder / "model.json", pin))
    require(model["all_n"] == 22923 and model["cutoff"] == pn.domain.FINAL, "Incorrect final risk fit")
    return Bundle(
        pn.load(history=history, expected=expected),
        pn.frozen(model),
        pin,
        digest(folder / "seal.json"),
        meta["passed"],
    )


def pins(bundle):
    return dict(
        **pn.pins(bundle.base), risk_model=bundle.pin, risk_release=bundle.release, risk_plan=PLAN
    )


def forecast(prefix, bundle):
    doc = pn.forecast(prefix, bundle.base)
    doc.update(
        base_method=doc["method"],
        method="price_net_risk",
        base_version=doc["version"],
        version=bundle.release,
        risk_model_sha256=bundle.pin,
        risk_criterion=bundle.passed,
    )
    if doc["status"] != "ok":
        return doc
    x = pn.market_inputs(prefix)
    require(x["t0"] >= bundle.model["cutoff"], "Risk model predates the training boundary")
    inputs, mask = features(prefix["launch"], prefix["events"], x)
    hist = evaluate(bundle.model, inputs, doc["hist"], mask)
    changed = pn.summarize(hist)
    doc["hist"] = changed["hist"]
    for group in ("joint", "given", "marginal"):
        for key in ("loss20", "adverse"):
            doc[group][key] = changed[group][key]
    return doc
