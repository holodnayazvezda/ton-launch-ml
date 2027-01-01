"""Portable shadow forecaster for +15, four entry sizes and a fixed exit at +80."""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256

from . import lab_first15_prices as parent
from .core import END, HOME, digest, encode, read, require

BASE = HOME / "lab_first15_boost_release"
PLAN = "8e09ab5871b6acddac8bc87c7ddf0fe4aecf602b0cabfe75eae52cfe50d5f0d5"
OLD = "3051acad56fe210c5dfe563c831786374516e6ead647c1436bb247b968a93b08"
HISTORICAL = "5b4db23019c9daebbaed17241e86a5d32660a9a006ba58a5fd75026eff8f7117"
N = 60
DEPTH = 3
LEAVES = 7
STEPS = 80
COEFFICIENT = 0.25
KEYS = parent.KEYS
m = parent.m
prior = parent.shift


@dataclass(frozen=True)
class Kit:
    version: str
    issued_ns: int
    original: parent.Kit
    trees: object


def design():
    p = read(BASE / "plan.json", PLAN)
    ref = parent.design()
    require(
        p["old"] == OLD
        and p["historical"] == HISTORICAL
        and p["prior_plan"] == parent.PLAN
        and p["history"] == ref["history"]
        and p["sets"] == ref["sets"]
        and p["amounts"] == ref["amounts"]
        and p["clock"] == ref["clock"] == [15, 20, 80]
        and p["maturity"] == END
        and p["odds_weight"] == p["weight_per_profile"] == COEFFICIENT
        and p["clip"] == prior.CLAMP
        and p["algorithm"]["max_depth"] == DEPTH
        and p["algorithm"]["max_leaf_nodes"] == LEAVES
        and p["algorithm"]["max_iter"] == STEPS
        and p["delivery_verified"] is p["execution_allowed"] is False
        and p["prospective_validation_required"] is True
        and p["network_requests"] == 0
        and all(
            p["modules"][v.__name__] == digest(v.__file__)
            for v in (parent, m, parent.api, prior, prior.odds, parent.q)
        ),
        "Changed early boosted shadow model specification",
    )
    return p


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate_tree(nodes):
    require(type(nodes) in (list, tuple) and 1 <= len(nodes) <= 2 * LEAVES - 1, "Invalid tree size")
    stack = [(0, 0)]
    visited = set()
    while stack:
        i, d = stack.pop()
        require(
            type(i) is int and 0 <= i < len(nodes) and i not in visited and d <= DEPTH,
            "Cyclic or malformed tree",
        )
        visited.add(i)
        node = nodes[i]
        require(type(node) in (list, tuple) and len(node) in (1, 4), "Invalid tree node")
        if len(node) == 1:
            require(number(node[0]), "Non-finite leaf")
        else:
            j, s, left, right = node
            require(type(j) is int and 0 <= j < N and number(s), "Invalid feature split")
            stack.extend(((left, d + 1), (right, d + 1)))
    require(len(nodes) == len(visited), "Orphan tree nodes")


def validate_head(head):
    require(
        set(head) == {"bias", "trees"} and number(head["bias"]) and len(head["trees"]) == STEPS,
        "Expected all boosted trees",
    )
    for tree in head["trees"]:
        validate_tree(tree)


def probability(x, head):
    require(len(x) == N and all(map(number, x)), "Invalid tree features")
    logit = head["bias"]
    for nodes in head["trees"]:
        i = 0
        for _ in range(DEPTH + 1):
            node = nodes[i]
            if len(node) == 1:
                logit += node[0]
                break
            j, s, left, right = node
            i = left if x[j] <= s else right
        else:
            raise ValueError("Exceeded depth")
    require(number(logit) and abs(logit) < 700, "Invalid tree output")
    p = 1 / (1 + math.exp(-logit))
    require(0 < p < 1, "Degenerate unblocked probability")
    return p


def inputs(cell, memory):
    require(
        cell is not None and not cell["blocked"] and len(memory) == 16, "Partial market or memory"
    )
    vector = (*parent.api.pooled(cell)[:44], *memory)
    require(len(vector) == N and all(map(number, vector)), "Non-finite booster input")
    return vector


def load(expected, *, history=None, history_sha=None):
    parent.q.q._pin(expected)
    p = design()
    seal = read(BASE / "seal.json", expected)
    doc = read(BASE / "report.json", seal["report"])
    raw = read(BASE / "weights.json", seal["weights"])
    old = parent.load(OLD, history=history, history_sha=history_sha)
    require(
        seal["plan"] == doc["plan"] == PLAN
        and seal["code"] == digest(__file__)
        and seal["weights"] == doc["weights"]
        and seal["old"] == doc["old"] == OLD
        and seal["historical"] == doc["historical"] == HISTORICAL
        and seal["execution_allowed"]
        is doc["execution_allowed"]
        is doc["delivery_verified"]
        is False
        and type(seal["issued_ns"]) is int
        and old.issued_ns <= p["created_ns"] <= seal["issued_ns"]
        and set(raw) == set(doc["fits"]) == set(map(str, m.CUTS))
        and doc["sets"] == p["sets"],
        "Invalid booster receipt or parent model",
    )
    for record in p["sets"]:
        name = str(record["cutoff"])
        info = doc["fits"][name]
        common = old.models[name]["common"]
        require(
            info["latest"] == common["latest"] <= common["cutoff"] == record["cutoff"]
            and info["n"] == common["n"] == record["n"]
            and info["portable_verified"] == info["active"] == common["active"]
            and 0 <= info["maximum_difference"] < 2e-12
            and info["parent_inputs"] == common["hash"],
            "Mismatched market and boost fits",
        )
        validate_head(raw[name])
    return Kit(expected, seal["issued_ns"], old, parent.api.net.pn.frozen(raw))


def marginals(joint):
    rates = parent.api.net.v.summarize(joint)
    return parent.probabilities(
        {
            "network": rates["up20_low"],
            "severe": rates["down20_low"],
            "positive": rates["positive_low"],
            "possible": rates["up20_high"],
            "refused": rates["miss"],
            "unsupported": rates["unsupported"],
        }
    )


def projected(cell, model, offset, original, tree):
    """Apply the exact same bounded odds tilt to all 12 classes as in evaluation."""
    require(number(tree) and 0 < tree < 1, "Invalid tree forecast")
    _, raw = prior.odds._pooled(cell, model)
    joint = prior.transform(raw, offset)
    check = marginals(joint)
    require(
        set(check) == set(original) and all(abs(v - original[k]) < 2e-12 for k, v in check.items()),
        "Parent probability and reconstructed joint differ",
    )
    base = original["p_confirmed_up20"]
    change = COEFFICIENT * prior.difference(tree, base, False)
    result = prior.transform(joint, change)
    values = marginals(result)
    require(
        abs(prior.logit(values["p_confirmed_up20"]) - prior.logit(base) - change) < 1e-8,
        "Booster odds adjustment failed",
    )
    return values


def forecast(payload, kit):
    prefix, identity, _, _ = m.observation(payload)
    report = parent.forecast(prefix, kit.original)
    t0 = report["t0"]
    require(
        report["prefix_sha256"] == sha256(encode(prefix)).hexdigest() and report["version"] == OLD,
        "Changed launch window or old model",
    )
    cut = m.cutoff(t0, kit.issued_ns)
    key = str(cut)
    status = "before_publication" if cut is None else report["history_status"]
    lag = None
    if status == "ok":
        require(cut == report["train_until"] and key in kit.trees, "Booster calendar mismatch")
        ledger = m.m.ledger_at(kit.original.anchor.entry, t0)
        require(
            ledger is not None
            and ledger.status(t0) == "ok"
            and ledger.until == report["history_until"]
            and ledger.pin == report["history_sha256"],
            "History snapshot changed",
        )
        lag = m.m.people.mem.midnight(t0) - ledger.until
        require(0 <= lag <= 2 * 86400, "Invalid participant snapshot age")
        memory = m.m.people._experience(identity, ledger)[0]
        cells = parent.q.quotes(prefix)
        anchor = m.forecast(prefix, kit.original.anchor)
        expected = anchor["adaptive"]["market_probabilities"]["up20_low"]
        reference = report["profiles"][parent.ONE]
        delta = prior.difference(
            expected, reference["network"]["p_confirmed_up20"], cells[parent.ONE]["blocked"]
        )
        offset = prior.adjustment(delta, kit.original.adjustments[key])
    for z, item in report["profiles"].items():
        state = item["status"]
        if cut is None:
            state = "before_publication"
        elif state == "ok":
            state = status
        item["boost_status"] = state
        item["boost"] = parent.probabilities(None)
        item["tree_up20"] = None
        if state == "blocked":
            item["boost"] = dict(item["transfer"])
            item["tree_up20"] = 0.0
        elif state == "ok":
            pred = probability(inputs(cells[z], memory), kit.trees[key])
            item["tree_up20"] = pred
            item["boost"] = projected(
                cells[z], kit.original.models[key], offset, item["transfer"], pred
            )
        else:
            require(
                state in ("unavailable", "no_valid_snapshot", "before_publication"),
                "Unknown forecast status",
            )
    report.update(
        parent_version=report["version"],
        version=kit.version,
        boost_status=status,
        boost_train_until=cut,
        history_lag_from_target_seconds=lag,
        shadow_only=True,
    )
    return report
