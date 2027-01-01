"""Optional calibrated P(stressed ordinary PnL > 0), separate from the launch policy."""

from __future__ import annotations

import math

from ton_v2 import market, release
from tonml.core import read, require

from . import forest, pins

ROOT = forest.ROOT / "net"
PLAN = "263519ab3a43769347872ce68924efe30b4b3bb4b7199678c0aa7f15e43fcf13"
EPS = 1e-6


def beta(p):
    require(math.isfinite(p) and -1e-10 <= p <= 1 + 1e-10, "Invalid source probability")
    p = max(EPS, min(1 - EPS, p))
    return math.log(p), -math.log1p(-p)


def design(size, law, roi, risk, tree=None):
    """Same scalar feature map at training and during inference, no data-dependent bins."""
    require(
        size in market.SIZES and len(law) == 7 and abs(sum(law) - 1) < 1e-10,
        "Bad nominal law",
    )
    gain = law[5] + law[6]
    pos = beta(law[4] + gain)
    row = (
        1.0,
        float(size == market.SIZES[0]),
        float(size == market.SIZES[1]),
        float(size == market.SIZES[3]),
        *pos,
        *beta(gain),
        *beta(law[0]),
        *beta(risk),
        math.tanh(roi * 5),
    )
    if tree is not None:
        mean, tail, growth, _, positive, _ = tree
        row += (*beta(positive), *beta(growth), *beta(tail), math.tanh(mean * 5))
    require(all(map(math.isfinite, row)), "Bad covariate")
    return sum(pos), row


def estimate(params, offset, row):
    t = offset + math.fsum(a * b for a, b in zip(row, params, strict=True))
    require(math.isfinite(t), "Invalid projection")
    return min(1 - EPS, max(EPS, 1 / (1 + math.exp(-max(-40.0, min(40.0, t))))))


def load():
    from .evidence import NET

    doc = read(ROOT / "model.json", NET)
    require(
        doc["parent"] == pins.BUNDLE
        and doc["protocol"] == PLAN
        and not doc["execution_allowed"]
        and doc["cutoff"] == release.k.CUTOFF
        and doc["latest"] <= doc["cutoff"]
        and doc["variant"] in ("control", "candidate")
        and len(doc["coef"]) == (20 if doc["variant"] == "candidate" else 13)
        and all(map(math.isfinite, doc["coef"])),
        "Unverified diagnostic",
    )
    return doc


def project(doc, record, trees):
    by_amount = {}
    for i, k in enumerate(market.KEYS):
        p = record["v2"]["by_nanoton"][k]
        if p is None:
            by_amount[k] = None
            continue
        law = [record["profiles"][k]["events"][e] for e in release.core.EVENTS]
        offset, row = design(
            int(k),
            law,
            p["expected_capped_roi"],
            p["p_stressed_loss20"],
            trees[i::4] if doc["variant"] == "candidate" else None,
        )
        by_amount[k] = estimate(doc["coef"], offset, row)
    return {
        "p_stressed_positive": by_amount,
        "variant": doc["variant"],
        "parent": doc["parent"],
        "experimental": True,
        "execution_allowed": False,
        "trading_signal": False,
        "issued_ns": doc["issued_ns"],
        "weights_precede_launch": record["t0"] * 10**9 >= doc["issued_ns"],
    }
