"""Chronological examples from genuinely out-of-fold predictions for the console."""

from __future__ import annotations

import sys

import numpy as np

from ton_v2 import corpus as c
from ton_v3 import dataset as ds
from tonml.core import TON, digest, encode, iso, read, require

from . import audit, fit, matrix, portable
from .sources import HOME


def build(z):
    info = read(audit.REPORT)
    require(info["oof"] == digest(audit.SCORES), "Changed out-of-fold data")
    with np.load(audit.SCORES, allow_pickle=False) as f:
        orig = f["reference"]
        new = f["promoted"]
        picks = f["selected"]
    require(
        fit.LABELS == portable.LABELS
        and np.allclose(orig, fit.reference(z), rtol=0, atol=1e-12),
        "V3 mismatch",
    )
    d = z.ds
    records = []
    plan = info["policy"]["after_tests" if info["policy"]["change"] else "baseline"]
    ledger = {r["token"]: r for r in plan["simulation"]["ledger"]}
    for index, p in enumerate(picks, 1):
        m = int(d.launch[p])
        k = str(d.key[m])
        stake = int(ds.SIZES[z.j[p]])
        t = int(d.moment[m])
        others = np.flatnonzero(d.launch == m)
        require(
            int(d.cutoff[m]) <= t and int(z.ready[z.lookup[p]]) == t + c.m.READY,
            "Chronology",
        )
        panel = {}
        for i in others:
            key = str(ds.SIZES[z.j[i]])
            values = [float(q) for q in new[:, i]]
            panel[key] = portable.profile(values, int(key))
        actual = ledger.get(k)
        if actual:
            require(
                actual["stake"] == stake and actual["pnl"] == int(d.pnl[p]),
                "Ledger mismatch",
            )
        records.append(
            {
                "case": index,
                "t0": iso(t),
                "token_hash": k,
                "cut": iso(int(d.cutoff[m])),
                "order_size_nanoton": stake,
                "fee_bps": int(z.extra["fee"][z.lookup[p]]),
                "by_nanoton": panel,
                "policy_source": "plus" if info["policy"]["change"] else "v3",
                "selection_roi": float(
                    new[0, p] if info["policy"]["change"] else orig[0, p]
                ),
                "in_portfolio": bool(actual),
                "simulated_pnl_ton": int(d.pnl[p]) / TON,
                "outcome": ["miss", "unknown", "known"][int(d.status[p])],
                "actual_nominal20": bool(z.target[2, p]),
                "actual_stressed_positive": bool(z.target[4, p]),
                "actual_loss20": bool(z.target[1, p]),
                "execution_allowed": False,
            }
        )
    require(
        len(records) == plan["selected"]
        and sum(r["in_portfolio"] for r in records) == len(ledger),
        "Lost cases",
    )
    return c.once(HOME / "examples.json", encode(records))


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    print(build(matrix.load()))
