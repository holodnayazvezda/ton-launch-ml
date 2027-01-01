"""Paired refit of the production V3 reference using only the 128 pre-entry fixes."""

from __future__ import annotations

import argparse
import copy
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus, metrics, refit, release
from ton_v3 import cash_train, dataset, evaluate
from tonml.core import digest, encode, read, require

from . import audit, fit, matrix
from . import fee_refit as fee
from .sources import check_write

RULE = fee.OUT / "parent_plan.json"
RESULT = fee.OUT / "parent_result.json"


def lock():
    return check_write(
        RULE,
        encode(
            {
                "issued_ns": read(RULE)["issued_ns"]
                if RULE.exists()
                else time.time_ns(),
                "base": release.BUNDLE,
                "edits": fee.EDITS,
                "algorithm": digest(__file__),
                "replay": digest(refit.__file__),
                "posterior": digest(cash_train.__file__),
                "rules": digest(evaluate.__file__),
                "earlier": digest(fee.REPORT),
                "reason": "The original fee-adjusted ExtraTrees comparison improved ROI vs the experimental arms but still lagged V3 in December. Apply the same causal correction to the original V3 economic heads. No label changes beyond these 128. No search.",
                "fit": "Keep time boundaries, V2 event frequencies, existing causal context, correction recipe, size rules, fees, budgets, refusals and watch threshold. Refit the two V3 economic offsets and its positive posterior with the original 154 cuts. Verify the untouched first run against the V3 reference, score both on identical updated labels. No post-cutoff information.",
                "primary": "Compare average per-launch capped payout squared error on corrected labels, with issuer and weekly paired intervals. Inspect December, fee 3%, positive and risk Brier, selections and historical portfolio under original constraints, one diagnostic only. This repeats calendar windows and follows investigation of settlement failures.",
                "promotion": False,
                "training_only": True,
                "execution_allowed": False,
            },
            pretty=True,
        ),
    )


def prepare():
    cfg, d, w = refit.source(release.payload()[0])
    z = matrix.load()
    revised = fee.revise(z)
    changed = read(fee.OUT / "edits.json", fee.EDITS)["edits"]
    lookup = {
        (int(i), int(j)): n for n, (i, j) in enumerate(zip(z.lookup, z.j, strict=True))
    }
    active = []
    for i, j, status, lo, _ in changed:
        g = lookup[i, j]
        r = w.order[g]
        amount = int(dataset.SIZES[j])
        require(
            z.key[i] == d.key[d.launch[g]]
            and w.id[r] == i
            and w.j[r] == j
            and d.status[g] == 1
            and w.pnl[r] == d.pnl[g] == -amount - corpus.COST,
            "Launch not unresolved",
        )
        active.append(
            (g, r, corpus.stressed(amount, status, lo), int(revised.status[i, j]))
        )
    require(len(active) == len({r for _, r, _, _ in active}) == 128, "Different rows")
    revised.ds = copy.deepcopy(d)
    current = revised.ds
    news = copy.deepcopy(w)
    for g, r, net, flag in active:
        current.pnl[g] = news.pnl[r] = net
        current.status[g] = flag
        current.tail[g] = news.tail[r] = 5 * net <= -int(dataset.SIZES[d.stake[g]])
        current.target[g] = min(net / int(dataset.SIZES[d.stake[g]]), 1)
    require(
        np.array_equal(current.target, revised.target[0])
        and np.array_equal(news.pnl[news.order], current.pnl)
        and np.array_equal(current.tail, revised.target[1])
        and np.array_equal(current.pnl > 0, revised.target[4])
        and np.array_equal(current.status, revised.status[z.lookup, z.j]),
        "Revised payout parity",
    )
    return cfg, z, d, w, revised, news


def forecast(cfg, z, d, w, reference):
    y, summary = refit.walk(cfg, d, w)
    positive, folds, _ = cash_train.walk(z)
    require(summary["splits"] == len(folds) == 154, "Split count")
    result = reference.copy()
    result[0] = y[1]
    result[1] = y[3]
    result[4] = positive
    return result, folds


def score():
    cfg, z, d, w, q, new = prepare()
    with np.load(audit.SCORES, allow_pickle=False) as store:
        expected = store["reference"]
        known = store["selected"]
    old, h = forecast(cfg, z, d, w, expected)
    max_gap = refit.check_equal(old, expected)
    current, h2 = forecast(cfg, q, q.ds, new, expected)
    require(h == h2, "Unbalanced simulation")
    view = metrics.Audit(q.ds)
    require(
        np.array_equal(known, evaluate.choices(q, view, *expected[:2])[0]),
        "Different baseline",
    )
    updated = evaluate.choices(q, view, *current[:2])[0]
    masks = {
        "all": np.ones(len(z.j), bool),
        "december": ~fit.dev(z),
        "fee300": z.extra["fee"][z.lookup] == 300,
    }
    heads = {k: audit.section(q, expected, current, mask) for k, mask in masks.items()}
    paired = {}
    for i in [0, 1, 4]:
        target = q.target[i]
        paired[fit.LABELS[i]] = view.compare(
            (current[i] - target) ** 2, (expected[i] - target) ** 2
        )
    decisions = {}
    for name, p in (("baseline", expected), ("updated", current)):
        block = evaluate.policy(q, view, p)
        for key in ("simulation", "december_reset"):
            block[key].pop("ledger")
        decisions[name] = block
    return {
        "rule": digest(RULE),
        "edited": fee.EDITS,
        "original_gap": max_gap,
        "folds": len(h),
        "head_comparison": heads,
        "paired": paired,
        "policies": decisions,
        "identical_watch_stakes": len(set(known) & set(updated)),
        "identical_watch_launches": len(set(z.lookup[known]) & set(z.lookup[updated])),
        "execution_allowed": False,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.lock:
        print(lock())
        return
    require(RULE.is_file() and lock() == digest(RULE), "No locked study")
    with threadpool_limits(limits=1):
        output = score()
    if args.verify:
        from .flow_fit import close

        close(output, read(RESULT))
        print("verified", digest(RESULT))
    else:
        print(check_write(RESULT, encode(output, pretty=True)))
    for group, summary in output["head_comparison"].items():
        print(
            group,
            {
                k: round(summary["heads"][k]["reduction_pct"], 4)
                for k in ("roi", "risk", "positive")
            },
        )
    for k, item in output["policies"].items():
        print(
            k,
            item["selected"],
            item["positive"],
            item["unknown"],
            item["simulation"]["end_ton"],
            item["december_reset"]["end_ton"],
        )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
