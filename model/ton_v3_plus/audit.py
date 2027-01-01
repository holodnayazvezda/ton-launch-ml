"""Paired one-pass replay against the actual deployed V3, not its rejected candidates."""

from __future__ import annotations

import copy
import hashlib
import io
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus as c
from ton_v2 import metrics
from ton_v3 import evaluate
from tonml.core import digest, encode, read, require

from . import choose, fit, matrix
from .sources import HOME

REPORT = HOME / "audit.json"
SCORES = HOME / "scores.npz"
PARAMS = HOME / "offsets.json"


def section(z, old, new, mask):
    if not mask.any():
        return {"rows": 0, "n": 0}
    w = fit.target_weight(z)[mask]
    k = z.ds.launch[mask]
    n = len(np.unique(k))
    require(np.isclose(n, w.sum()), "Subgroup removed a partial launch")
    y = z.target[:, mask]
    a, b = old[:, mask], new[:, mask]
    result = {
        "n": n,
        "rows": int(mask.sum()),
        "issuers": len(set(z.ds.issuer[k].tolist())),
        "heads": {},
    }

    def avg(r):
        return float(np.average(r, weights=w))

    for i, name in enumerate(fit.LABELS):
        v3 = avg((a[i] - y[i]) ** 2)
        revised = avg((b[i] - y[i]) ** 2)
        result["heads"][name] = {
            "v3": v3,
            "candidate": revised,
            "reduction_pct": 100 * (1 - revised / v3) if v3 > 0 else None,
            "outcome_mean": avg(y[i]),
            "v3_mean": avg(a[i]),
            "candidate_mean": avg(b[i]),
        }
    return result


def signals(z, view, m):
    picks, _, _ = evaluate.choices(z, view, *m[:2])
    fees = z.extra["fee"][z.lookup]
    claimed = z.extra["claim"][z.lookup]
    cal = z.ds.moment[z.ds.launch]
    segs = {
        "fee_25": fees == 25,
        "fee_300": fees == 300,
        "other": (fees != 25) & (fees != 300),
        "early_claim": claimed,
        "november_or_earlier": fit.dev(z),
        "december": ~fit.dev(z),
    }
    result = evaluate.policy(z, view, m)
    result["segments"] = {
        k: evaluate.group_report(z, picks[sel[picks]], *m[:2])
        for k, sel in segs.items()
    }
    require(np.all(np.diff(cal[picks]) >= 0), "Nonchronological ledger")
    return result, picks


def allowed(old, new):
    tests = {
        "nominal20": new["nominal20"] >= old["nominal20"],
        "robust20": new["robust20"] >= old["robust20"],
        "positive": new["positive"] >= old["positive"],
        "loss20": new["loss20"] <= old["loss20"],
        "unknown": new["unknown"] <= old["unknown"],
    }
    for name in ("simulation", "december_reset"):
        a, b = old[name], new[name]
        tests[name + "_balance"] = b["end_ton"] >= a["end_ton"]
        tests[name + "_risk"] = b["max_drawdown_ton"] <= a["max_drawdown_ton"]
        tests[name + "_halt"] = a["halted"] or not b["halted"]
    return tests


def more_choices(z, view, earlier, later):
    before = set(z.ds.launch[earlier].tolist())
    after = set(z.ds.launch[later].tolist())

    def profile(ix, other):
        unique = ix[~np.isin(z.ds.launch[ix], list(other))]
        return {
            "n": len(unique),
            "positive": int(z.target[4, unique].sum()),
            "nominal20": int(z.target[2, unique].sum()),
            "risk": int(z.target[1, unique].sum()),
            "unknown": int((z.ds.status[unique] == 1).sum()),
        }

    return {
        "same_token_and_size": len(np.intersect1d(earlier, later)),
        "same_token": len(before & after),
        "lost": profile(earlier, after),
        "added": profile(later, before),
    }


def run(z):
    candidate = read(choose.CANDIDATE)
    require(candidate == choose.lock(z), "Pre-December lock changed")
    old, values, params, history = choose.predictions(z, "full")
    new = choose.blend(z, old, values, candidate["methods"])
    same = hashlib.sha256(
        new[:, fit.eligible_dev(z)].astype("<f8").tobytes()
    ).hexdigest()
    require(same == candidate["development"], "Different development predictions")
    view = metrics.Audit(z.ds)
    measured = copy.copy(z)
    measured.old = old
    claims = z.extra["claim"][z.lookup]
    fees = z.extra["fee"][z.lookup]
    primary = ~claims
    dec = ~fit.dev(z)
    settled = z.ds.status != 1
    # Restrict known-cash analyses to whole launches. They are sensitivity
    # checks only. The main losses always include every refusal and write-off.
    no_unknown = ~np.isin(z.ds.launch, np.unique(z.ds.launch[~settled]))
    masks = {
        "dev": fit.eligible_dev(z),
        "main": primary,
        "marked": claims,
        "dec_unmarked": dec & primary,
        "known": no_unknown,
        "dec_known": dec & no_unknown,
        "fee_25": fees == 25,
        "fee_300": fees == 300,
        "other_fee": (fees != 25) & (fees != 300),
        "first_seen": z.extra["activity"][z.lookup, 0] == 0,
        "familiar": z.extra["activity"][z.lookup, 0] > 0,
    }
    segments = {k: section(z, old, new, m) for k, m in masks.items()}
    results = {}
    promoted = old.copy()
    for i, name in enumerate(fit.LABELS):
        r = evaluate.assess(measured, view, i, new[i])
        if segments["main"]["heads"][name]["reduction_pct"] <= 0:
            r["failed_checks"].append("without_early_claim")
        if segments["dec_unmarked"]["heads"][name]["reduction_pct"] <= 0:
            r["failed_checks"].append("dec_without_early_claim")
        r["passed"] = not r["failed_checks"]
        if r["passed"]:
            promoted[i] = new[i]
        results[name] = r
        print(
            name,
            "relative %",
            *[
                round(r["groups"][k]["reduction_pct"], 4)
                for k in ("all", "december", "drop10")
            ],
            r["failed_checks"],
            flush=True,
        )
    enabled = [name for name, r in results.items() if r["passed"]]
    # The sign of a revised expected return is not permission to change
    # an economic policy independently of the cash and concentration checks.
    old_policy, old_picks = signals(z, view, old)
    trial_policy, trial_picks = signals(z, view, new)
    approved_policy, approved_picks = signals(z, view, promoted)
    tests = allowed(old_policy, approved_policy)
    change = all(tests.values()) and not np.array_equal(old_picks, approved_picks)
    require(
        (
            old_policy["eligible"],
            old_policy["selected"],
            old_policy["nominal20"],
            old_policy["positive"],
            old_policy["loss20"],
        )
        == (7072, 323, 94, 127, 53),
        "V3 policy mismatch",
    )
    policies = {
        "baseline": old_policy,
        "raw": trial_policy,
        "after_tests": approved_policy,
        "gates": tests,
        "candidate_difference": more_choices(z, view, old_picks, trial_picks),
        "approved_difference": more_choices(z, view, old_picks, approved_picks),
        "change": bool(change),
    }
    proof = io.BytesIO()
    np.savez_compressed(
        proof,
        reference=old,
        proposed=new,
        promoted=promoted,
        selected=approved_picks if change else old_picks,
    )
    summary = {
        "protocol": matrix.PIN,
        "candidate": digest(choose.CANDIDATE),
        "snapshot": digest(matrix.MANIFEST),
        "oof": c.once(SCORES, proof.getvalue()),
        "adjustment": c.once(PARAMS, encode(params, pretty=True)),
        "calibration_clock": history,
        "arms": {
            k: digest(HOME / "full" / k / "receipt.json") for k in candidate["proofs"]
        },
        "refit_vs_control": {
            k: {
                "all": fit.losses(z, q, np.ones(len(z.j), dtype=bool)).tolist(),
                "dev": fit.losses(z, q, fit.eligible_dev(z)).tolist(),
                "december": fit.losses(z, q, dec).tolist(),
            }
            for k, q in values.items()
        },
        "n": len(z.ds.active),
        "stake_rows": len(z.j),
        "folds": len(history) - 1,
        "draws": view.draws,
        "scope": "Internal walk-forward replay. Historical December was already known from earlier work. Not live.",
        "segments": segments,
        "results": results,
        "enabled": enabled,
        "policy": policies,
        "created_ns": read(REPORT)["created_ns"] if REPORT.exists() else time.time_ns(),
        "execution_allowed": False,
        "trading_signal": False,
        "live_validated": False,
    }
    print(
        c.once(REPORT, encode(summary, pretty=True)),
        enabled,
        "change",
        change,
        flush=True,
    )
    for k in ("baseline", "raw", "after_tests"):
        print(
            k,
            [
                policies[k][u]
                for u in ("selected", "nominal20", "positive", "loss20", "unknown")
            ],
            policies[k]["simulation"]["end_ton"],
            policies[k]["december_reset"]["end_ton"],
        )
    return summary


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    with threadpool_limits(limits=1):
        run(matrix.load())
