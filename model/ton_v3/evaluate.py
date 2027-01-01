"""Reproduce the head-level gate and cash simulation without fitting or touching new data."""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np

from ton_v2 import consistency, economics, history, metrics
from ton_v2 import corpus as c
from tonml.core import TON, digest, encode, iso, read, require

from . import combine, forest, train
from . import dataset as ds

OUT = ds.ROOT / "audit"


def combine_folds(z, *, verify_exploration=False):
    selection = read(ds.ROOT / "selection.json", forest.SELECTED)
    predictions, proofs = [], {}
    for arm, cfg in selection["arms"].items():
        raw, info = train.load(arm, "full")
        proofs[arm] = digest(ds.ROOT / "full" / arm / "receipt.json")
        require(
            info["cfg"] == cfg
            and info["stride"] == 1
            and len(info["folds"]) == 154
            and np.isfinite(raw).all(),
            "Bad fold plan",
        )
        for log, (stamp, fit, test, take, _) in zip(
            info["folds"], ds.folds(z), strict=True
        ):
            require(
                log[:5]
                == [stamp, int(z.ready[fit].max()), len(fit), len(test), len(take)],
                "Inconsistent fit/test clock",
            )
        if verify_exploration:
            earlier, _ = train.load(arm, "dev")
            dev = z.ds.moment[z.ds.launch] < train.DEV_END
            require(
                np.isnan(earlier[:, ~dev]).all()
                and np.allclose(raw[:, dev], earlier[:, dev], rtol=0, atol=1e-12),
                "Development changed",
            )
        predictions.append(raw)
    require(
        len(predictions) == 2 and selection["average"] == [0.5, 0.5],
        "Candidate average",
    )
    raw = (predictions[0] + predictions[1]) / 2
    proposed = np.stack(
        [
            train_value(z, raw, i, selection["heads"][name])
            for i, name in enumerate(combine.NAMES)
        ]
    )
    return proposed, proofs


def train_value(z, raw, i, w):
    # Independent vector implementation of combine.predict.
    value = z.old[i] * (1 - w) + w * raw[i]
    if i == 0:
        return np.clip(value, -1.0 - economics.COST / ds.SIZES[z.j], 1.0)
    return np.clip(value, combine.MINIMUM, 1.0 - combine.MINIMUM)


def assess(z, audit, i, p):
    y = z.target[i]
    prev = z.old[i]
    loss, before = (p - y) ** 2, (prev - y) ** 2
    report = audit.compare(loss, before)
    for label, idx in [("per_size", z.j)]:
        report[label] = {
            str(size): {
                "n": int((idx == j).sum()),
                "old": float(before[idx == j].mean()),
                "new": float(loss[idx == j].mean()),
            }
            for j, size in enumerate(ds.SIZES)
        }
    for k in ("all", "december", "drop10", "omit_august"):
        r = report["groups"][k]
        r["reduction_pct"] = 100 * (1.0 - r["mean"] / r["old"])
    reasons = []
    for k in ("all", "december", "drop10"):
        if report["groups"][k]["delta"] >= 0:
            reasons.append(k)
    for group, (_, upper) in report["ci95"].items():
        if upper >= 0:
            reasons.append("ci_" + group)
    if i > 0:
        nll = float(audit.by_launch(metrics.cross_entropy(p, y)).mean())
        old_nll = float(audit.by_launch(metrics.cross_entropy(prev, y)).mean())
        report["log_loss"] = {"old": old_nll, "new": nll}
        if nll > old_nll:
            reasons.append("log_loss")

        def ap(v):
            return float(
                np.mean(
                    [
                        metrics.average_precision(y[z.j == j], v[z.j == j])
                        for j in range(4)
                    ]
                )
            )

        report["average_precision"] = {"old": ap(prev), "new": ap(p)}
        if i == 2 and ap(p) < ap(prev):
            reasons.append("average_precision")
        report["reliability"] = metrics.calibration(
            p, y, [0.0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
        )
    report["failed_checks"] = reasons
    report["passed"] = not reasons
    return report


def choices(z, audit, roi, risk):
    """Same fixed warmup, feasible profiles and tie-break as the original model."""
    d = z.ds
    allowed = np.array(
        [
            a <= b
            for a, b in (
                consistency.limits(float(r), float(p), int(s))
                for r, p, s in zip(roi, risk, ds.SIZES[z.j], strict=True)
            )
        ]
    )
    best = audit.grid(np.where(allowed, roi, -np.inf), -np.inf).argmax(1)
    chosen = audit.map[np.arange(audit.N), best]
    maturity = np.sort(d.moment[d.active] + c.m.READY)
    eligible = d.active[
        np.searchsorted(maturity, d.cutoff[d.active], side="right") >= 500
    ]
    keys = chosen[eligible]
    picks = keys[(keys >= 0) & allowed[keys] & (roi[keys] > 0)]
    return picks, len(eligible), int((~allowed).sum())


def group_report(z, picks, roi, risk):
    d = z.ds
    owners = Counter(d.issuer[d.launch[picks]].tolist())
    return {
        "selected": len(picks),
        "issuers": len(owners),
        "two_largest": sum(v for _, v in owners.most_common(2)),
        "positive": int((d.pnl[picks] > 0).sum()),
        "nominal20": int((d.y[picks] >= 5).sum()),
        "robust20": int((d.y[picks] == 6).sum()),
        "loss20": int(d.tail[picks].sum()),
        "refused": int((d.status[picks] == 0).sum()),
        "unknown": int((d.status[picks] == 1).sum()),
        "avg_capped_roi": float(d.target[picks].mean()) if len(picks) else None,
        "avg_forecast_roi": float(roi[picks].mean()) if len(picks) else None,
        "avg_forecast_risk": float(risk[picks].mean()) if len(picks) else None,
        "stakes": np.bincount(d.stake[picks], minlength=4).tolist(),
    }


def policy(z, audit, Q):
    roi, risk = Q[:2]
    d = z.ds
    picks, count, blocked = choices(z, audit, roi, risk)

    def replay(ix):
        requests = []
        truth = {}
        for row in ix:
            n = d.launch[row]
            key = str(d.key[n])
            size = int(ds.SIZES[d.stake[row]])
            requests.append(
                {
                    "token": key,
                    "t0": int(d.moment[n]),
                    "issuer": int(d.issuer[n]),
                    "stake": size,
                    "roi": float(roi[row]),
                }
            )
            truth[key] = {
                str(size): [int(d.y[row]), int(d.pnl[row]), int(d.status[row])]
            }
        ledger, skips = history.simulate(requests, truth)
        path = np.array([10 * TON] + [x["after"] for x in ledger], dtype=np.int64)
        return {
            "attempts": len(ledger),
            "positive": sum(x["pnl"] > 0 for x in ledger),
            "start_ton": 10,
            "end_ton": float(path[-1] / TON),
            "max_drawdown_ton": float(np.max(np.maximum.accumulate(path) - path) / TON),
            "halted": bool(ledger and ledger[-1]["outcome"] == "unknown"),
            "skips": skips,
            "ledger": ledger,
        }

    months = np.array([iso(t)[:7] for t in d.moment[d.launch[picks]]])
    return {
        **group_report(z, picks, roi, risk),
        "eligible": count,
        "incoherent": blocked,
        "months": {
            str(k): group_report(z, picks[months == k], roi, risk)
            for k in np.unique(months)
        },
        "simulation": replay(picks),
        "december_reset": replay(picks[months == "2026-12"]),
    }


def run(*, verify_exploration=False):
    z = ds.load()
    view = metrics.Audit(z.ds)
    proposed, proofs = combine_folds(z, verify_exploration=verify_exploration)
    scores = {
        name: assess(z, view, i, proposed[i]) for i, name in enumerate(combine.NAMES)
    }
    enabled = [name for name in combine.NAMES if scores[name]["passed"]]
    used = np.stack(
        [proposed[i] if h in enabled else z.old[i] for i, h in enumerate(combine.NAMES)]
    )
    summaries = {
        k: policy(z, view, Q)
        for k, Q in (("v2", z.old), ("candidate", proposed), ("selected", used))
    }
    old = summaries["v2"]
    require(
        (
            old["eligible"],
            old["selected"],
            old["positive"],
            old["nominal20"],
            old["simulation"]["attempts"],
        )
        == (7072, 323, 127, 94, 26),
        "V2 policy failed to reproduce",
    )
    for h, s in scores.items():
        g = s["groups"]
        print(
            h,
            s["passed"],
            s["failed_checks"],
            {k: round(g[k]["reduction_pct"], 2) for k in g},
            s["ci95"],
            s.get("average_precision"),
            flush=True,
        )
    for k, r in summaries.items():
        print(
            k,
            {
                name: r[name]
                for name in (
                    "selected",
                    "positive",
                    "nominal20",
                    "loss20",
                    "unknown",
                    "avg_capped_roi",
                )
            },
            r["simulation"]["attempts"],
            r["simulation"]["end_ton"],
            r["december_reset"]["end_ton"],
        )
    report = {
        "schema": "ton-v3-audit-1",
        "plan": ds.PLAN,
        "selection": forest.SELECTED,
        "fold_evidence": proofs,
        "execution_allowed": False,
        "eligible": 7072,
        "n": len(z.ds.active),
        "profiles": len(z.j),
        "cuts": len(np.unique(z.ds.rowcut)),
        "enabled": enabled,
        "scores": scores,
        "policies": summaries,
    }
    print(c.once(OUT / "development.json", encode(report, pretty=True)), flush=True)
    return report


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    run(verify_exploration="--check-dev" in sys.argv)
