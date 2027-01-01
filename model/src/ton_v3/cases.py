"""Reproduce the 26 paper attempts using out-of-fold predictions, plus error attribution."""

from __future__ import annotations

import sys

import numpy as np

from ton_v2 import corpus as c
from ton_v2 import history, metrics
from tonml.core import TON, encode, iso, read, require

from . import combine, evaluate, forest, runtime, train
from . import dataset as ds


def create():
    z = ds.load()
    d = z.ds
    config, stamp = runtime.load_config()
    audit = read(ds.ROOT / "audit/development.json", config["audit"])
    proposed, pins = evaluate.combine_folds(z)
    require(pins == audit["fold_evidence"], "Changed historical forecasts")
    plugin = np.stack(
        [
            proposed[i] if h in audit["enabled"] else z.old[i]
            for i, h in enumerate(combine.NAMES)
        ]
    )
    require(
        np.array_equal(plugin[:3], z.old[:3]), "Use a new archive if decision changes"
    )
    chosen = audit["policies"]["selected"]
    lookup = {str(v): n for n, v in enumerate(d.key)}
    details = []
    reference = history.payload("examples")
    snap = history.payload("folds")
    for i, scenario in enumerate(chosen["simulation"]["ledger"], 1):
        key = scenario["token"]
        row = history.small_case(scenario, reference, snap)
        launch = lookup[key]
        ix = np.flatnonzero(d.launch == launch)
        require(
            d.moment[launch] == row["t0"]
            and d.cutoff[launch] == row["cut"]
            and (d.ready[ix] > row["cut"]).all()
            and (d.latest[ix] <= row["cut"]).all(),
            "Case date mismatch",
        )
        forecasts = []
        for r in ix:
            amount = int(ds.SIZES[d.stake[r]])
            orig = row["profiles"][str(amount)]
            require(
                abs(orig["p_missed"] - z.old[3, r]) < 1e-10
                and abs(orig["expected_capped_roi"] - plugin[0, r]) < 1e-10
                and abs(orig["p_stressed_loss20"] - plugin[1, r]) < 1e-10,
                "Historical reference differs",
            )
            forecasts.append(
                {
                    "nanoton": amount,
                    "roi": float(plugin[0, r]),
                    "risk": float(plugin[1, r]),
                    "up": float(plugin[2, r]),
                    "miss_v2": float(z.old[3, r]),
                    "miss_v3": float(plugin[3, r]),
                    "executed_scenario": amount == scenario["stake"],
                }
            )
        details.append(
            {
                "case": i,
                "t0": iso(row["t0"]),
                "token": key,
                "training_cut": iso(row["cut"]),
                "early_trades": row["trades"],
                "estimates": forecasts,
                "simulation": {
                    "amount": scenario["stake"] / TON,
                    "pnl": scenario["pnl"] / TON,
                    "outcome": scenario["outcome"],
                    "balance": scenario["after"] / TON,
                },
            }
        )
    require(
        len(details) == 26 and details[-1]["simulation"]["outcome"] == "unknown",
        "Paper archive mismatch",
    )
    output = {
        "schema": "ton-v3-cases-1",
        "bundle": stamp,
        "cases": details,
        "execution_allowed": False,
    }
    print(c.once(ds.ROOT / "audit/cases.json", encode(output, pretty=True)), flush=True)
    breakdown(z, proposed, plugin)


def breakdown(z, proposed, deployed):
    """Accounting identity, never an input filter. All rows remain in the denominator."""
    d = z.ds
    view = metrics.Audit(d)
    dev = d.moment[d.launch] < train.DEV_END
    periods = {"jul_nov": dev, "december": ~dev, "all": np.ones(len(dev), bool)}
    groups = {
        "refused": d.status == 0,
        "unresolved": d.status == 1,
        "positive": d.pnl > 0,
        "other": (d.status == 2) & (d.pnl <= 0),
    }
    require((np.sum(list(groups.values()), axis=0) == 1).all(), "Overlapping classes")
    report = {}
    original, _ = train.load("template_et", "full")
    second, _ = train.load("peer_et", "full")
    for period, mask in periods.items():
        result = {}
        denom = d.weight[mask].sum()
        for i, k in enumerate(combine.NAMES):
            scores = {}
            delta = (proposed[i] - z.target[i]) ** 2 - (z.old[i] - z.target[i]) ** 2
            for name, subset in groups.items():
                m = mask & subset
                scores[name] = {
                    "n": int(m.sum()),
                    "tokens": len(set(d.launch[m])),
                    "share_of_total": float(d.weight[m] @ delta[m] / denom),
                }
            total = float(np.average(delta[mask], weights=d.weight[mask]))
            require(
                abs(total - sum(r["share_of_total"] for r in scores.values())) < 1e-10,
                "Incomplete error budget",
            )
            result[k] = {
                "groups": scores,
                "delta": total,
                "old_mse": float(
                    np.average(
                        (z.old[i, mask] - z.target[i, mask]) ** 2,
                        weights=d.weight[mask],
                    )
                ),
                "candidate_mse": float(
                    np.average(
                        (proposed[i, mask] - z.target[i, mask]) ** 2,
                        weights=d.weight[mask],
                    )
                ),
            }
        report[period] = result
    sizes = {}
    for i, amount in enumerate(ds.SIZES):
        mask = d.stake == i
        sizes[str(amount)] = {
            "nominal_miss": int((d.y[mask] == 0).sum()),
            "ordinary_miss": int((d.status[mask] == 0).sum()),
            "disagree": int(((d.y[mask] == 0) != (d.status[mask] == 0)).sum()),
            "actual": float(z.target[3, mask].mean()),
            "v2": float(z.old[3, mask].mean()),
            "v3": float(deployed[3, mask].mean()),
        }
    picks, _, _ = evaluate.choices(z, view, *deployed[:2])
    summary = {}
    for group, idx in (("chosen", picks), ("chosen_december", picks[~dev[picks]])):
        scores = {}
        for name, f in (("v2", z.old), ("v3", deployed)):
            scores[name] = {
                "mean": float(f[3, idx].mean()),
                "brier": float(((f[3, idx] - z.target[3, idx]) ** 2).mean()),
            }
        summary[group] = {
            "n": len(idx),
            "misses": int(z.target[3, idx].sum()),
            **scores,
        }
    ablation = {}
    for i, trees in enumerate([original, second]):
        v = evaluate.train_value(z, trees, 3, combine.WEIGHTS[3])
        ablation[("template", "template_and_flow")[i]] = float(
            view.by_launch((v - z.target[3]) ** 2).mean()
        )
    report.update(
        {
            "execution_allowed": False,
            "by_size": sizes,
            "nominated": summary,
            "miss_ablation": ablation,
            "selection": forest.SELECTED,
        }
    )
    print(
        c.once(ds.ROOT / "audit/attribution.json", encode(report, pretty=True)),
        flush=True,
    )


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    create()
