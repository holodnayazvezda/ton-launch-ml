"""Paired, one-vote-per-token loss on sealed holdouts. No online dependencies."""

from __future__ import annotations

from statistics import fmean


def stats(rows):
    out = {
        "n": len(rows),
        "after_lock": sum(q["v3"]["weights_precede_launch"] for q in rows),
        "active": 0,
        "any_positive": 0,
        "any_nominal20": 0,
        "trades_first15": sum(q["orders"] > 0 for q in rows),
    }
    by_model = {key: [] for key in ("v2", "v3")}
    watch = {"v2": [], "v3": []}
    for r in rows:
        profiles = [k for k, y in r["outcomes"].items() if y is not None]
        if not profiles:
            continue
        out["active"] += 1
        out["any_positive"] += int(any(r["outcomes"][k]["positive"] for k in profiles))
        out["any_nominal20"] += int(
            any(r["outcomes"][k]["event"] >= 5 for k in profiles)
        )
        values = {"v2": [], "v3": []}
        for k in profiles:
            prev = r["scores"][k]
            new = r["v3"]["by_nanoton"][k]
            y = r["outcomes"][k]
            versions = {
                "v2": (prev["roi"], prev["risk"], sum(prev["law"][5:]), prev["law"][0]),
                "v3": (
                    new["expected_capped_roi"],
                    new["p_stressed_loss20"],
                    new["p_nominal_up20"],
                    new["p_nominal_miss"],
                ),
            }
            for label, (roi, risk, growth, miss) in versions.items():
                values[label].append(
                    (
                        (roi - y["target"]) ** 2,
                        (risk - y["tail"]) ** 2,
                        (growth - (y["event"] >= 5)) ** 2,
                        (miss - (y["event"] == 0)) ** 2,
                        risk,
                        float(y["tail"]),
                        roi,
                        y["target"],
                    )
                )
        for label, series in by_model.items():
            series.append(list(map(fmean, zip(*values[label], strict=True))))
            pick = (r if label == "v2" else r["v3"])["policy"]
            if pick["state"] == "watch":
                watch[label].append(r["outcomes"][str(pick["stake_nanoton"])])
    for label, series in by_model.items():
        names = (
            "mse",
            "brier",
            "brier_growth",
            "brier_miss",
            "avg_risk",
            "loss20",
            "roi",
            "target",
        )
        scores = (
            dict(zip(names, map(fmean, zip(*series, strict=True)), strict=True))
            if series
            else {}
        )
        out[label] = {
            **scores,
            "selected": len(watch[label]),
            "profitable": sum(q["positive"] for q in watch[label]),
            "nominal20": sum(q["event"] >= 5 for q in watch[label]),
        }
    return out
