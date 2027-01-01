"""Launch-weighted evaluation. Re-run the frozen trial without network or secrets."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import digest, encode, read, require, utc

from . import cash_curve, cash_data, cash_roll
from . import cash_scores as scores
from .sources import HOME, check_write

OUT = cash_data.OUT
ROLL = "f97234dd2deb05282ad810d275d220982e11fbcd45f782ff923358358acc2b7a"
LATE = "2ae44edf1b55128a1c84bcc30b782902b262ab1a50ec8e1fcc9a6f1cbabe669b"
COMPS = (
    "vs_fee_crps",
    "vs_nominal_crps",
    "vs_balanced_v3_crps",
    "vs_v3_mean",
    "vs_nominal_net20",
    "vs_nominal_unknown",
    "vs_nominal_miss",
)


def load(phase, full):
    spec = read(OUT / "design.json", cash_curve.PLAN)
    _, fit = cash_data.model()
    if phase == "rolling":
        r = read(cash_roll.RECORD, ROLL)
        require(
            r["data"] == digest(cash_roll.EVIDENCE)
            and r["engine"] == digest(scores.__file__)
            and r["code"] == digest(cash_roll.__file__)
            and r["fit"] == cash_data.PIN
            and tuple(r["fields"]) == scores.FIELDS
            and r["rows"] == 30937,
            "Rolling tables",
        )
        with np.load(cash_roll.EVIDENCE, allow_pickle=False) as npz:
            data = dict(npz)
        if full:
            new = cash_roll.replay()
            for k, v in data.items():
                require(
                    np.max(np.abs(v - new[k])) < 1e-10
                    if v.dtype.kind == "f"
                    else np.array_equal(v, new[k]),
                    "Changed rolling results",
                )
        return data, r["data"], r["n"]
    path = OUT / f"{phase}.json.gz"
    bundle = json.loads(gzip.decompress(path.read_bytes()))
    sha = digest(path)
    require(
        bundle["model"] == cash_data.PIN
        and bundle["group"] == phase
        and not bundle["execution_allowed"],
        "Archive score",
    )
    if phase == "late":
        require(
            sha == LATE and bundle["source"] == digest(HOME / "late.json"),
            "Changed late cohort",
        )
    if phase == "future":
        require(
            bundle["slots"] == spec["future"]["slots"]
            and bundle["source"] == digest(HOME / "forward/after.json"),
            "Future windows",
        )
    if phase == "extra":
        require(
            bundle["source"] == digest(HOME / "extension_hour/after.json"),
            "Additional window",
        )
    rows = bundle["rows"]
    values, observed = scores.measure(rows, fit, check_portable=True)
    data = {
        "creator": np.array([r["group"] for r in rows]),
        "data": values,
        "truth": observed,
    }
    data.update(
        {
            k: np.asarray([r[k] for r in rows])
            for k in ("t", "id", "j", "fee", "roi", "flag", "selected")
        }
    )
    return data, sha, bundle["total"]


def ci95(delta, weight, key):
    _, g = np.unique(key, return_inverse=True)
    n = int(g.max() + 1)
    if n < 2:
        return None
    den = np.bincount(g, weights=weight)
    agg = np.stack([np.bincount(g, weights=x * weight) for x in delta.T], axis=1)
    rng = np.random.default_rng(85512)
    means = []
    for _ in range(40):
        freq = rng.multinomial(n, [1 / n] * n, 100).astype(float)
        means.extend((freq @ agg) / (freq @ den)[:, None])
    return np.quantile(means, [0.025, 0.975], axis=0).T.tolist()


def summary(q, sel, *, intervals=False):
    if not sel.any():
        return {"n": 0, "profiles": 0}
    labels = q["truth"][sel]
    data = q["data"][sel]
    ts = q["t"][sel]
    codes = q["creator"][sel]
    weeks = (ts // 86400) // 7
    tokens, idx, count = np.unique(
        q["id"][sel], return_inverse=True, return_counts=True
    )
    w = 1 / count[idx]
    require(abs(w.sum() - len(tokens)) < 1e-8, "Weights")

    def mean(x):
        return np.average(x, weights=w, axis=0)

    naive, raw, base, plus = (data[:, j] for j in range(4))
    mse = (q["roi"][sel] - labels[:, 0]) ** 2
    previous = np.column_stack(
        (naive[:, 0], raw[:, 0], base[:, 0], mse, raw[:, 2], raw[:, 3], raw[:, 4])
    )
    current = plus[:, [0, 0, 0, 1, 2, 3, 4]]
    gap = current - previous
    ref, est = mean(previous), mean(current)
    by_creator = ci95(gap, w, codes) if intervals else None
    by_week = ci95(gap, w, weeks) if intervals else None
    pairs = {}
    for i, k in enumerate(COMPS):
        per_id = np.bincount(idx, weights=gap[:, i] * w)
        clusters, inverse = np.unique(codes, return_inverse=True)
        gains = np.bincount(inverse, weights=gap[:, i] * w)
        allowed = ~np.isin(codes, clusters[np.argsort(gains, kind="stable")[:10]])
        pairs[k] = {
            "model": float(est[i]),
            "baseline": float(ref[i]),
            "delta": float(est[i] - ref[i]),
            "reduction_pct": float(100 * (1 - est[i] / ref[i])) if ref[i] > 0 else None,
            "creator_ci95": by_creator[i] if by_creator is not None else None,
            "week_ci95": by_week[i] if by_week is not None else None,
            "drop_best_10_creators_delta": float(
                np.average(gap[allowed, i], weights=w[allowed])
            )
            if allowed.any()
            else None,
            "improved": int((per_id < -1e-12).sum()),
            "worse": int((per_id > 1e-12).sum()),
        }
    positive = plus[:, 7] > 0
    return {
        "n": len(tokens),
        "profiles": len(sel[sel]),
        "creators": len(set(codes)),
        "blocks": len(set(weeks)),
        "truth": dict(zip(scores.OUTCOME, mean(labels).tolist(), strict=True)),
        "models": {
            k: dict(zip(scores.FIELDS, mean(data[:, j]).tolist(), strict=True))
            for j, k in enumerate(scores.ARMS)
        },
        "original_roi_mean": float(mean(q["roi"][sel])),
        "comparisons": pairs,
        "positive_model_means": {
            "profiles": int(positive.sum()),
            "tokens": len(set(idx[positive])),
            "predicted_average": float(plus[positive, 7].mean())
            if positive.any()
            else None,
            "observed_average": float(labels[positive, 0].mean())
            if positive.any()
            else None,
            "observed_positive": int(labels[positive, 4].sum()),
            "net20": int(labels[positive, 1].sum()),
            "unknown": int(labels[positive, 2].sum()),
        },
    }


def report(phase, *, full=False):
    q, sha, total = load(phase, full)
    out = {}
    if len(q["id"]):
        valid = ~np.isin(q["id"], q["id"][q["flag"] == 1])
        masks = {
            "all": q["j"] >= 0,
            "fee_300": q["fee"] == 300,
            "known": valid,
            "watch": q["selected"].astype(bool),
        }
        masks.update(
            {f"size_{k}": q["j"] == j for j, k in enumerate(cash_curve.partition.SIZES)}
        )
        if phase == "rolling":
            masks["december"] = q["t"] >= utc("2026-12-01")
            masks["december_300"] = masks["december"] & masks["fee_300"]
            masks["fee_25"] = q["fee"] == 25
        for k, sel in masks.items():
            out[k] = summary(
                q,
                sel,
                intervals=phase in ("rolling", "late")
                and k in ("all", "december", "fee_300", "known", "watch"),
            )
    else:
        out["all"] = {"n": 0, "profiles": 0}
    return {
        "phase": phase,
        "total": total,
        "inputs": sha,
        "fit": cash_data.PIN,
        "code": digest(__file__),
        "engine": digest(scores.__file__),
        "statistics": out,
        "execution_allowed": False,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("rolling", "late", "future", "extra"))
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    require(not args.refit or args.phase == "rolling", "Refit applies to rolling only")
    with threadpool_limits(limits=1):
        output = report(args.phase, full=args.refit)
    b = encode(output, pretty=True)
    file = OUT / f"{args.phase}_report.json"
    if args.verify:
        require(file.read_bytes() == b, "Changed assessment")
        print("verified", digest(file))
    else:
        print(check_write(file, b))
    for k in ("all", "december", "fee_300", "watch", "known"):
        result = output["statistics"].get(k, {})
        if result.get("n"):
            print(
                k,
                result["n"],
                [
                    round(v["reduction_pct"], 4)
                    if v["reduction_pct"] is not None
                    else None
                    for v in result["comparisons"].values()
                ],
            )


if __name__ == "__main__":

    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("Offline only")

    sys.addaudithook(offline)
    main()
