"""Separate changes in observed outcomes from changes in the predictive law."""

from __future__ import annotations

import argparse
import gzip
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from ton_v2 import corpus
from tonml.core import digest, encode, read, require, utc

from . import cash_fit, cash_report, cash_scores, parent_fee, partition
from . import resolution_design as spec
from .sources import HOME, check_write

PIN = "0df867f86dc547833e888fc1eede8bfe35462f7db338af06c2dc82df34ff2a3c"
SCORES = HOME / "scores.npz"
ARMS = ("incumbent", "corrected", "parent")
LABELS = (*cash_scores.FIELDS[:7], "direct_mse")
LOSS = 1e-10


def late_rows():
    raw = cash_fit.OUT / "late.json.gz"
    conf = read(spec.DESIGN, PIN)["inputs"]
    require(conf["late"] == digest(raw), "Archive changed")
    old = json.loads(gzip.decompress(raw.read_bytes()))["rows"]
    revised = change_late(old, read(spec.LATE, conf["late_changes"])["edits"])
    require(
        len(old) == 2008
        and len({r["id"] for r in old}) == 502
        and min(r["t"] for r in old) >= corpus.END,
        "Expected 502 later launches",
    )
    return old, revised


def change_late(rows, edits):
    slots = {(r["id"], r["j"]): i for i, r in enumerate(rows)}
    require(len(slots) == len(rows), "Repeated late profile")
    result = [dict(r) for r in rows]
    for ident, j, flag, net in edits:
        i = slots.get((ident, j))
        require(i is not None, "Missing late profile")
        stake = partition.SIZES[j]
        r = result[i]
        require(
            r["flag"] == 1
            and flag in (0, 2)
            and r["net"] == -stake - corpus.COST
            and -stake - corpus.COST <= net <= stake
            and (flag != 0 or net == -corpus.REFUSAL),
            "Change must only resolve an unknown payout",
        )
        r.update(flag=flag, net=net)
    return result


def metadata(rows):
    return {
        k: np.asarray([r[k] for r in rows])
        for k in ("t", "id", "j", "fee", "selected", "group")
    }


def rebuild(z, rows, out, ids):
    """Replace scores for changed truth only. The original model gets no new atoms."""
    cut = z.ds.rowcut
    require(len(rows) == len(cut) == len(out), "Score shape")
    target = np.empty((len(cut), len(cash_scores.OUTCOME)), float)
    target.fill(np.nan)
    for t in np.unique(cut[ids]):
        selected = ids[cut[ids] == t]
        x = [rows[i] for i in selected]
        require(all(r["t"] >= t for r in x), "Training time leak")
        out[selected], target[selected] = cash_scores.measure(
            x, cash_fit.atoms(z, int(t)), check_portable=True
        )
    return target[ids]


def historical(z, q, forecast=None):
    original, _, _ = cash_report.load("rolling", False)
    with np.load(SCORES, allow_pickle=False) as saved:
        frozen = {k: saved[k] for k in ("reference", "promoted", "selected")}
    if forecast is None:
        forecast = frozen

    def progress(n):
        if n % 50 == 0 or n == 154:
            print("Cash comparison", n, flush=True)

    rows, estimate, actual = cash_scores.history(q, forecast, progress=progress)
    meta = metadata(rows)
    require(
        all(
            np.array_equal(meta[k], original[k])
            for k in ("t", "id", "j", "fee", "selected")
        ),
        "Row order",
    )
    require(
        np.array_equal(
            np.unique(meta["group"], return_inverse=True)[1], original["creator"]
        ),
        "Issuer shift",
    )
    idx = np.flatnonzero(original["truth"][:, 2] != actual[:, 2])
    require(
        len(idx) == 128
        and int(actual[:, 2].sum()) == int(original["truth"][:, 2].sum()) - 128
        and (original["truth"][idx, 2] == 1).all(),
        "Unexpected changes",
    )
    mask = np.ones(len(actual), bool)
    mask[idx] = False
    require(np.array_equal(actual[mask], original["truth"][mask]), "Unrelated changes")
    previous = original["data"].copy()
    old_rows = [
        {
            **r,
            "risk": float(frozen["reference"][1, i]),
            "v3": float(frozen["reference"][4, i]),
            "plus": float(frozen["promoted"][4, i]),
        }
        for i, r in enumerate(rows)
    ]
    same_truth = rebuild(z, old_rows, previous, idx)
    require(np.array_equal(same_truth, actual[idx]), "Unmatched corrections")
    require(
        np.abs(previous[:, :, 7:16] - original["data"][:, :, 7:16]).max() < LOSS,
        "Incumbent predictions changed",
    )
    if forecast is frozen:
        require(
            np.abs(estimate[:, 2:, 11:13] - previous[:, 2:, 11:13]).max() < LOSS,
            "Fixed heads changed",
        )
        initial = int(z.ready[z.lookup[idx]].min())
        prefix = z.ds.rowcut < initial
        require(
            prefix.any() and np.abs(estimate[prefix] - previous[prefix]).max() < LOSS,
            "Effects before evidence",
        )
    return evaluate(
        meta,
        previous,
        estimate,
        actual,
        original["roi"],
        forecast["reference"][0],
        long=True,
    )


def later(z, q, forecast=None):
    old_rows, rows = late_rows()
    historical = cash_fit.atoms(z, corpus.END)
    observed = cash_fit.atoms(q, corpus.END)
    require(
        sum(len(r) for r in observed.values()) == 46491
        and int(q.ready.max()) <= corpus.END,
        "Late training range",
    )
    previous, actual = cash_scores.measure(rows, historical, check_portable=True)
    if forecast is None:
        update = rows
    else:
        update = [
            {**r, **{k: float(forecast[k][i]) for k in ("risk", "plus", "v3", "roi")}}
            for i, r in enumerate(rows)
        ]
    estimate, truth = cash_scores.measure(update, observed, check_portable=True)
    require(np.array_equal(actual, truth), "Different validation endpoints")
    original, _, _ = cash_report.load("late", False)
    require(
        np.count_nonzero(original["truth"][:, 2] != actual[:, 2]) == 24
        and np.abs(previous[:, :, 7:16] - original["data"][:, :, 7:16]).max() < LOSS,
        "Original late predictions",
    )
    if forecast is None:
        require(
            np.abs(estimate[:, 2:, 11:13] - previous[:, 2:, 11:13]).max() < LOSS,
            "Fixed late heads changed",
        )
    require(
        all(
            a["id"] == b["id"] and a["j"] == b["j"]
            for a, b in zip(old_rows, rows, strict=True)
        ),
        "Late identity",
    )
    return evaluate(
        metadata(rows),
        previous,
        estimate,
        actual,
        original["roi"],
        np.asarray([r["roi"] for r in update]),
        long=False,
    )


def compare(x, y, w, issuer, t, *, intervals, weeks):
    gap = y - x
    a, b = (np.average(v, axis=0, weights=w) for v in (x, y))
    keys, idx = np.unique(issuer, return_inverse=True)
    ci = cash_report.ci95(gap, w, issuer) if intervals else None
    cal = cash_report.ci95(gap, w, t // 604800) if intervals and weeks else None
    summary = {}
    for i, k in enumerate(LABELS):
        contribution = np.bincount(idx, weights=gap[:, i] * w)
        keep = ~np.isin(idx, np.argsort(contribution, kind="stable")[:10])
        summary[k] = {
            "base": float(a[i]),
            "model": float(b[i]),
            "delta": float(b[i] - a[i]),
            "reduction_pct": float((1 - b[i] / a[i]) * 100) if a[i] else None,
            "issuer_ci95": ci[i] if ci else None,
            "week_ci95": cal[i] if cal else None,
            "drop_best_10_issuers_delta": float(
                np.average(gap[keep, i], weights=w[keep])
            )
            if len(keys) > 10
            else None,
        }
    return summary


def evaluate(meta, previous, estimate, truth, old_mean, new_mean, *, long):
    all_rows = meta["j"] >= 0
    masks = {
        "all": all_rows,
        "fee300": meta["fee"] == 300,
        "one_ton": meta["j"] == 2,
        "watch": meta["selected"].astype(bool),
    }
    if long:
        masks["december"] = meta["t"] >= utc("2026-12-01")
    arms = []
    for data, roi in (
        (previous[:, 3], old_mean),
        (estimate[:, 3], new_mean),
        (estimate[:, 2], new_mean),
    ):
        arms.append(np.column_stack((data[:, :7], (roi - truth[:, 0]) ** 2)))
    out = {}
    for key, sel in masks.items():
        block = {"profiles": int(sel.sum())}
        out[key] = block
        if not sel.any():
            continue
        token, ids, count = np.unique(
            meta["id"][sel], return_counts=True, return_inverse=True
        )
        w = 1.0 / count[ids]
        creators = meta["group"][sel]
        require(abs(w.sum() - len(token)) < 1e-9, "Rows are not equally weighted")
        block.update(
            n=len(token),
            issuers=len(set(creators)),
            writeoffs=int(truth[sel, 2].sum()),
            plus=int(truth[sel, 4].sum()),
        )
        ref, trial, parent = (a[sel] for a in arms)
        for label, before in (("vs_original", ref), ("vs_revised_parent", parent)):
            block[label] = compare(
                before,
                trial,
                w,
                creators,
                meta["t"][sel],
                intervals=key in ("all", "december", "fee300"),
                weeks=long,
            )
    return out


def run(*, full=False):
    require(digest(spec.DESIGN) == PIN == spec.register(), "Different design")
    conf = read(spec.DESIGN, PIN)
    require(
        digest(SCORES) == conf["inputs"]["original_scores"],
        "Old OOF predictions changed",
    )
    cfg, z, _, _, q, updated = parent_fee.prepare()
    forecast = future = None
    details = {}
    if full:
        from . import resolution_heads as heads

        forecast, future, details = heads.compute(cfg, z, q, updated, late_rows()[0])
    result = {
        "plan": PIN,
        "code": digest(__file__),
        "refitted_heads": full,
        "extra": details,
        "promotion": False,
        "execution_allowed": False,
    }
    result["late"] = later(z, q, future)
    result["rolling"] = historical(z, q, forecast)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        output = run(full=args.full)
    path = spec.OUT / ("full.json" if args.full else "atoms.json")
    if args.verify:
        from .flow_fit import close

        close(output, read(path))
        print("verified", digest(path))
    else:
        print(check_write(path, encode(output, pretty=True)))
    for phase in ("rolling", "late"):
        for name in ("all", "fee300", "december"):
            if name in output[phase]:
                comp = output[phase][name]["vs_original"]
                print(
                    phase,
                    name,
                    {
                        k: round(comp[k]["reduction_pct"], 5)
                        for k in ("crps", "mse", "unknown")
                    },
                )


if __name__ == "__main__":
    sys.addaudithook(corpus.offline)
    main()
