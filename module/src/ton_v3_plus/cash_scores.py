"""One implementation for every age-15 calendar cohort. Units are fractional net returns."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from tonml.core import require

from . import cash_curve, partition

ARMS = ("fee", "nominal", "v3", "plus")
FIELDS = (
    "crps",
    "mse",
    "net20",
    "unknown",
    "miss",
    "positive",
    "risk",
    "mean",
    "p_net20",
    "p_unknown",
    "p_miss",
    "p_positive",
    "p_risk",
    "q10",
    "q50",
    "q90",
    "within",
)
OUTCOME = ("net", "net20", "unknown", "miss", "positive", "risk")
EXTRA = 12


def cells(nt, stake):
    return np.where(5 * nt <= -stake, 0, np.where(nt > 0, 2, 1))


def components(train, fee, stake):
    # Stable ordering keeps atom multiplicities, even when two statuses share a payout.
    pool = np.asarray(train, np.int64)
    same, event, value, status = pool[np.argsort(pool[:, 2], kind="stable")].T
    match = (same == fee).astype(float)
    counts = np.bincount(event, minlength=7)
    sub = np.bincount(event, weights=match, minlength=7)
    require(min(counts) > 0 and EXTRA == cash_curve.STRENGTH, "Empty class")
    weight = (match + EXTRA / counts[event]) / (sub[event] + EXTRA)
    fee_only = (match + EXTRA / len(pool)) / (match.sum() + EXTRA)
    require(
        np.max(np.abs(np.bincount(event, weights=weight) - 1)) < 1e-10,
        "Bad conditional weights",
    )
    return event, value, status, weight, fee_only, cells(value, stake)


def score(probs, support, actual, target):
    # CRPS = E |X-y| - E |X-X'|/2. For each sorted atom the signed mass
    # to its left minus the mass to its right is 2*CDF-w-1.
    prior = probs.shape[0] == 1
    cw = probs.cumsum(axis=1)
    first = (probs * np.abs(support[None, :] - target[:, None])).sum(1)
    half = (probs * support[None, :] * (2 * cw - probs - 1)).sum(1)
    crps = first - half
    signal = probs @ actual
    if prior:
        signal = np.repeat(signal, len(target), axis=0)
    require(
        float(np.min(probs)) >= 0
        and np.abs(cw[:, -1] - 1).max() < 2e-10
        and crps.min() > -1e-10,
        "Invalid CRPS",
    )
    quant = np.stack([support[(cw >= q).argmax(1)] for q in (0.10, 0.50, 0.90)], axis=1)
    if prior:
        quant = np.repeat(quant, len(target), axis=0)
    inside = (target >= quant[:, 0]) & (target <= quant[:, 2])
    return crps, signal, quant, inside


def output(truth, probs, support, actual):
    crps, signal, quant, inside = score(probs, support, actual, truth[:, 0])
    return np.column_stack((crps, (signal - truth) ** 2, signal, quant, inside))


def measure(records, history, *, check_portable=False):
    data = np.zeros((len(records), len(ARMS), len(FIELDS)), float)
    labels = np.empty((len(records), len(OUTCOME)), float)
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["j"], r["fee"]].append(i)
    for (j, fee), selected in sorted(groups.items()):
        stake = partition.SIZES[j]
        group = history[str(stake)]
        event, nt, status, w, fee_only, cell = components(group, fee, stake)
        if check_portable:
            table = cash_curve.Table(stake, group)
        x = nt / stake
        actual = np.column_stack(
            (x, 5 * nt >= stake, status == 1, status == 0, nt > 0, 5 * nt <= -stake)
        )
        for start in range(0, len(selected), 20):
            ix = selected[start : start + 20]
            rows = [records[i] for i in ix]
            y = np.array([r["net"] for r in rows], np.int64)
            kind = np.array([r["flag"] for r in rows], np.int64)
            truth = np.column_stack(
                (
                    y / stake,
                    5 * y >= stake,
                    kind == 1,
                    kind == 0,
                    y > 0,
                    5 * y <= -stake,
                )
            )
            labels[ix, :] = truth
            law = np.array([r["law"] for r in rows], float)
            require(
                law.shape == (len(rows), 7)
                and law.min() > 0
                and np.abs(law.sum(1) - 1.0).max() < 1e-10,
                "Nominal mass",
            )
            base = law[:, event] * w
            data[ix, 0, :] = output(truth, fee_only[None, :], x, actual)
            data[ix, 1, :] = output(truth, base, x, actual)
            mass = np.stack([base[:, cell == i].sum(1) for i in range(3)], axis=1)
            require(mass.min() > 0, "Band missing")
            for column, k in enumerate(("v3", "plus"), 2):
                wanted = np.array(
                    [cash_curve.masses(r["risk"], r[k]) for r in rows], float
                )
                probs = base * (wanted / mass)[:, cell]
                data[ix, column, :] = output(truth, probs, x, actual)
                require(
                    np.max(
                        np.abs(
                            data[ix, column, FIELDS.index("p_positive")] - wanted[:, 2]
                        )
                    )
                    < 1e-10
                    and np.max(
                        np.abs(data[ix, column, FIELDS.index("p_risk")] - wanted[:, 0])
                    )
                    < 1e-10,
                    "Reweighting drift",
                )
            if check_portable:
                for i, r in zip(ix, rows, strict=True):
                    served = table.forecast(fee, r["law"], r["risk"], r["plus"], 2000)
                    estimate = np.array(
                        [
                            served["mean_capped_roi"],
                            served["p_net20"],
                            served["p_writeoff"],
                            served["p_ordinary_miss"],
                            served["p_positive"],
                            served["p_loss20"],
                            *(u / stake for u in served["quantiles_nanoton"]),
                        ]
                    )
                    require(
                        np.abs(estimate - data[i, 3, 7:16]).max() < 1e-10
                        and served["p_reach_net"] == served["p_net20"],
                        "Inconsistent deployment",
                    )
    require(np.isfinite(data).all() and np.isfinite(labels).all(), "Non-finite scores")
    return data, labels


def history(z, scores, *, progress=None):
    from . import cash_fit

    s = z.ds
    cut = s.rowcut
    require(
        len(np.unique(cut)) == 154
        and len(cut) == 30937
        and np.all(cut <= s.moment[s.launch])
        and np.all(s.ready > cut),
        "Forecast cutoff",
    )
    reference = scores["reference"]
    plus = scores["promoted"]
    picks = set(scores["selected"].tolist())
    output = np.zeros((len(cut), len(ARMS), len(FIELDS)), float)
    outcome = np.empty((len(cut), len(OUTCOME)), float)
    roster = [None] * len(cut)
    with threadpool_limits(limits=1):
        for count, split in enumerate(sorted(set(cut)), 1):
            ids = np.flatnonzero(cut == split)
            samples = cash_fit.atoms(z, int(split))
            rows = []
            for i in ids:
                launch = int(s.launch[i])
                j = int(z.j[i])
                size = partition.SIZES[j]
                q = {
                    "t": int(s.moment[launch]),
                    "group": str(s.issuer[launch]),
                    "id": launch,
                    "j": j,
                    "fee": int(z.extra["fee"][z.lookup[i]]),
                    "law": s.v[i].tolist(),
                    "v3": float(reference[4, i]),
                    "plus": float(plus[4, i]),
                    "risk": float(reference[1, i]),
                    "roi": float(reference[0, i]),
                    "flag": int(s.status[i]),
                    "net": min(size, int(s.pnl[i])),
                    "selected": bool(i in picks),
                }
                require(
                    q["risk"] == plus[1, i]
                    and q["net"] / size == z.target[0, i]
                    and q["t"] + 1025 == s.ready[i]
                    and q["t"] + 1025 > split,
                    "Alignment",
                )
                rows.append(q)
                roster[i] = q
            output[ids], outcome[ids] = measure(
                rows, samples, check_portable=count in (1, 77, 154)
            )
            if progress is not None and (count % 10 == 0 or count == 154):
                progress(count)
    require(sum(q["selected"] for q in roster) == 323, "Watch set changed")
    return roster, output, outcome
