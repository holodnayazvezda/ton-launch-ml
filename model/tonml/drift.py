"""Chronological, delayed-feedback recalibration experiment. Never replaces the base score."""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

from .barriers import market_key
from .core import END, HOME, digest, iso, read, require, save, utc
from .mark_runtime import CURRENT, SPLITS, TABLES, load_model
from .score import apply_calibration
from .verify import table

FOLDER = HOME / "drift"
RELEASE = FOLDER / "release"
PLAN = "e02d5177ae128624fb0e2f073b59ae3c51bb0f9bb10e940b2a398616773d13de"
AVAILABLE = "2026-12-28"
WINDOW = 128


class History:
    """A read-only boundary for score generation: labels are withheld until their availability time."""

    def __init__(self):
        self.last = 0
        self.pending = deque()
        self.groups = defaultdict(lambda: deque(maxlen=WINDOW))
        self.fitted = {}

    def advance(self, now):
        require(now >= self.last, "Reversed clock")
        while self.pending and self.pending[0][0] <= now:
            due, key, p, y = self.pending.popleft()
            self.groups[key].append((due, p, y))
            self.fitted.pop(key, None)
        self.last = now

    def add(self, t, key, p, y):
        require(t == self.last and 0 <= p <= 1 and y in (0, 1), "Forecast feedback before advance")
        self.pending.append((t + END, key, p, y))

    def fit(self, key):
        from .learn import calibrate

        if key not in self.fitted:
            prior = self.groups[key]
            require(not prior or prior[-1][0] <= self.last, "Label from the future")
            params = calibrate([y for _, _, y in prior], [p for _, p, _ in prior])
            self.fitted[key] = dict(**params, last_mature=prior[-1][0] if prior else None)
        return self.fitted[key]


def adjusted(p, win, model):
    require(0 <= win <= 1 and 0 <= p <= 1, "Bad score")
    if not model or model["method"] == "identity_too_few":
        return min(1 - win, p)
    return min(1 - win, apply_calibration(p, model))


def stream(records, history):
    for t, batch in groupby(records, key=lambda r: r["t0"]):
        history.advance(t)
        cohort = list(batch)
        for row in cohort:
            params = history.fit(row["key"])
            yield dict(
                **row,
                prior_n=params["n"],
                prior_loss=params["positives"],
                newest_available=params["last_mature"],
                slope=params["slope"],
                intercept=params["intercept"],
                method=params["method"],
                adjusted=adjusted(row["risk"], row["win_score"], params),
            )
        for row in cohort:
            history.add(t, row["key"], row["risk"], row["target"])


def inputs(key):
    scores = table(CURRENT / (key + "_predictions.csv"))
    prices = table(CURRENT / (key + "_labels.csv"))
    features = table(TABLES / (key + "_features.csv"))
    for s, y, x in zip(scores, prices, features, strict=True):
        t = int(x["t0"])
        require(
            x["jetton"] == s["jetton"] == y["jetton"] and int(s["t0"]) == int(y["t0"]) == t,
            "Wrong risk evaluation order",
        )
        values = {k: float(x[k]) for k in ("base_fee_bps", "raised_ton", "reserve_ton")}
        yield dict(
            t0=t,
            jetton=x["jetton"],
            day=iso(t)[:10],
            key=market_key(values),
            risk=float(s["p_loss20_or_unavailable"]),
            win_score=float(s["p_positive_mark"]),
            target=int(y["loss_or_missing"]),
        )


def evaluate(rows):
    from .evaluation import metrics

    y = [r["target"] for r in rows]
    return dict(
        corrected=sum(x["method"] != "identity_too_few" for x in rows),
        original=metrics(y, [r["risk"] for r in rows]),
        updated=metrics(y, [r["adjusted"] for r in rows]),
    )


def details(rows, field):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r[field]].append(r)
    return {k: evaluate(g) for k, g in grouped.items()}


def load_snapshot(folder=RELEASE):
    folder = Path(folder)
    fit = read(folder / "fit.json")
    require(
        digest(FOLDER / "plan.json") == PLAN == fit["plan_sha256"]
        and fit["code_sha256"] == digest(Path(__file__))
        and fit["source"] == load_model()[1],
        "Unknown calibration protocol",
    )
    snapshot = read(folder / "snapshot.json", fit["snapshot_sha256"])
    require(snapshot["valid_from"] == AVAILABLE and snapshot["window"] == WINDOW, "Invalid snapshot")
    require(
        all(
            v["last_mature"] <= utc(AVAILABLE) and 0 < v["n"] <= WINDOW
            for v in snapshot["calibration"].values()
        ),
        "Invalid snapshot timing",
    )
    return snapshot


def train(out=RELEASE):
    from threadpoolctl import threadpool_limits

    from .experiments import Journal
    from .mark_runtime import verify_release
    from .report import csv_rows

    out = Path(out)
    require(
        not (out / "fit.json").exists() and digest(FOLDER / "plan.json") == PLAN,
        "Existing run or wrong plan",
    )
    source = verify_release()["model_sha256"]
    journal = Journal(out / "training.jsonl")
    history = History()
    results = {}
    with threadpool_limits(limits=1):
        for key in SPLITS:
            rows = list(stream(inputs(key), history))
            csv_rows(out / (key + "_predictions.csv"), rows)
            result = dict(
                primary=evaluate(rows), days=details(rows, "day"), by_curve=details(rows, "key")
            )
            results[key] = result
            journal.record("retrospective", period=key, **result["primary"])
            primary = result["primary"]
            print(
                key,
                "adapted",
                primary["corrected"],
                "mean",
                round(primary["updated"]["mean_p"], 4),
                "rate",
                round(primary["updated"]["rate"], 4),
                "Brier",
                round(primary["original"]["brier"], 4),
                "to",
                round(primary["updated"]["brier"], 4),
                "log_loss",
                round(primary["original"]["log_loss"], 4),
                "to",
                round(primary["updated"]["log_loss"], 4),
                flush=True,
            )
        history.advance(utc(AVAILABLE))
        snapshot = dict(
            valid_from=AVAILABLE,
            window=WINDOW,
            calibration={k: history.fit(k) for k in history.groups if history.groups[k]},
        )
    save(out / "snapshot.json", snapshot)
    save(
        out / "metrics.json",
        dict(
            role="Exploratory recalibration of risk only. Previous labels with a 1,025 second embargo.",
            periods=results,
            unavailable_at_snapshot=len(history.pending),
        ),
    )
    save(
        out / "fit.json",
        dict(
            plan_sha256=PLAN,
            code_sha256=digest(Path(__file__)),
            source=source,
            snapshot_sha256=digest(out / "snapshot.json"),
            metrics_sha256=digest(out / "metrics.json"),
            predictions={k: digest(out / (k + "_predictions.csv")) for k in SPLITS},
        ),
    )
    load_snapshot(out)
    return results


if __name__ == "__main__":
    train()
