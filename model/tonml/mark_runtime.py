"""Portable quote estimator and consistency checks. Requires no ML packages."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

from .core import OBSERVE, ROOT, TON, digest, encode, iso, read, require, utc
from .inference import decode
from .mark_plan import ALERT, CHECKPOINT, COST, HOLD, LAG, LATER, STAKE
from .market import FACTORY, market_inputs, market_scores

CURRENT = CHECKPOINT / "release"
LATEST = CHECKPOINT / "latest"
TABLES = CHECKPOINT / "tables"
SPLITS = ("later", "dec13", "dec24")
PLAN_SHA = "8540f9fd04ee3679a37617729e5a91c50d5c20f44cfd07fe28a0ebd836ba2829"


PIPELINE_FILES = (
    "mark_plan",
    "mark_data",
    "mark_fit",
    "mark_assess",
    "market",
    "learn",
    "inference",
    "score",
    "features",
    "core",
    "mark_runtime",
    "evaluation",
    "experiments",
    "report",
    "datasets",
    "strict",
)
CODE = tuple("tonml/" + x + ".py" for x in PIPELINE_FILES) + ("ton_ml_curve_marks.py", "ton_ml_audit.py")


def source_digests():
    return {f: digest(ROOT / f) for f in CODE}


def validate_fit(root, fit):
    require(
        fit["plan_sha256"] == PLAN_SHA and fit["code_sha256"] == source_digests(),
        "Changed estimator, feature or metric code",
    )
    require(
        digest(root / "selection.json") == fit["selection_sha256"]
        and digest(root / "model.json") == fit["model_sha256"],
        "Altered model selection or weights",
    )


def load_model(folder=None, *, latest=False):
    out = (LATEST if latest else CURRENT) if folder is None else Path(folder)
    record = read(out / "fit.json")
    validate_fit(out, record)
    require(
        record["plan_sha256"] == digest(CHECKPOINT / "plan.json") == PLAN_SHA, "Wrong quote experiment"
    )
    bundle = read(out / "model.json", record["model_sha256"])
    require(
        bundle["schema"] == 2
        and bundle["factory"] == FACTORY
        and bundle["clock"] == "activation"
        and bundle["valid_from"] == ("2026-12-28" if latest else LATER[1])
        and bundle["fit_end_exclusive"] == ("2026-11-28" if latest else LATER[0])
        and bundle["position_nanoton"] == STAKE
        and bundle["extra_cost_nanoton"] == COST
        and bundle["alert"] == ALERT
        and bundle["decision"] == OBSERVE
        and bundle["entry_lag"] == LAG
        and bundle["hold"] == HOLD
        and bundle["plan_sha256"] == PLAN_SHA,
        "Wrong quote model settings",
    )
    return bundle, record["model_sha256"]


def quote(payload, bundle, model_sha):
    x = market_inputs(payload)
    require(x["t0"] >= utc(bundle["valid_from"]), "Activation predates the end of training")
    pred = market_scores(bundle, x)
    unavailable = x["no_entry"] or x["graduated_60s"]
    if unavailable:
        status = "unavailable"
    elif pred["value_gate"]:
        status = "watch_positive_estimate"
    elif pred["watch"]:
        status = "watch"
    else:
        status = "skip"
    return dict(
        jetton=x["jetton"],
        decision_utc=iso(x["t0"] + OBSERVE),
        model="quote_v2_" + bundle["algorithm"],
        valid_from=bundle["valid_from"],
        model_sha256=model_sha,
        prefix_sha256=sha256(encode(payload)).hexdigest(),
        trades=x["trades"],
        buyers=x["buyers"],
        buy_ton=x["buy_ton"],
        curve_cap_ton=None if x["graduated_60s"] else x["curve_cap_ton"],
        required_credit_ton=x["required_credit_ton"] if x["possible_on_curve"] else None,
        status=status,
        stake_ton=STAKE / TON,
        extra_cost_ton=COST / TON,
        entry_lag_seconds=LAG,
        hold_seconds=HOLD,
        p_positive_mark=None if unavailable else pred["p_positive_mark"],
        p_activity=None if unavailable else pred["p_activity"],
        p_loss20_or_unavailable=None if unavailable else pred["p_loss20_or_unavailable"],
        estimated_capped_net_ton=None if unavailable else pred["estimated_capped_net_ton"],
        mode="research_only_no_execution",
    )


def verify_release(out=CURRENT, folder=TABLES):
    out, folder = Path(out), Path(folder)
    model, model_hash = load_model(out)
    receipt = read(out / "forecasts.json")
    fit = read(out / "fit.json", receipt["fit_sha256"])
    require(digest(out / "selection.json") == fit["selection_sha256"], "Modified choice")
    idx = read(folder / "index.json", fit["tables_sha256"])
    for filename, checksum in idx["files"].items():
        require(digest(folder / filename) == checksum, "Changed input " + filename)
    report = read(out / "metrics.json")
    require(
        report["plan_sha256"] == PLAN_SHA
        and report["forecast_sha256"] == digest(out / "forecasts.json")
        and report["fit_sha256"] == receipt["fit_sha256"],
        "Wrong release scorecard",
    )
    counts = {}
    prior = set()
    with (folder / "development_features.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            require(
                row["jetton"] not in prior and int(row["t0"]) < utc(model["valid_from"]),
                "Invalid fit clock",
            )
            prior.add(row["jetton"])
    for key in SPLITS:
        path = out / (key + "_predictions.csv")
        labels = out / (key + "_labels.csv")
        require(
            digest(path) == receipt["files"][path.name]
            and digest(labels) == report["label_sha256"][key],
            "Wrong quote predictions or outcomes",
        )
        seen = hits = alerts = wins = 0
        with (
            (folder / (key + "_prefixes.jsonl")).open() as raw,
            path.open(newline="") as predicted,
            labels.open(newline="") as outcome,
        ):
            for body, row, label in zip(
                raw, csv.DictReader(predicted), csv.DictReader(outcome), strict=True
            ):
                x = market_inputs(decode(body))
                require(
                    x["jetton"] == row["jetton"] == label["jetton"]
                    and x["jetton"] not in prior
                    and x["t0"] == int(row["t0"]) == int(label["t0"])
                    and x["t0"] >= utc(model["valid_from"]),
                    "Duplicated or wrong evaluation activation",
                )
                prior.add(x["jetton"])
                current = market_scores(model, x)
                require(
                    all(abs(v - float(row[k])) <= 1e-10 for k, v in current.items()),
                    "Different quote score",
                )
                require(
                    int(label["win"]) == int(bool(label["net_main"]) and int(label["net_main"]) > 0),
                    "Wrong price event",
                )
                seen += 1
                hits += int(label["win"])
                alerts += int(current["watch"])
                wins += int(current["watch"]) * int(label["win"])
        period = report["periods"][key]
        watch = period["strategies"]["watch"]["estimates"]["primary"]
        require(
            seen == idx["counts"][key] == period["primary"]["n"]
            and hits == period["primary"]["positive"]
            and alerts == watch["n"]
            and wins == watch["positive"],
            "Wrong quote totals",
        )
        counts[key] = seen
    return dict(rows=counts, algorithm=model["algorithm"], model_sha256=model_hash)


def show(out=CURRENT):
    summary = read(Path(out) / "metrics.json")
    bundle, _ = load_model(out)
    print(
        "Uranus v3.1 | quote v2 |",
        summary["algorithm"],
        "| fitted",
        bundle["fit_n"],
        "| calibration",
        bundle["calibration_n"],
    )
    print(
        f"Virtual buy {STAKE / TON:g} TON at +{OBSERVE + LAG}s, sell at +{OBSERVE + LAG + HOLD}s | assumed extra cost {COST / TON:g} TON"
    )
    for key, title in (
        ("later", "Oct 1 - Nov 27"),
        ("dec13", "Dec 13-23 (reused)"),
        ("dec24", "Dec 24-27 (reused)"),
    ):
        d = summary["periods"][key]
        m = d["primary"]

        def f(value):
            return "-" if value is None else f"{value:.4f}"

        print(
            f"{title} | positive marks {m['positive']}/{m['n']} | AP {f(m['ap'])} | late volume "
            f"{f(d['late_volume']['ap'])} | activity {f(d['activity_rank_ap'])} | Brier {f(m['brier'])} | log loss {f(m['log_loss'])}"
        )
        for rule in ("watch", "value_gate"):
            scenario = d["strategies"][rule]
            v = scenario["estimates"]["primary"]
            sim = scenario["simulation"]
            print(
                f"  {rule:11s} {v['positive']}/{v['n']} positive, {v['unresolved']} missing | "
                f"sum known marks {v['known_sum_ton']:+.6f} TON | 1 position at a time {sim['attempts']} attempts, "
                f"free-balance change {sim['free_delta_ton']:+.6f} TON"
            )
    print("These are price scenarios. No wallet trades or execution guarantee.")
