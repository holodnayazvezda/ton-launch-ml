"""Standard-library recheck of logged metrics, forecasts, observed prices and unknown execution paths."""

from __future__ import annotations

import csv
from collections import Counter
from hashlib import sha256
from itertools import groupby
from math import fsum, isclose, log
from pathlib import Path

from .core import HOME, OBSERVE, ROOT, TON, digest, encode, iso, read, require, utc
from .inference import decode
from .mark_plan import COST, HOLD, LAG, STAKE
from .mark_runtime import CURRENT, LATEST, SPLITS, TABLES, load_model
from .market import market_inputs, market_scores

RAW = {
    "later": (
        "indexed_costs/aug_nov.jsonl",
        "2d2ac42db184b5e0c517a62f2265ab7f983a6f4d293e7fd51661603c53a5dfcc",
    ),
    "dec13": (
        "native_costs/development.jsonl",
        "c0bf1b6ad263290cd022ade5a406b798d0b1d3712832ff55e93e18f22ceead2b",
    ),
    "dec24": (
        "forward_1224/curve.jsonl",
        "c73969e163f6ef087f8acf97f40aba1aa72e648c2ced5a0ec94354fdf90113e3",
    ),
}
FORWARD = HOME / "forward_1228"
SELECTION = "c697e65b76f9da074712640998129913ec7f79339e704d22e7344aceb5010827"


def check_fields(record, **fields):
    for key, expected in fields.items():
        value = record[key]
        if isinstance(expected, float):
            valid = isinstance(value, (float, int)) and isclose(
                value, expected, rel_tol=1e-11, abs_tol=1e-12
            )
        else:
            valid = expected == value
        require(valid, f"Inconsistent {key} in model report")


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def lines(path):
    with path.open("rb") as stream:
        return [decode(line) for line in stream]


def average_precision(pairs):
    """Integrate precision at complete score ties. A single-class sample is inconclusive."""
    n = len(pairs)
    total = sum(y for _, y in pairs)
    if not 0 < total < n:
        return None
    points = []
    hits = count = 0
    for _, group in groupby(sorted(pairs, reverse=True), key=lambda x: x[0]):
        values = [y for _, y in group]
        mass = sum(values)
        hits += mass
        count += len(values)
        points.append(mass / total * hits / count)
    return fsum(points)


def check_probability(expected, pairs, rank=None):
    n = len(pairs)
    require(n > 0 and all(0 <= p <= 1 and y in (0, 1) for p, y in pairs), "Bad scores or labels")
    pos = sum(y for _, y in pairs)
    check_fields(
        expected,
        n=n,
        positive=pos,
        rate=pos / n,
        mean_p=fsum(p for p, _ in pairs) / n,
        brier=fsum((p - y) ** 2 for p, y in pairs) / n,
        log_loss=-fsum(log(max(1e-15, p if y else 1 - p)) for p, y in pairs) / n,
        ap=average_precision(pairs if rank is None else rank),
    )


def number(value):
    return int(value) if value != "" else None


def check_net(expected, values, times):
    obs = [v for v in values if v is not None]
    unknown = len(values) - len(obs)
    total = sum(obs)
    daily = Counter()
    for t, val in zip(times, values, strict=True):
        if val is not None:
            daily[t // 86400] += val
    check_fields(
        expected,
        n=len(values),
        known=len(obs),
        unresolved=unknown,
        positive=sum(v > 0 for v in obs),
        negative=sum(v < 0 for v in obs),
        known_sum_ton=total / TON,
        known_without_best_ton=(total - max(obs)) / TON if len(obs) > 1 else None,
        known_without_best_day_ton=(total - max(daily.values())) / TON if len(daily) > 1 else None,
        full_loss_stress_ton=(total - unknown * (STAKE + COST)) / TON,
        extra_cost_nanoton=COST,
    )


def check_balance(expected, values, times):
    free = high = TON
    pending = -1
    count = Counter()
    exposure = STAKE + COST
    dd = 0.0
    for t, v in zip(times, values, strict=True):
        if t <= pending:
            count["overlap"] += 1
        elif free < exposure:
            count["insufficient_free_balance"] += 1
        else:
            pending = t + LAG + HOLD
            count["unresolved_locked" if v is None else "known"] += 1
            free += -exposure if v is None else v
            high = max(high, free)
            dd = max(dd, 1 - free / high)
    check_fields(
        expected,
        events=dict(count),
        initial_ton=1.0,
        end_free_ton=free / TON,
        free_delta_ton=(free - TON) / TON,
        locked_ton=count["unresolved_locked"] * exposure / TON,
        max_drawdown_closed_and_reserved=dd,
        attempts=count["known"] + count["unresolved_locked"],
    )


def check_replay(record, feature, row):
    t = int(feature["t0"])
    check_fields(
        record,
        account=feature["jetton"],
        activation_utc=t,
        decision_utc=t + OBSERVE,
        entry_utc=t + OBSERVE + LAG,
        base_fee_bps=int(feature["base_fee_bps"]),
        factory_transaction_hash=feature["factory_hash"],
        position_nanoton=STAKE,
        extra_cost_nanoton=COST,
    )
    for hold in (180, 900):
        cash = record["proceeds_" + str(hold)]
        net = record["net_" + str(hold)]
        require(
            record["exit_utc_" + str(hold)] == t + OBSERVE + LAG + hold
            and net == number(row["strict" + str(hold)])
            and (net is None or net == cash - STAKE - COST),
            "Incorrect replay cash flow",
        )
    require(
        row["status180"] == record["status_180"]
        and row["problem"] == (record["reason_180"] or "").split(" at ")[0],
        "Wrong uncertainty reason",
    )


def verify_economics(out=CURRENT):
    out = Path(out)
    reported = read(out / "metrics.json")
    strict = read(out / "strict.json")
    require(strict["forecasts_sha256"] == digest(out / "forecasts.json"), "Unrelated strict results")
    results = {}
    for key in SPLITS:
        path, checksum = RAW[key]
        item = strict["periods"][key]
        require(checksum == item["source_sha256"] == digest(HOME / path), "Wrong strict source")
        raw = lines(HOME / path)
        inp = {x["account"]: x for x in raw}
        require(len(raw) == len(inp), "Repeated strict record")
        features = table(TABLES / (key + "_features.csv"))
        rows = table(out / (key + "_strict.csv"))
        preds = table(out / (key + "_predictions.csv"))
        labels = table(out / (key + "_labels.csv"))
        for x, r, p, y in zip(features, rows, preds, labels, strict=True):
            check_replay(inp[x["jetton"]], x, r)
            require(
                r["jetton"] == x["jetton"] == p["jetton"] == y["jetton"]
                and r["decision_utc"] == p["decision_utc"] == iso(int(x["t0"]) + OBSERVE)
                and all(r[name] == p[name] for name in ("watch", "value_gate"))
                and all(r[name] == y[name] for name in ("net_main", "net_long"))
                and all(
                    abs(float(r[name]) - float(p[name])) < 1e-12
                    for name in ("p_positive_mark", "estimated_capped_net_ton")
                ),
                "Different strict recommendations",
            )
        reference = reported["periods"][key]
        truth = [int(y["win"]) for y in labels]
        check_probability(
            reference["primary"],
            [(float(p["p_positive_mark"]), y) for p, y in zip(preds, truth, strict=True)],
        )
        check_probability(
            reference["reference"]["reserve_momentum"],
            [(float(p["ref_reserve_momentum"]), y) for p, y in zip(preds, truth, strict=True)],
            [(float(x["reserve_momentum"]), y) for x, y in zip(features, truth, strict=True)],
        )
        for group in ("all", "watch", "value_gate"):
            subset = [r for r in rows if group == "all" or r[group] == "1"]
            times = [
                int(x["t0"])
                for x, r in zip(features, rows, strict=True)
                if group == "all" or r[group] == "1"
            ]
            a = item["groups"][group]
            s = reference["strategies"][group]
            for col, field in (
                ("net_main", "prices"),
                ("strict180", "strict"),
                ("strict900", "strict900"),
            ):
                values = [number(r[col]) for r in subset]
                check_net(a[field], values, times)
                if col == "net_main":
                    check_net(s["estimates"]["primary"], values, times)
                    check_balance(s["simulation"], values, times)
                elif col == "strict180":
                    check_balance(a["one_at_a_time"], values, times)
                    require(
                        dict(Counter(r["problem"] for r in subset if not r[col])) == a["problems"],
                        "Unresolved reasons differ",
                    )
        results[key] = len(rows)
    return results


def verify_refresh(out=LATEST):
    model, sha = load_model(out, latest=True)
    job = read(Path(out) / "fit.json")
    catalog = read(CURRENT / "metrics.json")
    check_fields(
        job,
        source_model=load_model()[1],
        refresh_sha256=digest(ROOT / "tonml/newest.py"),
        source_prices=catalog["label_sha256"],
        tables_sha256=digest(TABLES / "index.json"),
        selection_sha256=digest(CURRENT / "selection.json"),
    )
    for split, expected in job["source_prices"].items():
        require(digest(CURRENT / (split + "_labels.csv")) == expected, "New development labels differ")
    require(model["fit_n"] == 13302 and model["calibration_n"] == 1027, "Wrong chronological refresh")
    return sha


def verify_forward(folder=FORWARD):
    folder = Path(folder)
    choice = read(folder / "selection.json", SELECTION)
    info = read(
        folder / "commitment.json", "5148e28e6bee7272f5071a67fa777ac1c4bd34e68c55e8b081fd797f181ec193"
    )
    check_fields(
        choice,
        plan_sha256=digest(folder / "plan.json"),
        primary=load_model()[1],
        updated=verify_refresh(),
        refresh_sha256=digest(ROOT / "tonml/newest.py"),
    )
    check_fields(
        info,
        selection_sha256=SELECTION,
        count=24,
        forecasts_sha256=digest(folder / "forecasts.jsonl"),
        prefix_file_sha256=digest(folder / "prefixes.jsonl"),
        check_sha256=digest(ROOT / "tonml/newest_check.py"),
    )
    require(
        digest(folder / "curve.jsonl")
        == "8b983836334231a81a79c82fdca7219b981a4b19f8c68c9b1b727a82d8275ce9"
        and digest(folder / "audit.csv")
        == "406478de2e7a3f2638263fbd22bcefab72ceaf5bc8d75cf4316a5a8aba844279",
        "Changed December 28 audit inputs",
    )
    results = read(
        folder / "metrics.json", "f346af7d72c79161f47f798a52c4b7da163d48b99d7a1a5897cd926950d442ac"
    )
    check_fields(
        results, source_sha256=info["source_sha256"], forecasts_sha256=info["forecasts_sha256"], count=24
    )
    curves = {x["account"]: x for x in lines(folder / "curve.jsonl")}
    inputs = lines(folder / "prefixes.jsonl")
    preds = lines(folder / "forecasts.jsonl")
    audit = table(folder / "audit.csv")
    require(
        len(curves) == len(inputs) == len({r["jetton"] for r in preds}) == 24,
        "Wrong cohort for December 28",
    )
    estimators = {"primary": load_model()[0], "updated": load_model(latest=True)[0]}
    for p, r, x in zip(inputs, preds, audit, strict=True):
        features = market_inputs(p)
        check_fields(
            r,
            jetton=features["jetton"],
            t0=features["t0"],
            decision_utc=iso(features["t0"] + OBSERVE),
            prefix_sha256=sha256(encode(p)).hexdigest(),
        )
        t = int(x["t0"])
        require(
            t >= utc("2026-12-28")
            and t == r["t0"]
            and r["jetton"] == x["jetton"]
            and r["prefix_sha256"] == x["prefix_sha256"]
            and r["activation_hash"] == x["activation_hash"]
            and int(x["win"]) == int((number(x["net_main"]) or 0) > 0),
            "Misaligned forward case",
        )
        check_replay(curves[r["jetton"]], x, x)
        for group, model in estimators.items():
            current = market_scores(model, features)
            check_fields(r["models"][group], **current)
            for k, v in current.items():
                raw = x[group + "_" + k]
                require(
                    str(v) == raw if type(v) is bool else abs(float(raw) - v) < 1e-11,
                    "Changed audited score",
                )
    for group in estimators:
        stats = results["models"][group]
        check_probability(
            stats["event"], [(float(x[group + "_p_positive_mark"]), int(x["win"])) for x in audit]
        )
        for rule in ("watch", "value_gate"):
            rows = [x for x in audit if x[group + "_" + rule] == "True"]
            times = [int(x["t0"]) for x in rows]
            for col, key, sim in (
                ("net_main", "marks", "marked_balance"),
                ("strict180", "strict", "strict_balance"),
            ):
                values = [number(x[col]) for x in rows]
                check_net(stats[rule][key], values, times)
                check_balance(stats[rule][sim], values, times)
    return dict(launches=info["count"], models=len(estimators), sealed=True)


def verify_diagnostics():
    from collections import defaultdict, deque

    from .barriers import PUBLICATION, load_extra, probabilities
    from .drift import RELEASE, WINDOW, adjusted, load_snapshot
    from .serving import catalogue, catalogue_data

    require(catalogue() == catalogue_data(), "Changed parameter coverage")
    (model, _), extra, _ = load_extra()
    lock = read(PUBLICATION / "commitment.json")
    require(digest(PUBLICATION / "fit.json") == lock["fit_sha256"], "Modified comparison model")
    fit = read(RELEASE / "fit.json")
    snapshot = load_snapshot()
    drift_report = read(RELEASE / "metrics.json", fit["metrics_sha256"])
    history = defaultdict(lambda: deque(maxlen=WINDOW))
    pending = deque()
    from .core import END

    for key in SPLITS:
        path = RELEASE / (key + "_predictions.csv")
        alternative = PUBLICATION / (key + "_predictions.csv")
        require(
            digest(path) == fit["predictions"][key] and digest(alternative) == lock["files"][key],
            "Changed diagnostic scores",
        )
        data = table(path)
        outcome = table(CURRENT / (key + "_labels.csv"))
        relative = table(alternative)
        p = lines(TABLES / (key + "_prefixes.jsonl"))
        for trained, truth, f, sample in zip(data, outcome, relative, p, strict=True):
            x = market_inputs(sample)
            require(
                trained["jetton"] == truth["jetton"] == f["jetton"] == x["jetton"],
                "Unexpected diagnostic identity",
            )
            original = market_scores(model, x)
            other = probabilities(extra, x, original["p_activity"])
            require(
                abs(other["p_positive_mark"] - float(f["relative_win"])) < 1e-10
                and abs(other["p_loss20_or_unavailable"] - float(f["relative_risk"])) < 1e-10,
                "Relative prefix differs",
            )
            t = x["t0"]
            while pending and pending[0][0] <= t:
                due, k, y = pending.popleft()
                history[k].append((due, y))
            k = trained["key"]
            group = history[k]
            y = int(truth["loss_or_missing"])
            require(
                k == f["group"]
                and int(trained["target"]) == y
                and t == int(trained["t0"])
                and len(group) == int(trained["prior_n"])
                and sum(v for _, v in group) == int(trained["prior_loss"])
                and (group[-1][0] if group else None) == number(trained["newest_available"]),
                "Incorrect feedback chronology",
            )
            params = {
                "method": trained["method"],
                "slope": float(trained["slope"]),
                "intercept": float(trained["intercept"]),
            }
            score = adjusted(original["p_loss20_or_unavailable"], original["p_positive_mark"], params)
            require(abs(score - float(trained["adjusted"])) < 1e-10, "Wrong recalibrated risk")
            pending.append((t + END, k, y))
        report = drift_report["periods"][key]["primary"]
        check_probability(report["updated"], [(float(x["adjusted"]), int(x["target"])) for x in data])
    while pending and pending[0][0] <= utc(snapshot["valid_from"]):
        due, k, y = pending.popleft()
        history[k].append((due, y))
    require(
        {k for k, v in history.items() if v} == set(snapshot["calibration"]), "Wrong snapshot groups"
    )
    for k, v in snapshot["calibration"].items():
        group = history[k]
        check_fields(v, last_mature=group[-1][0], positives=sum(y for t, y in group), n=len(group))
    return dict(periods=len(SPLITS), calibration_groups=len(snapshot["calibration"]))


def verify_walk(out=HOME / "walk/release"):
    from .core import END
    from .mark_plan import ALERT, ORDERS

    out = Path(out)
    result = read(out / "metrics.json")
    require(
        result["plan_sha256"]
        == digest(HOME / "walk/plan.json")
        == "960878b30ca1c51062a95a67333a8ad7f0da726c9d97b785809ec68f5ce59893"
        and result["code_sha256"] == digest(ROOT / "tonml/walk.py")
        and result["reference_model"] == load_model()[1],
        "Wrong chronological model study",
    )
    for name in ("summary.csv", "development_predictions.csv", "ledger.csv"):
        require(result["files"][name] == digest(out / name), "Altered calendar walk " + name)
    rows = table(out / "development_predictions.csv")
    lookup = {r["jetton"]: r for r in table(TABLES / "development_labels.csv")}
    require(len(rows) == len({r["jetton"] for r in rows}), "Repeated fold forecast")
    expected = read(CURRENT / "development.json")
    seq = []
    for _, day, end in ORDERS:
        selected = [r for r in rows if utc(day) <= int(r["t0"]) and int(r["t0"]) + END <= utc(end)]
        seq.extend(selected)
        for r in selected:
            require(
                lookup[r["jetton"]]["t0"] == r["t0"]
                and (r["value_gate"] == "1")
                == (r["watch"] == "1" and float(r["estimated_capped_net_ton"]) > 0)
                and (r["watch"] == "0" or float(r["p_positive_mark"]) >= ALERT),
                "Altered earlier policy",
            )
        pairs = [(float(r["p_positive_mark"]), int(lookup[r["jetton"]]["win"])) for r in selected]
        check_probability(expected[day]["curve_logit"], pairs)
    require(seq == rows, "Walk contains uncovered times")
    groups = {}
    for row in table(out / "ledger.csv"):
        groups.setdefault((row["period"], row["mode"]), []).append(row)
    from .walk_check import reconcile

    reconcile(out, result["periods"], rows, groups)
    for period, scores in result["periods"].items():
        for mode in ("quote", "strict"):
            sample = groups.get((period, mode), [])
            amounts = [number(r["individual_mark_nanoton"]) for r in sample]
            from datetime import datetime

            times = [
                int(datetime.fromisoformat(r["decision_utc"]).timestamp()) - OBSERVE for r in sample
            ]
            probe = scores["rules"]["value_gate"][mode]
            check_net(probe["all_independent"], amounts, times)
            check_balance(probe["one_at_a_time"], amounts, times)
            cash = TON
            until = -1
            for t, net, m in zip(times, amounts, sample, strict=True):
                if t <= until:
                    status = "overlap"
                elif cash < STAKE + COST:
                    status = "insufficient_free_balance"
                else:
                    until = t + LAG + HOLD
                    status = "unresolved_locked" if net is None else "known"
                    delta = net if net is not None else -STAKE - COST
                    cash += delta
                    require(
                        number(m["free_change_at_exit_nanoton"]) == delta
                        and number(m["free_after_scheduled_exit_nanoton"]) == cash
                        and m["scheduled_exit_utc"] == iso(until + OBSERVE),
                        "Different walk balance",
                    )
                require(m["status"] == status, "Incorrect walk funding status")
    return dict(validation_rows=len(rows), separate_periods=len(result["periods"]) - 1)
