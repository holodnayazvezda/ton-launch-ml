"""Portable per-token replay. The model never receives labels or saved outputs."""

from __future__ import annotations

import math
from statistics import fmean

import ton_final_core as core
from ton_v2 import market, release
from tonml.core import digest, iso, read, require

from . import exhibit, grid, portable

STATES = {"skip": "пропустить", "abstain": "воздержаться", "watch": "наблюдать"}
from .sources import HOME, ident

GROUPS = ("original", "extension")
EXPECTED = {
    "original": "8a4beddc84045e48511889685f7f8641dad6f4e10495363411871c7c1e37da38",
    "extension": "4e27e5af6bcee66faa27d530b566f6806927dac0f6c6c7997133db327de2cde1",
}
EXAMPLES = HOME / "field_examples"


def _inputs(token, view):
    px = view["prefix"]
    a = px["launch"]
    t = a["activation_utc"]
    require(
        set(view)
        == {"prefix", "records", "flags", "files_sha256", "matched_expected_sha256"}
        and set(a)
        == {
            "account",
            "activation_utc",
            "initial_buy_nanoton",
            "parameters",
            "request_sender",
        }
        and ident(a["account"]) == token
        and px["through_utc_exclusive"] == t + 15
        and all(
            t <= x["utime"] < t + 15 and x["account"] == a["account"]
            for x in view["records"]
        )
        and all(
            t <= x["event_utc"] < t + 15 and x["account"] == a["account"]
            for x in px["events"]
        ),
        "Invalid 15-second prefix",
    )


def _later(px, events):
    a = px["launch"]
    t = a["activation_utc"]
    same = [e for e in events if e["event_utc"] < t + 15]
    require(
        all(
            t <= e["event_utc"] < t + 80 and e["account"] == a["account"]
            for e in events
        )
        and len(same) == len(px["events"])
        and all(
            all(e[k] == v for k, v in x.items())
            for e, x in zip(same, px["events"], strict=True)
        ),
        "Two clock prefixes do not agree",
    )


def _score15(model, view):
    # Keep a verified closed curve as an abstention, using the same evidence
    # checks as the public adapter. All other errors still abort this replay.
    row = model._checked(view)
    if row["profiles"] is None:
        record = core.combine([row], release.rt.MODEL, source="archived_example")
        require(record["status"] != "conflict", "Single reading conflict")
        return model._closed(record)
    return model._finish([row], [view], "archived_example")


def predict(groups):
    model = portable.Predictor(preload=False)
    grid_model = grid.load()
    early, late, checks = {}, {}, {}
    forecasts = {}
    for group in groups:
        root = EXAMPLES / group
        early[group] = read(root / "age15.json")
        checks[group] = {"first": digest(root / "age15.json")}
        forecasts[group] = {}
        for token, view in early[group].items():
            _inputs(token, view)
            item = _score15(model, view)
            require(
                item["token_sha256"] == token
                and item["v3_plus"]["weights_precede_launch"]
                and not item["execution_allowed"]
                and item["v3"]["policy"] == item["v3_plus"]["policy"],
                "Unexpected field forecast",
            )
            forecasts[group][token] = {
                "t0": item["t0"],
                "prefix": item["prefix_sha256"],
                "forecast": item["v3_plus"],
                "age80": None,
            }
    # Only open the longer prefixes after ALL 15-second predictions are ready.
    for group in groups:
        root = EXAMPLES / group
        late[group] = read(root / "age80.json")
        checks[group]["second"] = digest(root / "age80.json")
        require(late[group].keys() <= early[group].keys(), "Extra second reading")
        for token, events in late[group].items():
            px = early[group][token]["prefix"]
            _later(px, events)
            out = grid.evaluate(grid_model, px["launch"], events)
            require(
                out["training_and_rule_before_launch"] and not out["execution_allowed"],
                "Incorrect age80 stamp",
            )
            forecasts[group][token]["age80"] = out
    return forecasts, checks


def amounts(forecast, outcomes, first):
    values = forecast["by_nanoton"]
    if not values:
        require(not outcomes or not any(outcomes.values()), "Missing estimates")
        return None
    require(set(values) == set(outcomes) == set(market.KEYS), "Wrong stakes")
    result = {}
    for k, item in values.items():
        y = outcomes[k]
        if not item or not y:
            require(not (first and (item is None) != (y is None)), "Incomplete payout")
            result[k] = None
            continue
        pnl = y["pnl"] if first else y["stressed"]
        status = y["cash_status"] if first else y["status"]
        require(
            type(pnl) is int and status in ("miss", "unknown", "strict", "bounded"),
            "Unrecognised payout",
        )
        if first:
            require(
                y["positive"] is (pnl > 0)
                and y["tail"] is (pnl * 5 <= -int(k))
                and y["target"] == min(1.0, pnl / int(k)),
                "Inconsistent return",
            )
            profile = {
                "positive": item["p_stressed_positive"]
                if item["marginals_consistent"]
                else None,
                "loss20": item["p_stressed_loss20"],
                "nominal20": item["p_nominal_up20"],
                "miss": item["p_nominal_miss"],
                "capped_roi": item["expected_capped_roi"],
            }
        else:
            profile = {
                key: item[key]
                for key in ("positive", "nominal20", "loss20", "miss", "unresolved")
            }
        result[k] = {**profile, "simulated_pnl_nanoton": pnl, "status": status}
    return result


def compare(group, replay, checks):
    first = group == "original"
    base = HOME / ("forward" if first else "extension_hour") / "after.json"
    reference = read(base)
    require(EXPECTED[group] is not None, "Unsealed sample")
    doc = read(EXAMPLES / group / "comparison.json", EXPECTED[group])
    expected = doc["rows"]
    local = read(HOME / ("field.json" if first else "extension_hour/delivery.json"))
    dual = read(HOME / "age80_field.json") if first else local
    paired = {r["token"]: r for r in local["pairs"]}
    paired80 = {r["token"]: r for r in dual["pairs"]}
    require(
        doc["group"] == group
        and doc["survey"] == digest(base)
        and all(doc[k] == v for k, v in checks.items())
        and expected.keys() == replay.keys() == paired.keys()
        and len(paired) == len(local["pairs"]) == reference["statistics"]["n"]
        and {k for k, q in replay.items() if q["age80"] is not None} == paired80.keys()
        and len(paired80) == len(dual["pairs"])
        and not (doc["execution_allowed"] or doc["training"]),
        "Unmatched sample or file",
    )
    rows = []
    losses = []
    for token, pred in sorted(replay.items(), key=lambda x: (x[1]["t0"], x[0])):
        raw = expected[token]
        x, y = pred["forecast"], pred["age80"]
        require(
            pred["prefix"] == raw["prefix"]
            and pred["t0"] == raw["t0"] == paired[token]["t0"],
            "Unpaired forecast",
        )
        exhibit._match(x, raw["forecast"])
        confirmed = bool(
            paired[token]["states"]["twice_same_inside"]
            if first
            else paired[token]["counts"]["confirmed_same15"]
        )
        if first:
            require(
                paired[token]["archived_action"] == x["policy"]["state"], "Wrong action"
            )
        a = amounts(x, raw["outcomes"], True)
        if a and any(a.values()):
            losses.append(
                fmean(
                    (
                        x["by_nanoton"][k]["p_stressed_positive"]
                        - int(v["simulated_pnl_nanoton"] > 0)
                    )
                    ** 2
                    for k, v in a.items()
                    if v
                )
            )
        later = raw["age80"]
        require((y is None) == (later is None), "Changed second scope")
        b = None
        if y is not None:
            exhibit._match(y, later["forecast"])
            pair = paired80[token]
            require(pair["t0"] == raw["t0"], "Unpaired later forecast")
            confirmed80 = bool(
                pair["states"]["confirmed_eligible_same_inside"]
                if first
                else pair["counts"]["eligible_confirmed_same80"]
            )
            b = {
                "confirmed": confirmed80,
                "reason": y["reason"],
                "by_nanoton": amounts(y, later["outcomes"], False),
            }
        rows.append(
            {
                "utc": iso(raw["t0"]),
                "token_sha256": token,
                "age15": {
                    "policy": x["policy"],
                    "confirmed": confirmed,
                    "by_nanoton": a,
                },
                "age80": b,
            }
        )
    stats = reference["statistics"]
    require(
        len(losses) == stats["active"]
        and (
            not losses
            or math.isclose(
                fmean(losses),
                stats["plus"]["loss"]["positive"],
                rel_tol=1e-12,
                abs_tol=1e-14,
            )
        ),
        "Different Brier score",
    )
    return rows


def replay(groups=GROUPS):
    predictions, checks = predict(groups)
    return {k: compare(k, predictions[k], checks[k]) for k in groups}


def describe(items):
    def pair(r):
        if r is None:
            return "вне окна"
        q = (r["by_nanoton"] or {}).get("1000000000")
        if not q:
            return "нет оценки"
        chance = grid.percent(q["positive"]) if q["positive"] is not None else "—"
        mark = "" if r["confirmed"] else "*"
        return f"{chance} / {q['simulated_pnl_nanoton'] / 1e9:+.6f}{mark}"

    yield ""
    yield "Сценарии для 1 TON · вероятность чистого плюса / результат симуляции в TON."
    yield "UTC       Токен         Решение       +15 с                  +80 с"
    for group, name in zip(
        GROUPS, ("Первые пять часов", "Дополнительный час"), strict=True
    ):
        yield name
        for row in items[group]:
            a = row["age15"]
            mode = STATES[a["policy"]["state"]]
            yield f"{row['utc'][11:19]}  {row['token_sha256'][:12]}  {mode:<12}  {pair(a):<21}  {pair(row['age80'])}"
        if not items[group]:
            yield "  В этом окне нет подходящих запусков."
    yield "Срезы пересчитаны по отдельным префиксам до чтения выплат. В JSON доступны четыре суммы."
    yield "«Вне окна» означает, что период повторного наблюдения ещё не начался."
    yield "Звёздочкой отмечены прогнозы без двух своевременных чтений, совпадающих с архивом."
    yield "Для неизвестного исхода учтено полное списание. Сценарии на разных срезах нельзя складывать."
