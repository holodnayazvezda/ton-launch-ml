"""Read the original, confirmed shadow forecasts after a complete journal replay."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

from ton_v2 import market
from tonml.core import iso, read, require

from . import grid, observer, paired, portable, second

WHY = {
    **second.REASONS,
    "no_reading": "нет индивидуального ответа",
    "unconfirmed": "нет двух своевременных чтений",
    "conflict": "изменились входные данные",
    "unmatched": "не подтверждено совпадение первых 15 с",
    "different_clock": "параметры модели зафиксированы позднее запуска",
    "unsupported": "расчёт недоступен",
    "window_incomplete": "сеанс закончился до конца окна",
    "nonpositive_estimate": "ожидаемый результат не положителен",
}
STATES = {"skip": "пропустить", "abstain": "воздержаться", "watch": "наблюдать"}
SAFE = {**observer.SAFE, "realized_outcomes": False}


def _receipts(root, verified, *, start=None):
    payload = (root / "requests.jsonl").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == verified["ledger"], "Ledger changed")
    if start is None:
        start = read(root / "open.json", verified["open"])["start"]
    by_name = {}
    for n, line in enumerate(payload.splitlines(), start=1):
        item = json.loads(line)
        require(item["n"] == n, "Unexpected journal order")
        if "score" in item:
            path = observer.score_path(root, n)
            ack = item["score"]["ack"]
            finished = max(observer.w.utc(ack), observer.w.utc_mono(ack, start))
            by_name[path.name] = path, {**item["score"], "finished_ns": finished}
    return by_name


def _confirmed(index, filename, token, t0, age):
    require(filename in index, "Missing confirmation")
    path, receipt = index[filename]
    row = read(path, receipt["sha"])
    ns = row["local_inference_ns"]
    age_ns = receipt["finished_ns"] - t0 * observer.NS
    require(
        receipt["timely"] is True
        and receipt["clocks_ok"] is True
        and age * observer.NS <= age_ns < (age + 5) * observer.NS
        and 0 <= ns <= portable.CLOCK
        and row["over_budget"] is False
        and row["execution_allowed"] is False
        and row["trading_signal"] is False
        and row["t0"] == t0
        and row["token_sha256" if age == 15 else "token"] == token,
        "Wrong or ineligible confirmation",
    )
    return row, {
        "file": filename,
        "sha256": receipt["sha"],
        "ack_age_ns": age_ns,
        "ack_age_ms": age_ns / 1e6,
        "local_ms": ns / 1e6,
    }


def _unavailable(reason, **metadata):
    return {"by_nanoton": None, "reason": reason, **metadata}


def _profile15(value):
    if value is None:
        return None
    # Keep the original display guard. A later projection would be a different model.
    return {
        "positive": value["p_stressed_positive"]
        if value["marginals_consistent"]
        else None,
        "loss20": value["p_stressed_loss20"],
        "nominal20": value["p_nominal_up20"],
        "miss": value["p_nominal_miss"],
        "capped_roi": value["expected_capped_roi"],
    }


def _early(index, state, token, t0):
    if state is None:
        return _unavailable("no_reading")
    if state["had_conflict"]:
        return _unavailable("conflict")
    if not state["confirmed_in_time"]:
        return _unavailable("unconfirmed")
    name = state["confirmed_ontime_file"]
    require(
        state["first_ontime_file"] and name != state["first_ontime_file"],
        "Missing first reading",
    )
    row, meta = _confirmed(index, name, token, t0, 15)
    panel = row["v3_plus"]
    if not panel["weights_precede_launch"]:
        return _unavailable("different_clock", **meta)
    if panel["by_nanoton"] is None or panel["policy"]["state"] == "abstain":
        return _unavailable(
            panel["policy"]["reason"] or "unsupported", policy=panel["policy"], **meta
        )
    return {
        **meta,
        "reason": None,
        "policy": panel["policy"],
        "source": panel["policy_source"],
        "trades": row["trades"],
        "by_nanoton": {k: _profile15(panel["by_nanoton"][k]) for k in market.KEYS},
    }


def _late(index, state, token, t0):
    if state is None:
        return _unavailable("no_reading")
    if state["conflict"]:
        return _unavailable("conflict")
    if not state["confirmed"]:
        return _unavailable(
            "unconfirmed" if state["full_opportunity"] else "window_incomplete"
        )
    if state["cross"] != "matched":
        return _unavailable("unmatched")
    name = state["confirmed"]
    require(state["first"] and name != state["first"], "Missing first reading at +80")
    row, meta = _confirmed(index, name, token, t0, 80)
    panel = row["grid"]
    if not state["eligible"] or panel["reason"] is not None:
        return _unavailable(panel["reason"] or "unsupported", **meta)
    if not panel["training_and_rule_before_launch"]:
        return _unavailable("different_clock", **meta)
    return {
        **meta,
        "reason": None,
        "by_nanoton": {
            k: {
                key: panel["by_nanoton"][k][key]
                for key in ("positive", "nominal20", "loss20", "miss", "unresolved")
            }
            for k in market.KEYS
        },
    }


def summarize(root, verified):
    """Call only with the result of observer.verify or paired.verify on the same path."""
    early = verified["summary"]
    start = read(root / "open.json", verified["open"])["start"]
    main = _receipts(root, verified, start=start)
    extra = verified.get("age80")
    later = extra["summary"]["scores"] if extra else {}
    second = _receipts(root / paired.SUB, extra, start=start) if extra else {}
    data = []
    counts = Counter()
    for token in early["scores"].keys() | later.keys():
        first = early["scores"].get(token)
        other = later.get(token)
        t0 = (first or other)["t0"]
        require(not other or t0 == other["t0"], "Conflicting activation timestamp")
        now = _early(main, first, token, t0)
        after = _late(second, other, token, t0) if extra else None
        counts[now.get("policy", {}).get("state", "unavailable")] += 1
        data.append(
            {"token_sha256": token, "utc": iso(t0), "age15": now, "age80": after}
        )
    missing = early["activations"] - len(data)
    require(missing >= 0, "Too many activations")
    counts["unavailable"] += missing
    return {
        "schema": "ton-plus-confirmed-review-1",
        "stop": verified["reason"],
        "dual": bool(extra),
        "activations": early["activations"],
        "without_score_record": missing,
        "policy_counts": {k: counts[k] for k in (*STATES, "unavailable")},
        "confirmed_forecasts80": sum(
            bool(r["age80"] and r["age80"]["by_nanoton"]) for r in data
        ),
        "ledger15": verified["ledger"],
        "ledger80": extra["ledger"] if extra else None,
        "launches": sorted(data, key=lambda x: (x["utc"], x["token_sha256"])),
        **SAFE,
    }


def _why(reason):
    return WHY.get(reason, reason)


def describe(q):
    c = q["policy_counts"]
    yield f"Остановка · {q['stop']} · активаций {q['activations']} · без записи {q['without_score_record']}"
    yield f"+15 с · наблюдать {c['watch']} · пропустить {c['skip']} · воздержаться {c['abstain']} · нет оценки {c['unavailable']}"
    if q["dual"]:
        yield f"+80 с · подтверждено прогнозов {q['confirmed_forecasts80']}"
    for item in q["launches"]:
        yield ""
        yield f"{item['utc']} · {item['token_sha256'][:12]}"
        for age in (15, 80):
            view = item[f"age{age}"]
            if view is None:
                continue
            if view["by_nanoton"] is None:
                yield f"+{age} с · нет оценки · {_why(view['reason'])}"
                continue
            whole, part = divmod(view["ack_age_ns"], observer.NS)
            stamp = f"{whole}.{part:09d}".rstrip("0").rstrip(".")
            yield f"+{age} с · подтверждено на {stamp} с · локально {view['local_ms']:.2f} мс"
            if age == 15:
                p = view["policy"]
                detail = f" · {_why(p['reason'])}" if p["reason"] else ""
                yield f"  V3 · {STATES[p['state']]}{detail} · сделок до среза {view['trades']}"
            if age == 80 and (forecast := view.get("demand_replay")):
                note = (
                    "веса уже были готовы"
                    if forecast["weights_precede_launch"]
                    else "веса появились позже"
                )
                yield f"  Покупка с другого адреса в [85, 245) с · {forecast['blended_probability']:.2%} · дополнительный пересчёт, {note}"
            last = "ROI*" if age == 15 else "Неизвестно"
            yield f"  TON       Плюс   Рост ≥20%    Убыток ≥20%   Нет входа   {last:>10}"
            for k in market.KEYS:
                v = view["by_nanoton"][k]
                if v is None:
                    yield f"{int(k) / 1e9:5g} · сумма недоступна"
                    continue
                pos = "—" if v["positive"] is None else grid.percent(v["positive"])
                tail = (
                    f"{v['capped_roi']:+.2%}"
                    if age == 15
                    else grid.percent(v["unresolved"])
                )
                yield f"{int(k) / 1e9:5g}  {pos:>9}   {grid.percent(v['nominal20']):>8}       {grid.percent(v['loss20']):>8}    {grid.percent(v['miss']):>8}   {tail:>10}"
    yield "Таблицы содержат исходные подтверждённые прогнозы. Доход по итогам сеанса не измеряется."
    yield "Возраст указан по более поздней отметке из двух часов. Значения 0* и 100%* обозначают границу модели."
    yield "Рост номинальный. Плюс и риск учитывают стресс. ROI* ограничен сверху. Прочерк скрывает несогласованную оценку."
    if q["dual"]:
        yield "Срезы описывают два отдельных входа. На +80 с неизвестная выплата включена в риск потери."
