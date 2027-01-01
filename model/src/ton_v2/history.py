"""Independent chronological replay. Serving weights are never assigned to earlier dates."""

from __future__ import annotations

import gzip
import json
import math
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from statistics import fmean

from tonml.core import TON, iso, read, require

from . import heads, release
from . import kernel as k
from . import market as m

MANIFEST = "62ab17f207e8ad23261266ddeaf4eb52a6ef748dd314e0bd8cac6e3750ae8a2d"
FOLDER = release.BASE / "runtime/history"


def payload(name):
    doc = read(FOLDER / "manifest.json", MANIFEST)
    require(
        doc["model"] == release.BUNDLE
        and not doc["execution_allowed"]
        and name in doc["files"],
        "Different replay",
    )
    path = FOLDER / (name + ".json.gz")
    require(path.resolve() == path, "Indirect replay")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == doc["files"][name], "Incorrect development file")
    return json.loads(gzip.decompress(raw))


def forward(sample, cut):
    require(
        cut["cut"] == sample["cut"] == m.fm.day_cut(sample["t0"])
        and max(cut["last"], cut["last_extended"]) <= cut["cut"] < sample["t0"]
        and 0 <= cut["seen"] <= cut["seen_extended"],
        "Incorrect training boundary",
    )
    models = cut["weights"]
    if models["cash"]["kind"] == "prior":
        # Unfitted correction. Use zero contributions before the 500-launch threshold.
        models = {**models, "cash": {"kind": "prior", "w": [0.0] * len(m.NAMES)}}
    scores = {}
    for j, key in enumerate(m.KEYS):
        if key not in sample["base"]:
            continue
        v = sample["base"][key]
        p = k.compute(models, sample["parts"], j, v)
        scores[key] = {
            **p,
            "p_up20": v[5] + v[6],
            "p_up20_delay_5_10": v[6],
            "p_missed": v[0],
            "table_risk": heads.base_cash(cut["risk_table"], v, j),
        }
    choice = (
        k.decision(scores)
        if cut["seen"] >= 500
        else {"state": "abstain", "reason": "warmup", "stake_nanoton": None}
    )
    return {
        "token": sample["token"],
        "t0": sample["t0"],
        "issuer": sample["issuer"],
        "cut": sample["cut"],
        "seen": cut["seen"],
        "seen_risk": cut["seen_extended"],
        "profiles": scores,
        "decision": choice,
        "execution_allowed": False,
    }


def simulate(offers, truth):
    capital = 10 * TON
    busy_until = 0
    used = set()
    halt = False
    results = []
    skipped = Counter()
    for item in sorted(offers, key=lambda p: (p["t0"], -p["roi"], p["token"])):
        now = item["t0"] + m.CLOSE
        owner = item["issuer"], now // m.DAY
        amount = item["stake"]
        if now <= busy_until:
            skipped["reserved"] += 1
        elif halt:
            skipped["unknown_halt"] += 1
        elif owner in used:
            skipped["issuer_limit"] += 1
        elif capital < amount + k.e.COST:
            skipped["budget"] += 1
        else:
            used.add(owner)
            busy_until = item["t0"] + m.READY
            _, pnl, status = truth[item["token"]][str(amount)]
            results.append(
                {
                    "token": item["token"],
                    "issuer": item["issuer"],
                    "t0": item["t0"],
                    "matured": busy_until,
                    "stake": amount,
                    "score": item["roi"],
                    "before": capital,
                    "pnl": pnl,
                    "after": capital + pnl,
                    "outcome": ["refused", "unknown", "known"][status],
                }
            )
            capital += pnl
            halt = status == 1
    return results, dict(skipped)


def small_case(row, inputs, checkpoints):
    sample = inputs[row["token"]]
    baseline = sample["input"]
    px = sample["prefix"]
    require(
        m.token(px["launch"]["account"]) == row["token"] == baseline["token"]
        and px["launch"]["activation_utc"] == row["t0"],
        "Wrong launch",
    )
    cut = checkpoints[str(baseline["cut"])]
    require(
        all(
            v[1] <= cut["cut"]
            for group in sample["state"].values()
            for v in group.values()
        ),
        "Future roles",
    )
    parts = m.common(px, sample["state"])
    require([list(a) for a in parts] == baseline["parts"], "Feature replay mismatch")
    decision = forward({**baseline, "parts": parts}, cut)
    stake = decision["decision"]["stake_nanoton"]
    require(
        stake == row["stake"]
        and math.isclose(
            row["score"],
            decision["profiles"][str(stake)]["expected_capped_roi"],
            abs_tol=1e-12,
        ),
        "Historical decision changed",
    )
    return {
        **decision,
        "trades": len(px["events"]),
        "outcome": row["outcome"],
        "pnl": row["pnl"],
        "kind": "historical_fold",
    }


def selected(rows):
    inputs = payload("examples")
    checkpoints = payload("folds")
    return [small_case(r, inputs, checkpoints) for r in rows]


def full():
    # First pass computes all forecasts. No outcomes are loaded at this point.
    checkpoints = payload("folds")
    rows = payload("inputs")
    require(len(rows) == 7735 and len(checkpoints) == 154, "Unexpected calendar")
    times = [r["t0"] + m.READY for r in rows]
    require(times == sorted(times), "Incorrect arrival order")
    signals = []
    offers = []
    eligibility = 0
    for sample in rows:
        cut = checkpoints[str(sample["cut"])]
        require(bisect_right(times, cut["cut"]) == cut["seen"], "Missing mature launch")
        out = forward(sample, cut)
        signals.append(
            (
                out["token"],
                [
                    (
                        key,
                        p["expected_capped_roi"],
                        p["p_stressed_loss20"],
                        p["roi_components"]["posterior"],
                        p["table_risk"],
                    )
                    for key, p in out["profiles"].items()
                ],
            )
        )
        eligibility += int(cut["seen"] >= 500)
        if out["decision"]["state"] == "watch":
            amount = out["decision"]["stake_nanoton"]
            offers.append(
                {
                    "token": out["token"],
                    "issuer": out["issuer"],
                    "t0": out["t0"],
                    "stake": amount,
                    "roi": out["profiles"][str(amount)]["expected_capped_roi"],
                }
            )
    truth = dict(payload("outcomes"))
    require(
        len(truth) == len(signals) == len({t for t, _ in signals}),
        "Different label count",
    )
    totals = []
    profiles = 0
    for token, options in signals:
        observed = truth[token]
        require(len(observed) == len(options) > 0, "Different scenario count")
        cells = []
        for key, cash, risk, base, guide in options:
            y, pnl, status = observed[key]
            amount = int(key)
            require(
                status in range(3) and y in range(7) and pnl >= -amount - k.e.COST,
                "Target bounds",
            )
            target = min(1.0, pnl / amount)
            hit = pnl * 5 <= -amount
            cells.append(
                (
                    (cash - target) ** 2,
                    (risk - hit) ** 2,
                    (base - target) ** 2,
                    (guide - hit) ** 2,
                )
            )
            profiles += 1
        totals.append(tuple(map(fmean, zip(*cells, strict=True))))
    metrics = dict(
        zip(
            ("roi", "risk", "roi_base", "risk_base"),
            map(fmean, zip(*totals, strict=True)),
            strict=True,
        )
    )
    receipts, skips = simulate(offers, truth)
    labels = [truth[o["token"]][str(o["stake"])] for o in offers]
    return {
        "metrics": metrics,
        "active": len(signals),
        "profiles": profiles,
        "eligible": eligibility,
        "offers": len(offers),
        "nominal": sum(y >= 5 for y, _, _ in labels),
        "positive": sum(cash > 0 for _, cash, _ in labels),
        "ledger": receipts,
        "skipped": skips,
        "execution_allowed": False,
    }


def checked(card=None):
    data = full()
    if card is None:
        from . import evidence

        card = evidence.card()
    orig = card["development"]
    for key in ("active", "profiles", "eligible", "offers", "nominal", "positive"):
        require(data[key] == orig[key], "Changed forecast count")
    for key, value in data["metrics"].items():
        require(
            math.isclose(value, orig[key], abs_tol=1e-12), "Historical average changed"
        )
    require(data["skipped"] == card["cash_paper"]["skipped"], "Different paper filters")
    for got, ref in zip(data["ledger"], card["ledger"], strict=True):
        release.rt._agree(got, ref)
    return data


def present(case, *, explain=False):
    yield "Исторический прогноз с весами своего периода"
    yield f"  Запуск {iso(case['t0'])}   {case['token'][:12]}    сделок за 15 с {case['trades']}"
    yield f"  Граница обучения {iso(case['cut'])}    запусков для ROI {case['seen']}, для риска {case['seen_risk']}"
    yield "    TON    рост ≥20%    с задержкой    без входа    риск ≥20%    оценка ROI"
    for key in m.KEYS:
        p = case["profiles"].get(key)
        if not p:
            continue
        yield (
            f"{int(key) / TON:7g}{p['p_up20']:12.2%}{p['p_up20_delay_5_10']:15.2%}"
            f"{p['p_missed']:13.2%}{p['p_stressed_loss20']:13.2%}{p['expected_capped_roi']:+14.2%}"
        )
    a = case["decision"]["stake_nanoton"]
    yield f"  Выбор для симуляции {a / TON:g} TON."
    if explain:
        from .console import explain_roi

        selected = case["profiles"][str(a)]
        yield from explain_roi(selected)
        yield f"    Оценка дохода с ограничением выигрыша {selected['expected_capped_pnl_ton']:+.6f} TON."
        yield "  После расчёта прогноза сравниваем его с результатом без ограничения выигрыша."
    why = {
        "unknown": "неизвестный исход, полное списание",
        "refused": "вход не состоялся",
        "known": "расчёт по нижней границе",
    }
    yield f"  Результат симуляции {case['pnl'] / TON:+.6f} TON ({why[case['outcome']]})."
    yield "  Изначальные вероятности роста взяты из архива. Оценки ROI и риска пересчитаны."
