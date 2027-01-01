"""Age-80, 1 TON, expiry 245. Independent research only, no action/position API."""

from __future__ import annotations

import math
import time

from research.ton_v3_plus_horizon.signal import classify80
from tonml.core import read, require

from .sources import HOME, ident

T = HOME / "second_entry"
FIT = "14c47c308cf5fddf09f0ac0e3e97356d474c428a5bb1047595cdc705ab27c7ef"
DECISION = 80
ENTRY = 85
EXIT = 245
TON = 10**9
LIMIT = 40_000_000
REASONS = {
    "other_fee": "комиссия отличается от 3%",
    "graduated_by_80": "кривая уже закрыта",
    "threshold_unavailable": "порог не вычисляется",
    "above_at_80": "резерв уже достиг расчётного порога",
    "previous_peak_only": "резерв достигал порога ранее",
    "local_timeout": "превышено 40 мс",
}


def weights():
    obj = read(T / "fit.json", FIT)
    require(
        not obj["execution_allowed"]
        and not obj["promotion"]
        and obj["native_candidates"] == 847,
        "Different later model",
    )
    return obj


def features(t0, creator, events, state):
    actors = set()
    last = before = after = sold = 0
    creator_sold = False
    for v in events:
        age = v["event_utc"] - t0
        require(0 <= age < DECISION, "Late transaction")
        who = v["trader"].upper()
        q = v["quote_nanoton"]
        if v["side"] == "sell":
            sold += q
            creator_sold |= who == creator.upper()
        elif who != creator.upper():
            actors.add(who)
            last = age
            if age < 20:
                before += q
            else:
                after += q
    a = state["threshold_nt"]
    require(bool(actors) == state["external_before_80"], "Group mismatch")
    return [
        math.log1p(len(actors)),
        math.log1p(before / TON),
        math.log1p(after / TON),
        math.log1p(sold / TON),
        int(creator_sold),
        (DECISION - last) / DECISION,
        state["net80_nt"] / a,
        math.log1p(a / TON),
    ]


def probability(model, x):
    m = model["logistic"]
    if m is None:
        return model["constant"]
    terms = [m["coef"][0]]
    for value, mean, scale, c in zip(
        x, m["mean"], m["std"], m["coef"][1:], strict=True
    ):
        terms.append(c * max(-5.0, min(5.0, (value - mean) / scale)))
    out = 1 / (1 + math.exp(-math.fsum(terms)))
    require(0 < out < 1, "Invalid fitted probability")
    return out


def score(params, launch, tape):
    """No entry at age 20. The age-15 pressure threshold is a past-state feature."""
    t = launch["activation_utc"]
    fee = launch["parameters"]["base_fee_bps"]
    require(
        all(
            t <= v["event_utc"] < t + DECISION and v["account"] == launch["account"]
            for v in tape
        ),
        "Foreign path",
    )
    base = {
        "token_sha256": ident(launch["account"]),
        "activation_utc": t,
        "fee_bps": fee,
        "clock": [DECISION, ENTRY, EXIT],
        "stake_nanoton": TON,
        "fit_sha256": FIT,
        "models_precede_launch": bool(params["time_ns"] < t * 10**9),
        "trading_signal": False,
        "execution_allowed": False,
        "independent_research": True,
        "completeness_proven": False,
        "probabilities": None,
    }
    if fee != 300:
        return {**base, "reason": "other_fee"}
    who = launch["request_sender"]
    state = classify80(t, who, launch["parameters"], tape, covered_until=t + DECISION)
    if state["status"] != "ok":
        return {**base, "reason": state["status"]}
    if state["group"] not in ("external_interest", "no_external_interest"):
        return {**base, "reason": state["group"]}
    v = features(t, who, tape, state)
    models = params["models"][str(EXIT)]
    probabilities = {k: probability(m, v) for k, m in models.items()}
    return {
        **base,
        "reason": None,
        "group": state["group"],
        "probabilities": probabilities,
        "independent_marginals": True,
        "unknown_counted_as_loss": True,
        "positive_loss_bound_ok": probabilities["positive"] + probabilities["loss20"]
        <= 1,
    }


def ingest(adapter, factory, prefix, expected=None):
    """Only accept finalized raw pages. The caller must supply exactly [0,80)."""
    engine, first = adapter
    pair, rows, src = engine._read_pair(factory, prefix, expected, first)
    feed = first.probe.feed
    idx = feed.idx
    launch = feed.activation(pair, rows)
    t = launch["activation_utc"]
    require(
        t >= 1798416000 and (t + DECISION) * 10**9 <= time.time_ns(),
        "Out of sample or incomplete clock",
    )
    require(rows[0]["now"] == t and rows[-1]["now"] < t + DECISION, "Late row")
    msg = rows[0]["in_msg"]
    require(
        all(
            idx.number(msg[k]) == idx.number(pair[1][k])
            for k in ("created_at", "created_lt")
        ),
        "Genesis envelope",
    )
    tape = []
    state = (0, 0, False)
    for tx in rows:
        require(t <= tx["now"] < t + DECISION, "Late transaction")
        record = idx.transaction(tx, t)
        event = idx.trade(tx, record)
        if event is not None:
            state = idx.curve_step(launch["parameters"], state, record, event)
            tape.append(event)
    return launch, tape, src["files_sha256"]


class Session:
    def __init__(self):
        import ton_final_core as core

        self.adapter = core.adapter()
        self.params = weights()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, sources = ingest(self.adapter, factory, prefix, expected)
            row = score(self.params, launch, tape)
        except Exception:  # noqa: BLE001 - malformed user pages must never echo raw payloads
            raise ValueError("Invalid 80-second evidence") from None
        elapsed = time.perf_counter_ns() - start
        row.update(
            local_inference_ns=elapsed,
            files_sha256=sources,
            over_budget=elapsed > LIMIT,
        )
        if elapsed > LIMIT:
            row.update(reason="local_timeout", probabilities=None)
        return row


def describe(rows):
    yield "Второй прогноз · исследование · 1 TON · решение +80 с · вход +85 с · выход +245 с"
    for r in rows:
        prefix = r["token_sha256"][:12]
        when = (
            f" · {r['local_inference_ns'] / 1e6:.2f} мс"
            if "local_inference_ns" in r
            else ""
        )
        if r["reason"]:
            yield f"{prefix} · нет оценки · {REASONS[r['reason']]}{when}"
            continue
        p = r["probabilities"]
        seen = "есть" if r["group"] == "external_interest" else "нет"
        yield f"{prefix} · покупки с других адресов {seen}{when}"
        yield f"  Чистый плюс {p['positive']:.2%} · номинальные +20% {p['gain20']:.2%} · убыток от 20% при стрессе {p['loss20']:.2%}"
        if not r["positive_loss_bound_ok"]:
            yield "  Прогнозы противоречат друг другу."
    yield "Неизвестная выплата учитывается как потеря всей суммы и затрат."
    yield "Отдельный эксперимент. Эти вероятности не управляют покупками."
