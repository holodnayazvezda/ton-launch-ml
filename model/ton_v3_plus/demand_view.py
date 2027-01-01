"""One external-address forecast per launch, independent of order size."""

from __future__ import annotations

import time

from tonml.core import read, require

from . import demand_model as m
from . import distribution, payoff, second

FIT = "97caeaa94a898b7c217102d56003dff64e8e3b1001249f81e6c2d3684d12537b"
REPORT = "9a682436a3ff91a99cc4f4f22b9c1b90afc612f090a3f19b2874f4131fe2d4e8"


def params():
    # Keep the pre-specified recent branch, independently of the ablation estimate.
    doc = m.load(FIT)
    spec = doc["arms"]["recent"]["flow"]["external"]
    require(spec["n"] == 847 and spec["hits"] == 144, "Training coverage")
    return spec, doc["time_ns"]


def report():
    doc = read(m.OUT / "report.json", REPORT)
    require(
        doc["fit"] == FIT
        and doc["sample"] == "record"
        and doc["metrics"]["flow_n"] == 606
        and not doc["promotion"]
        and not doc["execution_allowed"],
        "Demand evidence",
    )
    return doc


def describe_report(doc):
    q = doc["metrics"]["scores"]
    r = q["recent"]["flow"]["external"]
    s = r["vs_constant"]
    a, b = r["upper"], r["rest"]
    yield "Спрос с +85 до +245 с · покупка адресом, отличным от адреса создателя."
    yield f"Таких запусков {r['hits']}/{s['n']}. Ошибка Брайера · частота из обучения {s['reference']:.6f} · модель {s['model']:.6f}."
    yield f"В группе от {r['train_q90']:.2%} по прогнозу спроса покупка была у {a['hits']}/{a['n']}, ниже границы у {b['hits']}/{b['n']}."
    yield f"У первой группы симуляция входа на 1 TON в среднем дала {a['simulated_mean_ton']:+.2%}. Высокий спрос сам по себе не означает прибыль."
    alt = q["all"]
    yield f"Добавка старых примеров изменила ошибку спроса на {-alt['flow']['external']['vs_recent']['reduction_pct']:+.2f}% и общую ошибку по четырём суммам на {-alt['grid']['reduction_pct']:+.2f}%. Для показа оставлены декабрьские веса."


def evaluate(bundle, flow, launch, tape):
    row = payoff.evaluate(bundle, launch, tape)
    params, ns = flow
    row["demand"] = None
    if row["reason"] is not None:
        return row
    t = launch["activation_utc"]
    creator = launch["request_sender"]
    state = second.classify80(
        t, creator, launch["parameters"], tape, covered_until=t + 80
    )
    require(
        state["status"] == "ok" and row["group"] == state["group"], "Inconsistent group"
    )
    x = second.features(t, creator, tape, state)
    row["demand"] = {
        "probability": second.probability(params, x),
        "target": "executed_buy_by_non_creator_address",
        "age_from": 85,
        "age_until_exclusive": 245,
        "fit": FIT,
        "branch": "recent",
        "training_precedes_launch": ns < t * 10**9,
        "used_in_policy": False,
        "execution_allowed": False,
        "research_only": True,
    }
    return row


class Session:
    def __init__(self, bundle):
        self.bundle = bundle
        self.flow = params()
        self.adapter = distribution.Session(bundle[0]).adapter

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(self.bundle, self.flow, launch, tape)
        except Exception:  # noqa: BLE001 - malformed pages contain untrusted text
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None, payoff=None, demand=None)
        return r
