"""One explanatory probability path, kept separate from the six-event grid."""

import time

from tonml.core import digest, read, require

from . import arrivals_view, distribution, route_core, second, size_view
from .sources import HOME

OUT = HOME / "route80"
PLAN = "e869f907a42bf23517d4f2c9fc39b3601f0d8d077d00a0deb345e2b32155cc86"
PIN = "663ece26914fa09a658adcaef2aa0db5880d27d8a4e48e31b1f85118adab766e"
REPORT = "b81a3416eaf20614b94f29ab7f13950c41b957be2e1a4a68d47e3f228a3e0de6"
RESERVE = "515dba981e1e8861beb494aea6a1ca5304badb4560fc17868ebaacf5dbdc701a"


def load():
    p = read(OUT / "design.json", PLAN)
    q = read(OUT / "operator.json", PIN)
    require(
        q["plan"] == PLAN
        and p["process"] == arrivals_view.FIT
        and q["engine"] == digest(route_core.__file__)
        and q["recursion"] == digest(arrivals_view.__file__)
        and q["forest"] == digest(distribution.__file__)
        and p["time_ns"] <= q["time_ns"] < p["future"]["start"] * 10**9
        and not q["promotion"]
        and not q["execution_allowed"],
        "Route model",
    )
    size_view.load(PIN)
    return q["op"], q["time_ns"]


def evaluate(bundle, flow, compiled, route, launch, tape):
    row = arrivals_view.evaluate(bundle, flow, compiled, launch, tape)
    row["route"] = None
    if row["demand"] is None:
        return row
    op, ns = route
    t = launch["activation_utc"]
    owner = launch["request_sender"]
    state = second.classify80(
        t, owner, launch["parameters"], tape, covered_until=t + 80
    )
    require(
        state["status"] == "ok" and row["group"] == state["group"], "State mismatch"
    )
    x = second.features(t, owner, tape, state)
    # The above read of arrivals_view checks direction, order, identity and time.
    events = [
        (
            q["event_utc"] - t,
            2 if q["side"] == "sell" else int(q["trader"].upper() == owner.upper()),
        )
        for q in tape
    ]
    w = distribution.weights(bundle[0][0], x)
    r = route_core.infer(op, w, events)
    require(
        abs(r["external"] - row["demand"]["process_probability"]) < 1e-12,
        "Demand mismatch",
    )
    r["size_sensitivity"] = size_view.attach(PIN, op, w, events, row["by_nanoton"], t)
    r.update(
        model=PIN,
        weights_precede_launch=ns < t * 10**9,
        hurdle_nanoton=10**9,
        used_in_policy=False,
        research_only=True,
        execution_allowed=False,
    )
    row["route"] = r
    return row


class Session(arrivals_view.Session):
    def __init__(self, bundle):
        super().__init__(bundle)
        self.route = load()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(
                self.bundle, self.flow, self.arrivals, self.route, launch, tape
            )
        except Exception:  # noqa: BLE001 - decoder details can contain account data
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(
                reason="local_timeout",
                by_nanoton=None,
                payoff=None,
                demand=None,
                route=None,
            )
        return r


def report():
    load()
    q = read(OUT / "report.json", REPORT)
    v = read(HOME / "volume/report.json", RESERVE)
    require(
        q["model"] == PIN
        and q["sample"] == "record"
        and q["metrics"]["n"] == v["sufficient"]["valid"] == 606
        and not (q["promotion"] or q["execution_allowed"] or v["execution_allowed"]),
        "Route evidence",
    )
    return {**q, "sufficient_observed": v["sufficient"]["hits"]}


def overview(q):
    item = q["metrics"]["by_nanoton"]["1000000000"]
    reference = item["arms"]["grid"]
    model = item["arms"]["route"]
    high = model["upper"]
    yield f"При 1 TON порог чистого притока достигнут у {q['sufficient_observed']} из {item['n']}. Расчётный плюс получился у {item['positive']}."
    yield f"Прогноз плюса через приток · Брайер {reference['brier']:.6f} → {model['brier']:.6f} ({model['change_pct']:+.2f}%). AP {reference['ap']:.3f} → {model['ap']:.3f}."
    yield f"В группе от {high['cut']:.2%} было {high['positive']} плюсов из {high['n']}. В среднем за попытку {high['mean_net_ton']:+.4f} TON."
    yield "При исключении десяти создателей преимущество исчезло. Оценка через приток показана отдельно и не меняет основную вероятность."


def describe(route):
    if not route:
        return
    yield f"Для 1 TON · достаточный приток {route['p_sufficient_1ton']:.2%}, оценка чистого плюса через приток {route['by_nanoton']['1000000000']:.2%}."
    yield "Эта экспериментальная оценка не заменяет P(плюс) в таблице."
    yield from size_view.describe(route.get("size_sensitivity"))
