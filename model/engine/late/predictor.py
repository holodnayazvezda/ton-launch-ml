"""Optional diagnostic at age 80. The route estimate cannot change the trade policy."""

import time

from model.engine.common.artifacts import digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import arrivals, buyer_mix, distribution, eligibility, sensitivity

OUT = HOME / "route80"
PLAN = "07174cc967a8b94f76266ab43c1f8b14fe13f72a4e0edee8e5dba04a26f80569"
PIN = "45923dfc3b63bcd05d395872ca5514f7312df7da381755c66d50033ecc6c2e1e"


def load():
    plan = read(OUT / "design.json", PLAN)
    operator = read(OUT / "operator.json", PIN)
    require(
        operator["plan"] == PLAN
        and plan["process"] == arrivals.FIT
        and operator["engine"] == digest(buyer_mix.__file__)
        and operator["recursion"] == digest(arrivals.__file__)
        and operator["forest"] == digest(distribution.__file__)
        and plan["time_ns"] <= operator["time_ns"] < plan["future"]["start"] * 10**9
        and not operator["promotion"]
        and not operator["execution_allowed"],
        "Route model",
    )
    sensitivity.load(PIN)
    return operator["op"], operator["time_ns"]


def evaluate(bundle, flow, compiled, route, launch, tape):
    row = arrivals.evaluate(bundle, flow, compiled, launch, tape)
    row["route"] = None
    if row["demand"] is None:
        return row
    operator, issued_ns = route
    activation_utc = launch["activation_utc"]
    owner = launch["request_sender"]
    state = eligibility.classify80(
        activation_utc,
        owner,
        launch["parameters"],
        tape,
        covered_until=activation_utc + 80,
    )
    require(
        state["status"] == "ok" and row["group"] == state["group"], "State mismatch"
    )
    features = eligibility.features(activation_utc, owner, tape, state)
    # Event codes follow the fitted route model: external buy, creator buy, sale.
    creator = owner.upper()
    events = [
        (
            event["event_utc"] - activation_utc,
            2 if event["side"] == "sell" else int(event["trader"].upper() == creator),
        )
        for event in tape
    ]
    weights = distribution.weights(bundle[0][0], features)
    route_estimate = buyer_mix.infer(operator, weights, events)
    require(
        abs(route_estimate["external"] - row["demand"]["process_probability"]) < 1e-12,
        "Demand mismatch",
    )
    route_estimate["size_sensitivity"] = sensitivity.attach(
        PIN, operator, weights, events, row["by_nanoton"], activation_utc
    )
    route_estimate.update(
        model=PIN,
        weights_precede_launch=issued_ns < activation_utc * 10**9,
        hurdle_nanoton=10**9,
        used_in_policy=False,
        research_only=True,
        execution_allowed=False,
    )
    row["route"] = route_estimate
    return row


class Session(arrivals.Session):
    def __init__(self, bundle):
        super().__init__(bundle)
        self.route = load()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            launch, tape, files = eligibility.ingest(
                self.adapter, factory, prefix, expected
            )
            forecast = evaluate(
                self.bundle, self.flow, self.arrivals, self.route, launch, tape
            )
        except Exception:  # noqa: BLE001 - decoder details can contain account data
            raise ValueError("Invalid 80-second evidence") from None
        elapsed_ns = time.perf_counter_ns() - start
        forecast.update(
            local_inference_ns=elapsed_ns,
            files_sha256=files,
            over_budget=elapsed_ns > eligibility.LIMIT,
        )
        if forecast["over_budget"]:
            forecast.update(
                reason="local_timeout",
                by_nanoton=None,
                payoff=None,
                demand=None,
                route=None,
            )
        return forecast
