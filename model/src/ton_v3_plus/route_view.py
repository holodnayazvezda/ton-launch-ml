import time

from tonml.core import digest, read, require

from . import arrivals_view, distribution, route_core, second, size_view
from .sources import HOME

OUT = HOME / "route80"
PLAN = "b90a3bae6fe55c2d529c6bc0bc441f24c6568475d4f099fdcd04266c63b2b78c"
PIN = "5378954c62a2f5c7509414d7fc92fdbcc2aabd5fb19d11a093ec7f7a57eaa3a4"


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
