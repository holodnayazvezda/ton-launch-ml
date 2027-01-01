"""Age-80, all-size probability diagnostics, with ordinary fee geometry."""

from __future__ import annotations

import time

from model.engine.common import manifest
from model.engine.common.artifacts import digest, read, require
from model.engine.common.identifiers import HOME
from model.engine.late import eligibility as second
from model.engine.late import probabilities as partition
from model.engine.late import validation as second_view
from model.engine.late.activity import classify80
from model.engine.pricing import reserves as hurdle

ROOT = HOME / "ordinal"
RULE = "fa5c12ea26c93089c818e12ed0ccf86c5715df73676fdffa06504447af490bba"
RESULT = "7fcc66f7a835a38a5265a496c6e399f069c587e0a7edc1e2d99ef53c3cab9e93"
CURVE = "2d29c1649e8495ae04ce3a7f7d7b227a7e4d90bf6ecca07cda65e595f773e1f1"


def load():
    second_view.verify()
    version = read(ROOT / "partition/rule.json", RULE)
    require(
        version["model"] == manifest.OUTCOME_WEIGHTS
        and version["operator"] == digest(partition.__file__)
        and version["future"] == second_view.PLAN
        and CURVE == digest(hurdle.__file__),
        "Different grid model",
    )
    return read(ROOT / "fit.json", manifest.OUTCOME_WEIGHTS), version["issued_ns"]


def cost(view, stake):
    """External gross payment required to break even after full stated costs."""
    if view is None:
        return None
    h = hurdle.solve(view, stake, hurdle.STRESS)
    if h.flat_net is None:
        return {"status": h.status, "flat_net_nt": None, "break_even_nt": None}
    q = view
    x = q.alpha - q.supply - h.held_raw
    y = q.beta + q.raised + h.own_credit
    base = hurdle.BASE
    fee = base + q.base_fee_bps

    def net(amount):
        inflow = amount * base // fee
        taken = x * inflow // (y + inflow)
        gross = (y + inflow) * h.held_raw // (x - taken + h.held_raw)
        return gross * base // fee - stake - hurdle.STRESS

    require(net(0) == h.flat_net < 0, "Roundtrip arithmetic")
    hi = hurdle.ceildiv(h.max_external_credit * fee, base)
    floor = None
    if net(hi) >= 0:
        lo = 0
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if net(mid) >= 0:
                hi = mid
            else:
                lo = mid
        floor = hi
        require(
            net(hi) >= 0 > net(hi - 1)
            and (h.required_payment is None or hi <= h.required_payment),
            "Not minimal",
        )
    return {
        "status": h.status,
        "flat_net_nt": h.flat_net,
        "flat_net_fraction": h.flat_net / stake,
        "break_even_nt": floor,
        "payment_plus20_nt": h.required_payment,
    }


def snapshot(launch, tape):
    p = launch["parameters"]
    keys = ("alpha", "beta", "on_sell_supply", "raising_funds", "base_fee_bps")
    state = {k: p[k] for k in keys}
    x = tape[-1]["circulating_supply_raw"] if tape else 0
    y = tape[-1]["raised_funds_nanoton"] if tape else 0
    if (
        (tape and tape[-1]["graduated"])
        or x >= p["on_sell_supply"]
        or y >= p["raising_funds"]
    ):
        return None
    return hurdle.Snapshot(**state, supply=x, raised=y, graduated=False)


def evaluate(bundle, launch, tape):
    model, issued = bundle
    start = launch["activation_utc"]
    fee = launch["parameters"]["base_fee_bps"]
    require(
        all(
            v["account"] == launch["account"] and start <= v["event_utc"] < start + 80
            for v in tape
        ),
        "Late/foreign",
    )
    base = {
        "token_sha256": second.ident(launch["account"]),
        "activation_utc": start,
        "clock": [80, 85, 245],
        "fee_bps": fee,
        "model": manifest.OUTCOME_WEIGHTS,
        "projection": RULE,
        "training_and_rule_before_launch": issued < start * 10**9,
        "execution_allowed": False,
        "trading_signal": False,
        "calibration_certified": False,
        "coverage_proved": False,
        "research_only": True,
        "by_nanoton": None,
    }
    if fee != 300:
        return {**base, "reason": "other_fee"}
    owner = launch["request_sender"]
    state = classify80(
        start, owner, launch["parameters"], tape, covered_until=start + 80
    )
    if state["status"] != "ok":
        return {**base, "reason": state["status"]}
    if state["group"] not in ("external_interest", "no_external_interest"):
        return {**base, "reason": state["group"]}
    v = second.features(start, owner, tape, state)
    resolved = partition.view(model, v)
    view = snapshot(launch, tape)
    for k, q in resolved.items():
        q["on_boundary"] = [name for name, x in q.items() if x == 0 or x == 1]
        q["single_buy_scenario"] = cost(view, int(k))
    return {**base, "reason": None, "group": state["group"], "by_nanoton": resolved}


class Session:
    def __init__(self):
        from model.engine.baseline import scoring as core

        self.adapter = core.adapter()
        self.bundle = load()

    def one(self, factory, prefix, expected=None):
        start = time.perf_counter_ns()
        try:
            l, events, files = second.ingest(self.adapter, factory, prefix, expected)
            r = evaluate(self.bundle, l, events)
        except Exception:  # noqa: BLE001 - malformed pages contain untrusted text
            raise ValueError("Invalid 80-second evidence") from None
        dt = time.perf_counter_ns() - start
        r.update(
            local_inference_ns=dt, files_sha256=files, over_budget=dt > second.LIMIT
        )
        if r["over_budget"]:
            r.update(reason="local_timeout", by_nanoton=None)
        return r
