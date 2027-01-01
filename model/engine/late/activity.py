"""Pure on-curve one-token research calculation. No I/O, fitted parameters or labels.

Use classify80 on an explicitly sliced prefix to freeze a group. evaluate_one
reports *reserve changes*, not returns, from that same clock at a later horizon.
"""

from __future__ import annotations

from model.engine.pricing.reserves import TON, Snapshot, require, solve


def _facts(t0, creator, parameters, events, stop):
    """Validate a prefiltered, complete ordered TradeEvent stream before `stop`."""
    require(isinstance(creator, str) and creator, "Missing launch request_sender")
    owner = creator.upper()
    params = {
        k: parameters[k]
        for k in ("alpha", "beta", "on_sell_supply", "raising_funds", "base_fee_bps")
    }
    Snapshot(**params, supply=0, raised=0, graduated=False)
    supply = raised = last_lt = 0
    last_t = t0
    graduated_at = None
    at15 = (0, 0, False)
    tape = []
    account = None
    for e in events:
        t, lt = e["event_utc"], e["transaction_lt"]
        require(
            type(t) is int and last_t <= t < stop and type(lt) is int and lt > last_lt,
            "Late, out-of-order or duplicate TradeEvent",
        )
        a = t - t0
        if "age_seconds" in e:
            require(e["age_seconds"] == a, "Age does not match event_utc")
        if "account" in e:
            addr = e["account"].upper()
            require(account is None or addr == account, "Mixed token addresses")
            account = addr
        next_supply, next_raised = (
            e["circulating_supply_raw"],
            e["raised_funds_nanoton"],
        )
        require(
            graduated_at is None
            and type(next_supply) is int
            and type(next_raised) is int
            and next_supply >= 0
            and next_raised >= 0
            and isinstance(e["trader"], str)
            and e["trader"],
            "Unsupported event or curve already migrated",
        )
        delta = next_raised - raised
        actor = e["trader"].upper()
        buyer = None
        grad = e["graduated"]
        if e["side"] == "buy":
            units = next_supply - supply
            require(
                type(grad) is bool
                and delta > 0
                and units > 0
                and (
                    grad
                    or units
                    == (params["alpha"] - supply)
                    * delta
                    // (params["beta"] + next_raised)
                ),
                "Bad ordinary buy",
            )
            if grad:
                require(
                    next_supply == params["on_sell_supply"]
                    or next_raised == params["raising_funds"],
                    "Incomplete graduation flag",
                )
                graduated_at = a
            if actor != owner:
                buyer = actor
        else:
            units = supply - next_supply
            require(
                e["side"] == "sell"
                and (grad is None or grad is False)
                and units > 0
                and delta < 0
                and -delta
                == (params["beta"] + raised) * units // (params["alpha"] - next_supply),
                "Bad reserve debit",
            )
        # The conservative quote model stops at raising_funds. A historical
        # reserve may already exceed that bound before migration is emitted.
        # Keep such chain events for the pressure statistic only.
        require(next_supply <= params["on_sell_supply"], "Supply above the allocation")
        if "jetton_raw" in e:
            require(units == e["jetton_raw"], "Bad token amount")
        if "quote_nanoton" in e:
            require(
                delta == e["quote_nanoton"]
                if delta > 0
                else 0 < e["quote_nanoton"] <= -delta,
                "Bad quote amount",
            )
        last_t, last_lt, supply, raised = t, lt, next_supply, next_raised
        if a < 15:
            at15 = (supply, raised, bool(grad))
        tape.append((a, buyer, delta))
    unavailable = not at15[2] and (
        at15[0] >= params["on_sell_supply"] or at15[1] >= params["raising_funds"]
    )
    visible = (
        None
        if unavailable
        else Snapshot(**params, supply=at15[0], raised=at15[1], graduated=at15[2])
    )
    return visible, graduated_at, tape


def _clock(t0, covered_until, stake_nt):
    require(
        type(t0) is int
        and t0 >= 0
        and type(covered_until) is int
        and covered_until >= t0
        and type(stake_nt) is int
        and stake_nt > 0,
        "Invalid clock or stake",
    )


def _decision(state, graduated, tape, stake_nt):
    if graduated is not None and graduated < 80:
        return {"status": "graduated_by_80", "group": None}
    if state is None:
        return {
            "status": "threshold_unavailable",
            "group": None,
            "quote_status": "reserved",
        }
    quote = solve(state, stake_nt)
    threshold = quote.required_credit
    if threshold is None:
        return {
            "status": "threshold_unavailable",
            "group": None,
            "quote_status": quote.status,
        }
    net = peak = 0
    ext = False
    for a, buyer, delta in tape:
        if a >= 80:
            break
        if buyer:
            ext = True
        if a >= 20:
            net += delta
            peak = max(peak, net)
    group = (
        "above_at_80"
        if net >= threshold
        else "previous_peak_only"
        if peak >= threshold
        else "external_interest"
        if ext
        else "no_external_interest"
    )
    return {
        "status": "ok",
        "group": group,
        "threshold_nt": threshold,
        "external_before_80": ext,
        "net80_nt": net,
        "peak80_nt": peak,
    }


def classify80(t0, creator, parameters, events, *, covered_until, stake_nt=TON):
    """Group using [t0,t0+80) only. Reject any event at or after +80.

    covered_until is an exclusive absolute UTC second established independently
    of event arrival. It should be t0+80 for a complete minimal prefix.
    """
    _clock(t0, covered_until, stake_nt)
    if covered_until < t0 + 80:
        return {"status": "incomplete_80", "group": None}
    state, graduated, tape = _facts(t0, creator, parameters, events, t0 + 80)
    return _decision(state, graduated, tape, stake_nt)
