"""Pure Uranus v3.1 ordinary-branch diagnostics. All amounts are integer nanoTON.

Clock: [activation, activation+15). Buy at the unmodified visible state, followed
by one external ordinary buy and the complete sale of our position. The result
is a conditional threshold, never an execution guarantee or a model decision.
"""

from __future__ import annotations

from dataclasses import dataclass

TON = 10**9
STAKES = (TON // 10, TON // 2, TON, 2 * TON)
FACTORY = "0:2691DE0F77FC60516E1BF4C2EBCA07F448E7D1D845156BF882B555869D807684"
BASE = 10_000
COST = 6_967_256
STRESS = COST + 10_000_000
CAP = 500
TARGET = 2_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ceildiv(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True, slots=True)
class Snapshot:
    alpha: int
    beta: int
    on_sell_supply: int
    raising_funds: int
    base_fee_bps: int
    supply: int
    raised: int
    graduated: bool
    external_credit: int = 0

    def __post_init__(self):
        fields = (
            self.alpha,
            self.beta,
            self.on_sell_supply,
            self.raising_funds,
            self.base_fee_bps,
            self.supply,
            self.raised,
            self.external_credit,
        )
        require(
            all(type(v) is int and v >= 0 for v in fields), "Only unsigned integers"
        )
        require(
            0 < self.on_sell_supply < self.alpha
            and self.beta > 0
            and self.raising_funds > 0
            and self.base_fee_bps < BASE
            and type(self.graduated) is bool,
            "Invalid curve",
        )
        require(
            self.supply <= self.on_sell_supply
            and (
                self.graduated
                or (
                    self.supply < self.on_sell_supply
                    and self.raised < self.raising_funds
                )
            ),
            "Unknown graduation state",
        )


@dataclass(frozen=True, slots=True)
class Hurdle:
    # Block flags compare the most favorable feasible reserves, even allowing
    # sells before entry. None is used when the branch is unavailable.
    status: str
    entry_impossible: bool | None = None
    target_impossible_after_admission: bool | None = None
    held_raw: int | None = None
    own_credit: int | None = None
    flat_net: int | None = None
    required_credit: int | None = None
    required_payment: int | None = None
    max_external_credit: int | None = None


def snapshot(prefix: dict) -> Snapshot:
    """Reject late transactions instead of silently shifting the decision clock."""
    launch = prefix["launch"]
    t = launch["activation_utc"]
    require(
        prefix["schema"] == "ton-uranus-v3.1-cut-v1"
        and prefix["network"] == "ton-mainnet"
        and prefix["quote"] == "TON"
        and prefix["factory"] == FACTORY,
        "Unsupported input",
    )
    require(
        type(t) is int and prefix["through_utc_exclusive"] == t + 15, "Prefix clock"
    )
    supply = raised = external = lt = 0
    last_t = t
    graduated = False
    owner = launch["request_sender"].upper()
    for e in prefix["events"]:
        require(
            not graduated
            and e["account"].upper() == launch["account"].upper()
            and last_t <= e["event_utc"] < t + 15
            and lt < e["transaction_lt"]
            and e["side"] in ("buy", "sell"),
            "Wrong order, account or future event",
        )
        last_t, lt = e["event_utc"], e["transaction_lt"]
        supply = e["circulating_supply_raw"]
        graduated = e["graduated"]
        delta = e["raised_funds_nanoton"] - raised
        require(
            delta > 0 if e["side"] == "buy" else delta < 0, "Invalid reserve movement"
        )
        if delta > 0 and e["trader"].upper() != owner:
            external += delta
        raised += delta
    return Snapshot(
        **launch["parameters"],
        supply=supply,
        raised=raised,
        graduated=graduated,
        external_credit=external,
    )


def solve(
    p: Snapshot, stake: int, cost: int = COST, *, fee_bps: int | None = None
) -> Hurdle:
    """Exact minimum for a single external buy after entry, and two global bounds.

    Fees apply at entry, external purchase and own exit. The optional fee override
    changes these future calls only. Neither partner fees nor post-graduation
    settlement are included. No float arithmetic is used in this function.
    """
    if fee_bps is None:
        fee_bps = p.base_fee_bps
    require(
        type(stake) is int
        and stake > 0
        and type(cost) is int
        and cost >= 0
        and type(fee_bps) is int
        and 0 <= fee_bps < BASE,
        "Invalid amount, cost or fee",
    )
    if p.graduated:
        return Hurdle("unavailable")
    fee = BASE + fee_bps
    x, y = p.alpha - p.supply, p.beta + p.raised
    credit = stake * BASE // fee
    min_units = ceildiv(stake * x * BASE, (BASE + CAP) * y)
    target = ceildiv(stake * (BASE + TARGET), BASE) + cost
    target_gross = ceildiv(target * fee, BASE)

    # In every ordinary state x' y' >= x y and x' <= alpha. Hence even a full
    # unwind before entry cannot buy more than this many units for this stake.
    y_min = max(p.beta, ceildiv(x * y, p.alpha))
    units_max = min(p.on_sell_supply - 1, p.alpha * credit // (y_min + credit))
    if units_max < min_units or y_min + credit >= p.beta + p.raising_funds:
        return Hurdle("blocked_before_entry", True)
    # Optimistic bound on proceeds over any later ordinary state. Taking the
    # bounds jointly only loosens this bound. A negative flag is not a promise.
    x_min = p.alpha - p.on_sell_supply + 1
    y_max = p.beta + p.raising_funds - 1
    gross_max = min(p.raising_funds - 1, y_max * units_max // (x_min + units_max))
    impossible = gross_max < target_gross

    held = x * credit // (y + credit)
    x1, y1 = x - held, y + credit
    if held < min_units:
        return Hurdle("frozen_entry_above_cap", False, impossible)
    if x1 < x_min or y1 > y_max:
        return Hurdle("frozen_entry_reaches_graduation", False, impossible)

    flat = (y1 * held // x) * BASE // fee - stake - cost
    # A non-graduating external credit F requires
    # floor(x1 * F / (y1 + F)) <= x1 - x_min  and y1 + F <= y_max.
    max_credit = min(y_max - y1, ((x1 - x_min + 1) * y1 - 1) // (x_min - 1))

    def hits(f):
        bought = x1 * f // (y1 + f)
        gross = (y1 + f) * held // (x1 - bought + held)
        return bought > 0 and gross >= target_gross

    if not hits(max_credit):
        return Hurdle(
            "unreachable_single_buy",
            False,
            impossible,
            held,
            credit,
            flat,
            max_external_credit=max_credit,
        )
    low, high = 0, max_credit
    while low + 1 < high:
        mid = (low + high) // 2
        if hits(mid):
            high = mid
        else:
            low = mid
    payment = ceildiv(high * fee, BASE)
    require(
        not impossible
        and payment * BASE // fee == high
        and (payment - 1) * BASE // fee < high,
        "Broken bound",
    )
    return Hurdle(
        "attainable_single_buy",
        False,
        False,
        held,
        credit,
        flat,
        high,
        payment,
        max_credit,
    )


def four(prefix: dict) -> dict[int, Hurdle]:
    visible = snapshot(prefix)
    return {s: solve(visible, s) for s in STAKES}
