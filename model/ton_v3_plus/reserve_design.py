"""One final scheduled pressure experiment, different from nominal or ordinary payout."""

import time

from tonml.core import digest, encode, read, require

from . import demand_model as m
from . import demand_view
from .sources import HOME, check_write

OUT = HOME / "reserve80"
RULE = OUT / "design.json"
MODEL = OUT / "model.json"
ROWS = OUT / "inputs.json.gz"
HEAD = OUT / "predictions.json.gz"
REPORT = OUT / "report.json"
BASE = ("any", "quarter", "half", "break_even", "twice", "net20")
EXTRA = (
    "net20_40",
    "net40_60",
    "net60_80",
    "buy_exp12",
    "sale_exp12",
    "holder_exit_fraction",
    "new_buyers60",
    "largest_external_share",
    "turnover_fraction",
    "creator_repeat",
)


def lock():
    ns = read(RULE)["time_ns"] if RULE.exists() else time.time_ns()
    future = m.study()["future"]
    require(ns < future["start"] * 10**9, "Freeze missed")
    return check_write(
        RULE,
        encode(
            {
                "time_ns": ns,
                "code": digest(__file__),
                "flow": demand_view.FIT,
                "grid": m.study()["grid"],
                "clock": [80, 85, 245],
                "stake": 10**9,
                "targets": BASE,
                "supplement": EXTRA,
                "group": "Historical Dec13-27 N=847 vs Dec28-31 N=606, reused research sample. Already examined aggregate target counts, previous positive cash outcomes and simulated upper bounds. Only [0,80) prefixes are used before scoring. No new selection.",
                "target": "Change in actual TON reserve on [85,245), including sells and creator, regardless of hypothetical payout uncertainty, compared to minimum net credit in the frozen 1 TON single-purchase cost scenario at 80. Predict positive change, >=25%, 50%, 100%, 200% of breakeven credit and separate credit needed for +20% net. Omit unverified paths from scoring with explicit count. This is not a prediction of realized returns.",
                "model": "With 8 registered inputs and 10 auxiliary inputs from the prefix, estimate six binary logit heads via composite likelihood, L2 strength 10 on scaled slopes plus 10 per difference of adjacent slopes, 1/2 success and 1/2 failure at each intercept. Repair non-monotone predictions with PAVA. No tuning.",
                "controls": "Intercept-only Jeffreys rate, separate ridge10 on the eight standard inputs, same ordinal model with the eight inputs. Use direct 1 TON pre_entry profit probability only in a separate ranking comparison with a different target.",
                "primary": "Compare Brier at reserve breakeven vs independent 8-input ridge. Report average precision, 95% paired bootstrap grouped by creator and omit days. Primary test holds all previous inputs and threshold fixed. Independently validate arithmetic before publication.",
                "secondary": "Compare upper regions defined in advance per model at the higher 90th training percentile. Include rejected attempts and unresolved costs in cash, and a known-only sensitivity. Also show calibration, probability ranking of positive net payout and leave-day effects. No improvements to the trading rule from this sample.",
                "future": future,
                "execution_allowed": False,
                "promotion": False,
            },
            pretty=True,
        ),
    )


if __name__ == "__main__":
    print(lock())
