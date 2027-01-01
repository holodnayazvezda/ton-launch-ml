"""Specification for the second model, before consuming any new indexed outcomes."""

from .core import DATA, HOME, digest, encode, require, save

COST = 6_967_256
STAKE = 100_000_000
LAG = 5
HOLD = 180
ORDERS = (
    ("2026-07-01", "2026-07-11", "2026-07-25"),
    ("2026-07-11", "2026-07-25", "2026-08-15"),
    ("2026-07-25", "2026-08-15", "2026-09-01"),
    ("2026-08-15", "2026-09-01", "2026-10-01"),
)
LATER = ("2026-09-01", "2026-10-01", "2026-11-28")
START = "2026-06-01"
OMIT = ("2026-11-16",)
CHECKPOINT = HOME / "marks_v2"
INDEXED = DATA / "ton_ml_indexed"
SOURCE_DIRS = (INDEXED / "jun_jul", INDEXED)
ALGORITHMS = ("flow_logit", "curve_logit", "flow_tree", "curve_tree", "two_stage_curve")
BASELINES = ("buy_ton", "late_buy_ton", "buyers", "other_buy_ton", "reserve_momentum", "late_pressure")
ALERT = 0.20
HIGH_QUANTILE = 0.90
PLAN = dict(
    schema=2,
    study="Uranus v3.1 indexed activations. Independent of other launchpads, pools and old fitted weights.",
    universe="Factory transactions 2026-06-01..2026-11-27 UTC, include empty tokens, report technical gaps separately.",
    development=ORDERS,
    later=LATER,
    group_by="activation time. All prediction and price windows must end within a split.",
    purge_seconds=1025,
    omit_factory_dates=OMIT,
    initial_budget_ton=1,
    exit_stake_nanoton=STAKE,
    decision=60,
    entry_lag=LAG,
    hold=HOLD,
    additional_cost_nanoton=COST,
    inputs="events in [0,60) and original curve parameters only. No account IDs, age of archive or later lifecycle.",
    target="Observed positive impact-adjusted curve mark at age 245 after a virtual buy at age 65. "
    "Unavailable marks are not positive observations. Their value is never imputed as an observed return.",
    price="Freeze other realised flows. Add our own buy credit and units to the observed state at exit. "
    "Both orders precede simultaneous events. These marks do not prove execution.",
    primary_metric="Mean of validation average precision (AP) over four calendar periods. Ties: lower mean log loss, then name.",
    probability_metrics=["AP using complete score ties", "Brier", "log loss", "calibration bins"],
    candidates=ALGORITHMS,
    references=BASELINES,
    activity="A trade on the curve in [65,245), regardless of price.",
    registered_primary_contrast="AP difference from activity-only rank and raw late volume, paired blocks of 3 UTC days",
    policy="Watch p>=0.20, separately q90 from all calibration scores. "
    "Diagnostic decision requires p>=0.20 and estimated capped marked net > 0. No automatic orders.",
    decision_estimate="Use only training/calibration outcomes. Clip positive targets to +0.10 TON. "
    "Price unknown is a full-outlay loss for conservative training of the value gate only. "
    "Compare on realized untrimmed marks, report any unavailable case and stress loss separately.",
    gate_model="Regularized shallow gradient-boosted squared-error regression on curve features. "
    "A separate estimator for the expected capped value. Never optimize the threshold on later samples.",
    scenarios={
        "lags": [5, 15, 30, 60],
        "holds": [180, 900],
        "cost_nanoton": [0, COST, 15_000_000, 25_000_000, 40_000_000],
        "timing": "Report simultaneous-second conflicts and counts without these conflicts.",
        "alternative": "Unadjusted observed exit mark if defined.",
    },
    reporting=[
        "All primary sample",
        "Exclude overlapping known history addresses and older ETL masters",
        "by month",
        "drop most hits day",
        "December 13-23 and 24-27 as reused diagnostics only",
        "contrast strict replay where available without claiming trading PnL",
    ],
    status="Exploratory model, prior results on some of the same contracts exist. No deployment criterion is met by marks.",
)


def preregister():
    path = CHECKPOINT / "plan.json"
    if path.exists():
        require(path.read_bytes() == encode(PLAN, pretty=True), "Changed model protocol")
    else:
        save(path, PLAN)
    return digest(path)


if __name__ == "__main__":
    print(preregister())
