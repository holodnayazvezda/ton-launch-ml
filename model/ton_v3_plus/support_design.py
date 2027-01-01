"""One mechanical cash-distribution experiment. No future measurements for selection."""

import time

from tonml.core import digest, encode, read, require, utc

from . import cash_data, cash_report, partition, resolution
from .sources import HOME, check_write

OUT = HOME / "support"
PLAN = OUT / "design.json"
EVIDENCE = OUT / "states.json.gz"
PREDICTION = OUT / "protocol.json"
REPORT = OUT / "report.json"
START = utc("2027-01-01") + 6 * 3600 + 45 * 60


def lock():
    ns = read(PLAN)["time_ns"] if PLAN.exists() else time.time_ns()
    slots = read(HOME / "forward/protocol.json")["after"]
    extra = read(HOME / "extension_hour/protocol.json")["after"]
    require(ns < START * 10**9 and len(slots) == 5 and len(extra) == 1, "Too late")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "stamp": cash_data.PIN,
        "rolling": cash_report.ROLL,
        "late": cash_report.LATE,
        "corrections": resolution.PIN,
        "clock": [15, 20, 80],
        "sizes_nt": partition.SIZES,
        "references": [
            "https://proceedings.mlr.press/v84/rowland18a.html",
            "https://arxiv.org/abs/0710.3183",
        ],
        "analysis": "Prior archive already studied. A separate stress analysis suggested that known full liquidations obey a price floor on a large share of 3-percent launches. That comparison was for one stake. This new experiment keeps all fees, all sizes, the frozen ordinary branch and original and corrected payouts. The protected windows stay closed.",
        "scope": "Compute a mechanical restriction on the support of the lower stressed net payout at +15. No unrestricted transfer, partner commission, graduation, forced settlement or price guarantee. Our order must meet minimum-out and all held units must be redeemable on the same curve. Write-offs and rejection are still possible. If contract information is insufficient leave the forecast untouched and report coverage.",
        "law": "At the first state X=alpha-supply, Y=beta+raised. With m=ceil(stake * X / (1.05 * Y)), any ordinary filled position has h>=m. At our full exit U<=alpha-m, U+h<=alpha, V>=max(beta,ceil(XY/(alpha-m))). Hence gross floor=floor(Vmin*m/alpha), before the specified base fee and costs. Test the bound before any forecast claim. Freeze the law before opening outcomes.",
        "primary": "Per launch and then overall average CRPS for all 502 late launches, comparing a mean-preserving projection with the released V3+ cash distribution. Move any mass between the write-off and the minimum ordinary return to these two endpoints using linear interpolation. Leave misses and atoms outside the gap unchanged. The resulting constant CDF in the gap is the L2 projection. This is a geometric correction, no predictive skill can be claimed from it. Projected weight at the lower end is not a forecast of settlement failure.",
        "secondary": "Compare additionally hard lower clipping of known ordinary outcomes only, preserving write-off probability. Report original and corrected late, 154 historical cuts on original truth, Brier for >=20% loss, MSE and signed error, AP, actual violations, paired creator and week intervals, days, issuer-equal mean, deletion of ten favorable issuers, unknown and 3 percent strata. Use the same timestamp and cost assumptions for all methods. No threshold or parameter search. V3 decisions and old probabilities remain unchanged.",
        "future": {
            "start": START,
            "first": slots[-1],
            "extra": extra[0],
            "rule": "Two distinct hours, no updates. Report the first and extra separately.",
        },
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(PLAN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
