"""One conditional empirical law transfer, +80 day cap applied to +15 cash."""

import time

from tonml.core import digest, encode, read, require

from . import cash_report, day_audit, day_design, support_design, support_study
from .sources import HOME, check_write

OUT = HOME / "law15"
DESIGN = OUT / "design.json"
FREEZE = OUT / "fit.json"
REPORT = OUT / "report.json"
BINS = (0, 1, 5, 10, 20, 40, 80)
STRENGTH = 12
ARMS = ("base", "calendar", "pressure", "joint")


def lock():
    spec = read(support_design.PLAN, support_study.PLAN)
    ns = read(DESIGN)["time_ns"] if DESIGN.exists() else time.time_ns()
    require(ns < spec["future"]["start"] * 10**9, "New hours already open")
    doc = {
        "time_ns": ns,
        "code": digest(__file__),
        "clock": [15, 20, 80],
        "data": support_study.DATA,
        "arms": ARMS,
        "prior": STRENGTH,
        "cap": day_design.CAP,
        "day_study": day_audit.PIN,
        "bins": BINS,
        "history": cash_report.ROLL,
        "late": cash_report.LATE,
        "support": support_study.PLAN,
        "future": spec["future"],
        "cutoff": read(cash_report.OUT / "fit.json")["cutoff"],
        "motivation": "Age-80 reweighting improved CRPS of conditional distributions in the reused archive. Test it on the earlier age-15 law with unchanged bands. Additional fixed approximation of depth using reserve drawdown. Retrospective comparisons, not independently held out.",
        "mechanics": "Use the identical table of integer payments and previously generated nominal probabilities. For each stake and prediction cutoff form UTC day weights min(n,64)/n on all mature eligible launches that day, no further rescaling. Within each of seven events, pool by fee with 12 pseudo-observations from the pooled sample. Optionally shrink same-fee same-depth profiles to this first law by 12 pseudo-observations. Depth state based on 1 - (beta/(beta+raised))^2 at second +15, bucketed in percent at 0,1,5,10,20,40,80 (right-closed). This is a fixed price proxy only. Unmeasurable inputs fall back to fee. Finally enforce the unchanged three V3+ probabilities of economic bands. No threshold or parameter search.",
        "primary": "Compare calendar vs base on launch-weighted CRPS at 154 daily cuts. Then report 502 later outcomes, original and revised. Revisions apply only to evaluation outcomes, no update to training table or to previous predictions. Additional two separate precommitted UTC hours.",
        "secondary": "Calendar + pressure, pressure alone. MSE, log-free squared loss of miss, unknown, and net +20, pinball loss and central coverage. Paired 4000-draw issuer and week sensitivity, drop ten favorable issuers, drop single days. Report by stake and 3 percent. No trade or rule change.",
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(DESIGN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(lock())
