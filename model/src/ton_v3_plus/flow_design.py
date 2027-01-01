"""Specify the feature comparison before the missing wallet segments arrive."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from .sources import HOME, check_write

OUT = HOME / "flow"
DESIGN = OUT / "design.json"
EVIDENCE = OUT / "matrix.json.gz"
REPORT = OUT / "validation.json"
MODEL = OUT / "weights.json"
SCHEDULE = "04919e8d926e154f4ca868d91eef9be847b17771a8e30d315c202d1d995956b6"
EARLY = {
    "train": "74ab0d97b6ef284123b04f425e1f784cae7812718030b9279917fde1f8fe6a73",
    "test": "6226a2b2127eea36b5805f25ad2772ebe6b99c7f79ab161e890f70b6c699de9e",
}
LATE = "0d1b682d8730bec8ce0ea6f5ed018a3e9aa4f09c4bf3fae8e62e37a757978c13"


def lock():
    if not DESIGN.exists():
        require(
            not (OUT / "receipts.sqlite3").exists(),
            "Design cannot follow data acquisition",
        )
    stamp = read(DESIGN)["time_ns"] if DESIGN.exists() else time.time_ns()
    design = {
        "time_ns": stamp,
        "source": digest(__file__),
        "queries": SCHEDULE,
        "clock": "Activation t0, no current events at or after t0+age. Account gaps in [t0-3720,t0-120), using at most 24 most recent historical rows, earlier cached evidence joined without duplicates. Prior launch outcomes must finish before t0-120. UTC transaction time only, no proof of historical index delivery.",
        "inputs": {"age15": EARLY, "age80": LATE},
        "scope": "Uranus v3.1, 3% fee, 13-27 December 2026 for fitting, 28-31 December for paired diagnostic checks. The time split has been studied repeatedly for other research, including baseline metrics and financial outcomes. Never a new blind test. No January observations.",
        "cohorts": {"15": [875, 615], "80": [847, 606]},
        "primary": "Age 80. Predict a filled non-creator buy in [85,245) as in demand. Primary statistic is Brier(new all)-Brier(base) per launch. Also compare all vs retained to measure added value of on-chain wallet history over local curve history.",
        "other": "Age 15: filled external buy [20,80). At both ages study 1 TON net positive, conservative loss of at least 20%, and at age80 net reserve growth exceeding static break-even. Omit only unavailable target values for each head. Retain all conservative write-offs, refusals and absent external flow. Use raw probabilities for individual comparisons. No hard signal.",
        "arms": {
            "base": "Existing 8 features for age80 or 17 for age15.",
            "retained": "Base plus fraction of external units remaining on curve and fraction held by addresses historically selling early, weighted by prior sell frequency, with no external buyer indicator.",
            "buyers": "Retained plus spend shares of low prelaunch observed TON balance (<2 times bought), transfers from creator, at least 12 recent transactions, and balance coverage. A direct-creator linkage is not proof of control. Compare to curve purchases after fee if gross cannot be reliably decoded. Omit unavailable measurements with explicit markers.",
            "all": "Buyers plus creator balance observed, log1p(last observed balance in TON), activity count capped at 24, and observation indicators if needed.",
        },
        "missing": "Absent measurable external exposure is zero. Unknown values when relevant are never asserted to be true zeros. Impute from training-only means of observed values after adding missing indicators. Drop zero-support features. No address IDs, launch names, time of day or dates as inputs.",
        "fit": "Separate ridge logistic per head, slope penalty 10 on training-standardized inputs clipped at five standard deviations, intercept unpenalized. Match both existing baselines. No tuning.",
        "audit": "Brier, cross entropy, average precision, paired 95% resampling of issuers (4000 draws, seed 1711), drop each test day, conditional on external presence, high group from training q90 (higher), realized count and mean net ROI with retained unknowns. Same token count once per head. Interpret exploratory variants descriptively.",
        "promotion": False,
        "execution_allowed": False,
    }
    return check_write(DESIGN, encode(design, pretty=True))


if __name__ == "__main__":
    print(lock())
