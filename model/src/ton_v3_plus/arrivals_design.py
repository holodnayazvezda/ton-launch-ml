"""One pre-specified future flow question for the 3% launch cohort."""

from __future__ import annotations

import time

from tonml.core import digest, encode, read, require

from . import demand_model as m
from . import demand_view
from .sources import HOME, check_write

OUT = HOME / "arrivals"
DESIGN = OUT / "design.json"
INPUT = OUT / "counts.json.gz"
MODEL = OUT / "fit.json"
REPORT = OUT / "report.json"
START, BUY, END = 80, 85, 245
BINS = (80, 100, 125, 165, 205, 245)
SCALES = (5, 20, 80)
CHANNELS = ("external_buy", "creator_buy", "sale")


def register():
    future = m.study()["future"]
    now = read(DESIGN)["time_ns"] if DESIGN.exists() else time.time_ns()
    require(now < future["start"] * 10**9, "Late plan")
    doc = {
        "time_ns": now,
        "code": digest(__file__),
        "sources": [
            "https://arxiv.org/abs/1502.04592",
            "https://arxiv.org/abs/1301.1135",
        ],
        "clock": [START, BUY, END],
        "future": future,
        "reference": demand_view.FIT,
        "data": m.SAMPLE,
        "channels": CHANNELS,
        "seconds": SCALES,
        "knots": BINS,
        "sample": "Uranus v3.1, fee 3%, same age-80 eligibility as the demand study. Fit December 13–27 (847), compare December 28–31 (606). Restrict model fitting to confirmed series with the entire 245 seconds. Count only filled events at chain times. Previously viewed cohorts. A small, separate January timing cohort is supplementary.",
        "target": "One or more filled buys other than by the creator in [85,245), regardless of whether an attempted entry would have worked. All input events must be in [0,80). Never reveal events in [80,85).",
        "model": "Three-channel discrete time conditionally Poisson process with nonnegative offspring mass. Events sharing one clock second cannot trigger each other. Fit by conditional likelihood from ages 80 to 244 inclusive given the observed prefix, with independent piecewise constant immigration on fixed age intervals. Normalize each positive lag geometric kernel to unit mass on integers 1..infinity, decay exp(-1/scale). L2 penalty 10 on excitation amplitudes, add one half pseudo-count per immigration rate with prior exposure 60 seconds. Use exact finite-horizon Poisson cluster recursion for probability of at least one buy, including all possible parent types during the unseen five-second gap. No path simulation and no horizon shortcuts.",
        "primary": "Compare Brier error of the fixed 50:50 arithmetic mean of the existing eight-input ridge demand probability and the count forecast against the ridge on 606 later launches.",
        "secondary": "Always show raw process, intercept-only, and simple time-since-last-purchase control. Evaluate AP, log loss, calibration, issuer bootstrap 4000 paired draws and leave-one-day and ten-issuer sensitivity. Inspect cash for top group at each training 90th percentile. Report spectral radius of fitted offspring matrix. Include a sanity comparison with a truncated history that forgets all pre-80 excitation. No tuning after reading metrics, no promotion.",
        "execution_allowed": False,
        "promotion": False,
    }
    return check_write(DESIGN, encode(doc, pretty=True))


if __name__ == "__main__":
    print(register())
