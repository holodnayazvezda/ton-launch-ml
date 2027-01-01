"""Write the statistical design before any new fitting. Old V3 artifacts are read only."""

import sys
import time

from ton_v2 import corpus as c
from ton_v3 import pins
from tonml.core import encode, read, require

from .collect import PIN as REQUESTS
from .sources import HOME, REFERENCE, check_write

PROTOCOL = HOME / "design.json"
ARMS = {
    # view, min per leaf, relative weights by response, seed
    "control": ("base", 8, "joint", 31011),
    "history": ("repeats", 8, "joint", 31011),
    "genesis": ("wallet", 8, "joint", 31011),
    "burst": ("burst", 8, "joint", 31011),
    "combined": ("all", 8, "joint", 31011),
    "focused": ("focused", 10, "binary", 31012),
    "returns": ("compact", 10, "money", 31013),
    "smooth": ("all", 24, "joint", 31014),
    "eager": ("instant", 8, "joint", 31011),
}
WEIGHTS = {
    "joint": [2.0, 1.0, 1.5, 0.8, 1.0, 1.0],
    "binary": [0.4, 1.0, 2.0, 2.0, 1.0, 1.0],
    "money": [4.0, 1.5, 1.0, 0.25, 1.5, 0.25],
}


def spec():
    return {
        "version": 1,
        "name": "TON V3+ research",
        "platform": "Uranus v3.1",
        "base": pins.BUNDLE,
        "source": REFERENCE,
        "wallet_plan": REQUESTS,
        "clock": [15, 20, 80, 1025],
        "sizes_nanoton": [100000000, 500000000, 1000000000, 2000000000],
        "execution_allowed": False,
        "trading_signal": False,
        "max_inference_ns": 40000000,
        "development": "Old rolling OOF through November 2026 inclusive. All published data has been studied.",
        "validation": "Use December 2026 for a single locked comparison per selected family. No tuning on December or the prior later 439. Further variants are explicitly exploratory and not promoted on these data.",
        "unseen": "Reserve Jan 1 after the candidate freeze for chronological paired outcomes. Use complete windows. Late access is separate from transaction timestamp. Never train on this audit.",
        "network": "No fitting while downloading. Cache first account transactions only before earliest activation. No target data in features. Never use raw addresses as trainable categories.",
        "preload": "Wallet facts and prior launches only after 120 seconds. Eager is an upper comparison only, not eligible for export.",
        "clock_safety": "All supervised training examples mature by each cutoff. Unlabelled activation history may include earlier same-day launches aged >=120 seconds. Exclude current launch, no future rows.",
        "arms": ARMS,
        "outputs": ["roi", "risk", "gain", "failed", "positive", "robust"],
        "weights": WEIGHTS,
        "estimator": "ExtraTreesRegressor multi-output all four sizes",
        "trees": 96,
        "depth": 17,
        "features": 36,
        "screen": "Same fixed model settings on every fourth cutoff prior to December, using first cut per block. Maintain one unit of weight per launch across all available stakes. Rank by equal-weight relative losses per head. At most three finalists plus one ablation. Refit finalists on every cut. Freeze head weights using only pre-December forecasts. Also test a regularized one-parameter per-head logit adjustment to the V3 probabilities on past matured OOF scores, a mean-reverting context error correction and an availability diagnostic. Compare all against the identical V3.",
        "selection": "Select one model or a pair from the finalists per head by the lowest pre-December proper loss. Preset convex weights 0.1, 0.25, 0.5, 0.75. Prefer zero if no gain. Control and eager excluded from selection. At most two exported treesets. Disclose how many tried.",
        "gate": "Per head require lower Brier or capped ROI MSE overall, December and after removing 10 most favorable issuers. Both paired 95% upper bounds by week and by issuer strictly below zero. For probabilities require log loss not worse, and for growth AP not worse. Report marked-launch metrics separately. Require no gain from substituting forced unknown cash penalties. Shadow only if any primary check fails. Report earlier 439 separately.",
        "policy": "No wallet, real orders, changed threshold, costs or primary horizon. Freeze V3 watch unless gain counts and positives at least baseline, adverse losses, unknown, drawdown and December not worse. Report counterfactual portfolio including halts even if score improves. Separate warning for forced unknown labels, never substitute those labels to improve an accuracy metric.",
        "metric_scope": "Internal evidence only. No claim about future returns or live data arrival. No selection using any test result. Include stress impact on unknowns, 3% launches and concentration by issuer.",
    }


def lock():
    doc = spec()
    doc["created_ns"] = (
        read(PROTOCOL)["created_ns"] if PROTOCOL.exists() else time.time_ns()
    )
    require(doc["created_ns"] <= time.time_ns(), "Invalid declaration time")
    return check_write(PROTOCOL, encode(doc, pretty=True))


if __name__ == "__main__":
    sys.addaudithook(c.offline)
    print(lock())
