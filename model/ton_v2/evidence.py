"""Accept only the checked evidence and original development-time ledger."""

from __future__ import annotations

import math

from tonml.core import TON, read, require

from . import kernel, release
from . import market as m
from .evidence_pins import CARD, EXAMPLES, POST_AUDIT, SAMPLE_PINS

FOLDER = release.BASE / "runtime"


def check_ledger(records, reported):
    balance = 10 * TON
    peak = balance
    drawdown = 0
    prior = -1
    seen = set()
    tokens = set()
    ended = False
    green = 0
    for row in records:
        now = row["t0"] + m.CLOSE
        key = row["issuer"], now // m.DAY
        require(
            not ended
            and now > prior
            and key not in seen
            and row["token"] not in tokens
            and row["stake"] in m.SIZES
            and row["before"] == balance >= row["stake"] + kernel.e.COST
            and row["matured"] == row["t0"] + m.READY
            and 0 < row["score"] <= 1.0
            and row["outcome"] in ("refused", "unknown", "known")
            and type(row["pnl"]) is int
            and row["pnl"] >= -row["stake"] - kernel.e.COST,
            "Invalid paper entry",
        )
        if row["outcome"] == "refused":
            require(row["pnl"] == -kernel.REFUSAL, "Refusal charge")
        if row["outcome"] == "unknown":
            require(row["pnl"] == -row["stake"] - kernel.e.COST, "Unknown settlement")
            ended = True
        seen.add(key)
        tokens.add(row["token"])
        balance += row["pnl"]
        green += int(row["pnl"] > 0)
        peak = max(balance, peak)
        drawdown = max(drawdown, peak - balance)
        require(balance == row["after"] >= 0, "Unreconciled balance")
        prior = row["matured"]
    require(
        len(records) == reported["attempts"]
        and ended
        and reported["unknown"] == 1
        and balance == reported["ending_nt"]
        and green == reported["positive"]
        and drawdown == reported["drawdown_nt"]
        and balance - 10 * TON == reported["pnl_nt"],
        "Ledger totals",
    )
    return len(records)


def card():
    path = FOLDER / "evidence.json"
    require(path == path.resolve(), "Unexpected location")
    doc = read(path, CARD)
    require(
        doc["model"] == release.BUNDLE
        and not doc["execution_allowed"]
        and doc["development"]["folds"] == 154
        and doc["development"]["offers"] >= len(doc["ledger"])
        and all(r in doc["ledger"] for r in doc["examples"]),
        "Missing development evidence",
    )
    check_ledger(doc["ledger"], doc["cash_paper"])
    if POST_AUDIT is not None:
        doc["audit"]["after_freeze"] = read(
            release.BASE / "audit/after_freeze/scores.json", POST_AUDIT
        )
        doc["audit_pins"]["after_freeze"] = POST_AUDIT
        doc["sample_pins"]["after_freeze"] = SAMPLE_PINS["after_freeze"]
        doc["samples"]["after_freeze"] = read(
            FOLDER / "samples/after_freeze/manifest.json", SAMPLE_PINS["after_freeze"]
        )
    require(doc["sample_pins"] == SAMPLE_PINS, "Unregistered sample")
    for name, sample in doc["samples"].items():
        require(
            sample["source"] == doc["audit_pins"][name]
            and sample["model"] == release.BUNDLE,
            "Unpaired audit",
        )
    for audit in doc["audit"].values():
        require(
            audit["bundle"] == doc["model"]
            and audit["launches"] >= audit["nominated"] >= audit["positive_nominations"]
            and not audit["execution_allowed"]
            and audit["active"] <= audit["launches"],
            "Different audit",
        )
    return doc


def reference(predict):
    return [
        {
            key: row.get(key)
            for key in (
                "t0",
                "token_sha256",
                "prefix_sha256",
                "status",
                "v2",
                "experimental_loss20",
            )
        }
        for row in predict.demo()
    ]


def accept(*, raw=False):
    p = release.load(preload=raw)
    report = p.check(raw=raw)
    proof = card()
    from . import history, provenance, replay

    require(history.MANIFEST == proof["oof_history"], "Different historical models")
    history.selected(proof["ledger"])
    saved = read(FOLDER / "verification.json", EXAMPLES)
    score = reference(p)
    require(len(score) == len(saved) == 4, "Missing reference")
    for actual, expected in zip(score, saved, strict=True):
        release.rt._agree(actual, expected)
        v = actual["v2"]
        if v["by_nanoton"] is not None:
            for item in v["by_nanoton"].values():
                require(
                    abs(
                        math.fsum(item["roi_components"].values())
                        - item["expected_capped_roi"]
                    )
                    < 1e-12,
                    "Contribution mismatch",
                )
    clocks = {
        tag: provenance.receipt(tag, proof, p.issued_ns) for tag in provenance.PINS
    }
    if raw:
        for tag, pin in SAMPLE_PINS.items():
            v = replay.verify(tag, pin)
            require(
                v["launches"] == proof["samples"][tag]["cases"],
                "Different raw coverage",
            )
            if tag in clocks:
                expected = proof["audit"][tag]["metrics"]
                require(
                    math.isclose(v["brier"], expected["brier"], abs_tol=1e-12)
                    and math.isclose(v["mse"], expected["mse"], abs_tol=1e-12),
                    "Aggregate accuracy changed",
                )
    return dict(
        report,
        archive_receipts=clocks,
        sample_pages_checked=sum(s["cases"] * 2 for s in proof["samples"].values())
        if raw
        else 0,
        paper_rows=len(proof["ledger"]),
        checked_windows=list(proof["audit"]),
        evidence_sha256=CARD,
        verified_forecast_sha256=EXAMPLES,
    )
