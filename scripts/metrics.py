"""Reproduce the V3 selection funnel, with the distinct late archive kept separate."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))

from ton_v2 import history
from ton_v3_plus.cli import HOME, LATE
from tonml.core import read, require


def date(t):
    return datetime.fromtimestamp(t, UTC).date().isoformat()


def group(eligible, chosen, outcomes):
    labels = [outcomes[row["token"]][str(row["stake"])] for row in chosen]
    return {
        "eligible": eligible,
        "watch": len(chosen),
        "positive": sum(pnl > 0 for _, pnl, _ in labels),
        "nominal_up20": sum(y >= 5 for y, _, _ in labels),
        "refused": sum(state == 0 for _, _, state in labels),
        "unknown": sum(state == 1 for _, _, state in labels),
    }


def report(*, daily=False):
    folds = history.payload("folds")
    inputs = history.payload("inputs")
    eligible, selected = Counter(), defaultdict(list)
    for row in inputs:
        prediction = history.forward(row, folds[str(row["cut"])])
        decision = prediction["decision"]
        if decision["reason"] == "warmup":
            continue
        period = date(row["t0"])[: 10 if daily else 7]
        eligible[period] += 1
        if decision["state"] == "watch":
            stake = decision["stake_nanoton"]
            selected[period].append(
                {
                    "token": row["token"],
                    "issuer": row["issuer"],
                    "t0": row["t0"],
                    "stake": stake,
                    "roi": prediction["profiles"][str(stake)]["expected_capped_roi"],
                }
            )
    # Open labels only after deciding on every launch with its own historical weights.
    truth = dict(history.payload("outcomes"))
    rolling = {p: group(n, selected[p], truth) for p, n in sorted(eligible.items())}
    chosen = [item for period in sorted(selected) for item in selected[period]]
    total = group(sum(eligible.values()), chosen, truth)
    december = [item for item in chosen if date(item["t0"]).startswith("2026-12")]
    trades, skipped = history.simulate(december, truth)
    late = read(HOME / "late.json", LATE)
    by_day = {
        d: {"eligible": r["active"], "watch": r["v3"]["selected"]}
        for d, r in sorted(late["by_day"].items())
    }
    require(
        sum(d["eligible"] for d in by_day.values()) == late["statistics"]["active"]
        and sum(d["watch"] for d in by_day.values()) == late["statistics"]["v3"]["selected"],
        "Late archive mismatch",
    )
    return {
        "execution_allowed": False,
        "time_zone": "UTC",
        "rolling": rolling,
        "rolling_total": total,
        "december_rolling_portfolio": {
            "initial_nanoton": 10_000_000_000,
            "attempts": len(trades),
            "skipped": skipped,
            "final_nanoton": trades[-1]["after"] if trades else 10_000_000_000,
        },
        "late_archive_by_day": by_day,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily", action="store_true", help="Group the rolling sample by UTC day")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = report(daily=args.daily)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print("V3 · исторические веса каждого периода · только дни с доступным отбором")
    print("UTC          Доступно   watch    Частота    Плюс   Рост ≥20%   Отказ   Неизв.")
    for p, r in (result["rolling"] | {"Итого": result["rolling_total"]}).items():
        print(
            f"{p:<12}{r['eligible']:>8}{r['watch']:>8}{r['watch'] / r['eligible']:>11.2%}"
            f"{r['positive']:>8}{r['nominal_up20']:>11}{r['refused']:>8}{r['unknown']:>8}"
        )
    cash = result["december_rolling_portfolio"]
    print(
        f"\nСимуляция с лимитами 13–27 декабря · попыток {cash['attempts']} · "
        f"10 → {cash['final_nanoton'] / 1e9:.6f} TON"
    )
    print("\nПоздний архив +15 с · отдельный отчёт по дням UTC · watch / доступно")
    for day, row in result["late_archive_by_day"].items():
        print(f"{day}   {row['watch']} / {row['eligible']}")


if __name__ == "__main__":
    main()
