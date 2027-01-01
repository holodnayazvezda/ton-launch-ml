"""One-command offline checks for the extracted release or a Git checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SIZES = {"100000000", "500000000", "1000000000", "2000000000"}
TESTS = (
    "dual_bench",
    "clock_features",
    "field_replay",
    "demand_outcomes",
    "review_demand",
    "settled_demand",
    "reliability",
    "timing",
    "review",
    "entry_gap",
    "size",
    "shape",
    "exhibit",
    "factory_cells",
    "route",
    "bounded",
    "anchor",
    "portable",
    "exposure",
    "phase",
    "hazard",
    "confirm",
    "volume",
    "support",
    "inputs",
    "model",
    "observer",
    "delivery",
    "second",
    "grid",
    "distribution",
    "paired",
    "payoff",
    "cash",
    "demand",
    "reserve",
    "local_api",
    "resolution",
    "arrivals",
    "counts",
    "first_flow",
)
REPLAY = (
    "clock_audit --verify",
    "timing_audit record --verify",
    "entry_gap_audit record --verify",
    "size_audit record --verify",
    "shape_study record --verify",
    "exhibit",
    "route_audit record --verify --refit",
    "bounded_study record --verify",
    "law_study --verify",
    "anchor_study --verify",
    "anchor_parity --verify",
    "exposure_replay record --verify --refit",
    "day_audit record --verify --refit",
    "phase_check record --verify --refit",
    "hazard_study --verify",
    "volume_audit record --verify --refit",
    "support_study --verify",
    "confirm_demo",
    "grid_replay --refit",
    "distribution_replay --refit",
    "payoff_check record --verify",
    "demand_check record --verify --refit",
    "reserve_audit record --verify --refit",
    "cash_report rolling --refit --verify",
    "cash_report late --verify",
    "settlement_refit compare",
    "fee_refit compare",
    "resolution --verify",
    "resolution --verify --full",
    "arrivals_audit record --verify --refit",
    "arrival_link_audit record --verify --refit",
    "count_replay record --refit",
    "retention_study --verify",
    "first_flow_check record --verify --refit",
    "reproduce backtest",
    "reproduce refit",
)

FUTURE = (
    "timing_audit extra --verify",
    "entry_gap_audit extra --verify",
    "size_audit extra --verify",
    "shape_study extra --verify",
    "route_audit first --verify",
    "route_audit extra --verify",
    "bounded_study first --verify",
    "bounded_study extra --verify",
    "law_follow first --verify",
    "law_follow extra --verify",
    "anchor_follow first --verify",
    "anchor_follow extra --verify",
    "exposure_replay first --verify",
    "exposure_replay extra --verify",
    "day_audit first --verify",
    "day_audit extra --verify",
    "phase_check first --verify",
    "phase_check extra --verify",
    "hazard_follow first --verify",
    "hazard_follow extra --verify",
    "volume_audit future --verify",
    "support_follow first --verify",
    "support_follow extra --verify",
    "payoff_check future --verify",
    "demand_check future --verify",
    "reserve_audit future --verify",
    "cash_report future --verify",
    "cash_report extra --verify",
    "arrivals_audit future --verify",
    "arrival_link_audit future --verify",
    "count_replay future",
    "first_flow_check future --verify",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"Контрольный результат не совпадает. {label}")


def run(args, folder=HERE, *, portable=True):
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env.update(
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    child = subprocess.run(
        [sys.executable, "-X", "utf8", "-ISB" if portable else "-B", *args],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        timeout=600,
        check=True,
    )
    print("OK", " ".join(args[:3]), flush=True)
    return child.stdout


def predict(*args):
    out = json.loads(run(["ton_v3_plus_start.py", *args, "--json"]))
    require(out["execution_allowed"] is False, args)
    return out


DATA = HERE / "model/data/ton_fleet/model_v3_plus"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_followups():
    """Link the three summaries sharing the 80-second cohort to the five-hour archive."""
    before = read(DATA / "forward/protocol.json")
    after = read(DATA / "forward/after.json")
    plan = DATA / "second_entry/future_plan.json"
    rules = read(plan)
    second = read(DATA / "second_entry/future.json")
    ordinal = read(DATA / "ordinal/future.json")
    grid = read(DATA / "ordinal/partition/future.json")
    raw = (
        json.dumps(
            after,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    slots = rules["slots"]
    require(
        second["plan"] == ordinal["parent"] == sha(plan)
        and second["data"] == hashlib.sha256(raw.encode()).hexdigest()
        and rules["parent"] == after["protocol"] == sha(DATA / "forward/protocol.json")
        and second["clock"] == rules["clock"] == ordinal["clock"] == [80, 85, 245]
        and slots == list(second["windows"]) == before["after"][1:]
        and len(slots) == 4
        and ordinal["plan"] == sha(DATA / "ordinal/protocol.json")
        and ordinal["weights"] == sha(DATA / "ordinal/fit.json")
        and grid["rule"] == sha(DATA / "ordinal/partition/rule.json"),
        "shared cohort references",
    )
    for name in slots:
        window = after["windows"][name]
        observed = second["windows"][name]
        require(
            observed["state"] == window["state"]
            and observed["unknown_by_index"] == window["unknown"]
            and observed["excluded_by_index"] == window["excluded"]
            and observed["n"] == (window["prefixes"] if window["state"] == "sealed" else 0),
            "indexed launch coverage",
        )
    require(
        second["total"]
        == ordinal["n_all"]
        == grid["n_all"]
        == sum(x["n"] for x in second["windows"].values())
        and second["eligible"] == ordinal["n"] == grid["n"]
        and second["total"] == second["eligible"] + sum(second["excluded"].values())
        and all(x["execution_allowed"] is False for x in (second, ordinal, grid))
        and not (
            second["smoke_only"]
            or second["training"]
            or second["promotion"]
            or ordinal["smoke_only"]
            or ordinal["promotion"]
            or grid["smoke"]
        ),
        "shared cohort denominators",
    )
    print("OK · Согласованы три отчёта второго среза за четыре часа.", flush=True)


def quick(*, strict=False):
    verification = ["scripts/verify.py"]
    if strict:
        verification.append("--strict")
    print(run(verification).strip(), flush=True)
    run(["-m", "unittest", "discover", "-s", "tests", "-t", ".", "-q"])
    build = read(HERE / "BUILD.json")
    is_final = build["stage"] == "final"
    require(
        build["project"] == "TON-V3-Plus"
        and build["stage"] in ("early", "test", "candidate", "final")
        and not build["execution_allowed"]
        and build["policy"] == "v3"
        and build["model_sha256"] == sha(DATA / "runtime/release.json")
        and build["cutoff_utc_seconds"] == read(DATA / "runtime/release.json")["cutoff"]
        and build["includes_prospective_results"] is is_final
        and (DATA / "extension_hour/delivery.json").is_file() is is_final,
        "package stage",
    )
    if is_final:
        verify_followups()
    else:
        print(
            "Промежуточный комплект. Полная проверка новых часов ещё недоступна.",
            flush=True,
        )
    status = predict("--validate")
    require(status["ok"] and status["network_requests"] == 0, "offline")
    joint = predict("--joint")
    joint_check = predict("--joint", "--report")
    require(
        set(joint["by_nanoton"]) == SIZES
        and not joint["execution_allowed"]
        and not joint["operator_precedes_launch"]
        and joint["by_nanoton"]["100000000"]["changed"]
        and joint_check["late"]["all"]["changed"] == 158,
        "joint15",
    )
    mvp = predict("--mvp")
    require(
        joint["token_sha256"] == mvp["token_sha256"] and joint["original_policy"] == mvp["policy"],
        "joint15/mvp",
    )
    require(
        mvp["original_forecasts_reproduced"]
        and mvp["simulation"]["real_orders"] == mvp["network_requests"] == 0
        and not mvp["trading_signal"]
        and set(mvp["by_nanoton"]) == SIZES,
        "mvp",
    )
    walkthrough = predict("--mvp", "--explain")
    parts = walkthrough.pop("positive_breakdown")
    require(
        walkthrough == mvp
        and not parts["used_in_policy"]
        and set(parts["by_nanoton"]) == SIZES
        and parts["weights"] == {"v3": 0.25, "genesis": 0.375, "returns": 0.375},
        "mvp explanation",
    )
    recorded = predict("--recorded")
    require(len(recorded["reads"]) == 3, "recorded")
    one = predict("--case", "1", "--explain")
    require(one["case"] == 1 and one["policy_source"] == "v3", "case")
    cash = predict("--cash", "--target-pct", "10")
    require(cash["net_target_bps"] == 1000 and len(cash["rows"]) == 4, "cash15")
    controls = 0
    for row in cash["rows"]:
        if row.get("cash15") is None:
            continue
        require(not row["cash15"]["depth_precedes_launch"], "archived depths")
        for item in row["cash15"]["by_nanoton"].values():
            if item is None:
                continue
            d = item["depth"]
            require(
                not d["execution_allowed"]
                and not d["used_in_policy"]
                and d["quantiles_nanoton"] == sorted(d["quantiles_nanoton"])
                and item["p_net20"] <= d["p_reach_net"] + 1e-12
                and d["p_reach_net"] <= item["p_positive"] + 1e-12,
                "depth",
            )
            if scene := d.get("ordinary_exit"):
                require(
                    scene["conditional_on_ordinary_exit"]
                    and not scene["execution_allowed"]
                    and scene["p_reach_net"] == d["p_reach_net"]
                    and all(
                        v >= scene["lower_nt"] or v == -item["stake_nanoton"] - 16_967_256
                        for v in scene["quantiles_nanoton"]
                    ),
                    "ordinary exit",
                )
            controls += 1
    require(controls > 0, "depth cases")
    grid = predict("--grid", "--explain")
    distribution = predict("--distribution", "--target-pct", "10")
    require(len(grid["rows"]) == 3, "grid")
    usable = 0
    for g, d in zip(grid["rows"], distribution["rows"], strict=True):
        require(
            g["token_sha256"] == d["token_sha256"] and g["reason"] == d["reason"],
            "alignment",
        )
        if g["reason"] is None:
            usable += 1
            q = g["demand"]
            via = g["route"]
            require(
                0 <= via["p_sufficient_1ton"] <= via["external"] + via["creator_only"] + 1e-12
                and abs(via["external"] - q["process_probability"]) < 1e-12
                and not (via["used_in_policy"] or via["execution_allowed"])
                and set(via["by_nanoton"]) == SIZES,
                "route",
            )
            sizes = via["size_sensitivity"]
            anchor = sizes["by_nanoton"]["1000000000"]
            require(
                set(sizes["by_nanoton"]) == SIZES
                and anchor["supported"]
                and anchor["p_positive"] == via["by_nanoton"]["1000000000"]
                and not (
                    sizes["execution_allowed"]
                    or sizes["used_in_policy"]
                    or sizes["weights_precede_launch"]
                ),
                "stake transfer",
            )
            p = [q["process_probability"]] + [q[f"process_at_least_{v}"] for v in (2, 3, 5, 10)]
            require(
                1 >= p[0] >= p[1] >= p[2] >= p[3] >= p[4] >= 0
                and q["blended_probability"] == (q["probability"] + p[0]) / 2,
                "demand curve",
            )
            require(set(g["by_nanoton"]) == set(d["by_nanoton"]) == SIZES, "stakes")
            require(g["payoff"] and g["demand"] and d["net_threshold_bps"] == 1000, "payoff")
    require(usable > 0, "usable")
    report = predict("--report", "--explain")
    reliability = report["reliability"]
    require(
        reliability["age15"]["1000000000"]["all"]["positive"] == 11
        and reliability["age80"]["1000000000"]["all"]["positive"] == 12
        and reliability["age15"]["100000000"]["hidden_inconsistent"] == 129
        and all(r["skill"]["brier_skill"] < 0 for r in reliability["age15"].values())
        and all(r["skill"]["brier_skill"] > 0 for r in reliability["age80"].values())
        and not (reliability["used_in_policy"] or reliability["execution_allowed"]),
        "probability versus frequency",
    )
    field = predict("--field")
    if (HERE / "model/data/ton_fleet/model_v3_plus/extension_hour/delivery.json").exists():
        require(field["ready"] and field["version"] == report["stamp"], "field")
        detailed = predict("--field", "--explain")
        rows = detailed.pop("launches")
        require(
            detailed == field
            and set(rows) == {"original", "extension"}
            and all(len(rows[k]) == field[k]["n"] for k in rows)
            and len({r["token_sha256"] for cohort in rows.values() for r in cohort})
            == sum(field[k]["n"] for k in rows)
            and all(
                sum(r["age15"]["policy"]["state"] == "watch" for r in rows[k]) == field[k]["watch"]
                for k in rows
            )
            and sum(r["age15"]["confirmed"] for r in rows["original"])
            == field["age15"].get("twice_same_inside", 0)
            and sum(r["age80"]["confirmed"] for r in rows["original"] if r["age80"])
            == field["age80"].get("confirmed_eligible_same_inside", 0)
            and sum(r["age15"]["confirmed"] for r in rows["extension"])
            == field["extension_observed"].get("confirmed_same15", 0)
            and sum(r["age80"]["confirmed"] for r in rows["extension"] if r["age80"])
            == field["extension_observed"].get("eligible_confirmed_same80", 0),
            "field per-launch replay",
        )
    require(report["stamp"] == status["v3_plus"] and report["folds"] == 154, "stamp")
    require(
        report["policy_source"] == "v3" and report["policy"]["selected"] == 323,
        "policy",
    )


def full():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "demo"
        offline = json.loads(run(["scripts/collect.py", "demo", "--directory", str(base)]))
        require(offline["complete"] and offline["network_requests"] == 0, "offline archive")
        out = base / "tokens.csv"
        run(
            ["scripts/discover.py", "--db", str(base / "demo.sqlite3"), "--output", str(out)],
            portable=False,
        )
        roster = out.read_text("utf-8").splitlines()
        require(len(roster) == 2, "Factory deployment")
        prediction = json.loads(
            run(
                [
                    "ton_v3_plus_start.py",
                    "--files",
                    str(base / "factory.json"),
                    str(base / "first.json"),
                    "--json",
                ],
                portable=False,
            )
        )
        require(
            prediction["v3_plus"]["policy"]["state"] == "skip"
            and not prediction["execution_allowed"],
            "collector to model",
        )
        archived = json.loads(
            run(
                [
                    "scripts/score_archive.py",
                    "--db",
                    str(base / "demo.sqlite3"),
                    "--account",
                    roster[1].split(",")[0],
                    "--age",
                    "15",
                ],
                portable=False,
            )
        )
        parent = prediction["v3"]
        require(
            archived["available"]
            and archived["network_requests"] == 0
            and not archived["execution_allowed"]
            and not archived["input_completeness_verified"]
            and archived["archive"]["source"] == "demo"
            and archived["archive"]["master"]["sha256"] == sha(base / "first.json")
            and archived["token_sha256"] == prediction["token_sha256"]
            and archived["policy_source"] == "v3"
            and archived["policy_state"] == parent["policy"]["state"]
            and archived["policy_stake_nanoton"] == parent["policy"]["stake_nanoton"]
            and len(archived["profiles"]) == 4
            and all(
                p["policy_capped_roi"]
                == parent["by_nanoton"][str(p["stake_nanoton"])]["expected_capped_roi"]
                for p in archived["profiles"]
            ),
            "SQLite and file forecasts disagree",
        )
    folder = HERE / "model"
    run(["-m", "unittest", "-q", "tests.pipeline_cases"], portable=False)
    run(["-m", "unittest", "-q", "test_ton_v2", "test_ton_v3"], folder, portable=False)
    audit = json.loads(run(["scripts/audit_pipeline.py"], portable=False))
    require(
        audit["folds"] == 154
        and audit["fit_tokens"] == 11621
        and audit["oof_launches"] == 7735
        and audit["oof_profiles"] == 30937
        and audit["eligible"] == 7072
        and audit["watch"] == 323
        and audit["changed_outputs"] == ["positive"]
        and not audit["execution_allowed"],
        "chronological training and selection contract",
    )
    run(["-m", "ton_v2.refit", "--walk"], folder, portable=False)
    run(["ton_v3_start.py", "--refit", "--json"], folder, portable=False)
    run(["ton_v3_start.py", "--backtest", "--json"], folder, portable=False)
    run(["-m", "ton_v3_plus.local_demo"], folder, portable=False)
    performance = json.loads(
        run(["ton_v3_plus_start.py", "--bench", "2", "--dual", "--json"], portable=False)
    )
    require(
        not performance["execution_allowed"]
        and performance["network_requests"] == 0
        and performance["limit_ms"] == 40
        and performance["distinct_launches"] == 2
        and len(performance["warmup"]) == 4
        and set(performance["groups"]) == {"15", "80"}
        and all(
            r["valid_in_budget"] + r["timeouts"] + r["available_after_budget"] == r["n"] == 4
            for r in performance["groups"].values()
        ),
        "dual benchmark coverage",
    )
    example = folder / "data/ton_fleet/model_v3_plus/onair/trial01"
    reviewed = json.loads(
        run(
            ["ton_v3_plus_start.py", "--replay", str(example), "--explain", "--json"],
            portable=False,
        )
    )
    require(
        not reviewed["execution_allowed"]
        and not reviewed["realized_outcomes"]
        and reviewed["policy_counts"]["skip"] == 1
        and len(reviewed["launches"][0]["age15"]["by_nanoton"]) == 4,
        "review of recorded session",
    )
    if (folder / "data/ton_fleet/model_v3_plus/flow/validation.json").exists():
        run(
            ["-m", "unittest", "-q", "ton_v3_plus.test_flow_fit"],
            folder,
            portable=False,
        )
        run(
            ["-m", "ton_v3_plus.flow_fit", "--verify", "--refit"],
            folder,
            portable=False,
        )
    run(
        ["-m", "unittest", "-q", *("ton_v3_plus.test_" + n for n in TESTS)],
        folder,
        portable=False,
    )
    finished = (folder / "data/ton_fleet/model_v3_plus/extension_hour/delivery.json").is_file()
    for spec in REPLAY + (FUTURE if finished else ()):
        run(["-m", *("ton_v3_plus." + spec).split()], folder, portable=False)
    run(["-m", "ton_v3_plus.parent_fee", "--verify"], folder, portable=False)
    print(
        f"Модули тестов {len(TESTS)} · исторические проверки {len(REPLAY)} · проверки новых данных {len(FUTURE) if finished else 0}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Проверка локального релиза TON V3+")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Запустить также тесты, контрольные сравнения и повторное обучение. Установите requirements.txt и requirements-refit.txt.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Проверить также отсутствие посторонних файлов в чистой копии",
    )
    args = parser.parse_args()
    if sys.version_info < (3, 11):  # noqa: UP036
        parser.error("Нужен Python 3.11 или новее")
    quick(strict=args.strict)
    if args.refit:
        full()
        if args.strict:
            run(["scripts/verify.py", "--strict"])
    print("Проверка пройдена. Торговля отключена.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        print(f"Проверка завершилась с ошибкой. {exc}", file=sys.stderr)
        raise SystemExit(2) from None
