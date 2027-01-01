"""Replay the three approved reads with immutable timestamps and the new local API."""

from __future__ import annotations

import json
import sys

from tonml.core import digest, read
from tonml.core import require as check

from . import recording
from .cli import no_network
from .confirm import Pages, Receipt, RepeatGuard, Session
from .record_pin import SESSION


def fixtures():
    ledger_file = recording.TRIAL / "requests.jsonl"
    check(
        read(recording.TRIAL / "summary.json", SESSION)["ledger"]
        == digest(ledger_file),
        "Different capture",
    )
    ledger = map(json.loads, ledger_file.read_bytes().splitlines())
    doc = recording.read_example()
    check(doc["session"] == SESSION, "Trial fixture mismatch")
    source = iter(doc["reads"])
    pool = {}
    for entry in ledger:
        n = entry["n"]

        def load(n=n, entry=entry):
            raw = (recording.TRIAL / "pages" / f"{n:06}.bin").read_bytes()
            return Pages.single(raw, entry["sha"])

        for address in entry["parsed"].get("discovered", ()):
            pool[address] = load()
        if "score" not in entry:
            continue
        row = next(source)
        target = row["row"]
        check(
            row["before_entry"]
            and not row["conflict"]
            and row["confirmed_by_close"]
            and row["observed_at"] == entry["job"]["offset"],
            "Trial timestamps",
        )
        yield (
            target,
            entry["job"]["offset"],
            row["confirmation"],
            Receipt(n, entry["asked"]["utc_ns"], entry["received"]["utc_ns"]),
            pool[entry["job"]["account"]],
            load(),
        )
    check(next(source, None) is None, "Unmatched read")


def replay(model):
    guard = None
    out = []
    raw = []
    differences = []
    for source, offset, confirmed, event, f, p in fixtures():
        if guard is None:
            guard = RepeatGuard(
                model,
                age=15,
                covered_until_utc_exclusive=source["t0"] + 15,
                expected_token_sha256=source["token_sha256"],
            )
        result = guard.observe(event, f, p)
        raw.append(p.parts[0].sha256)
        if result.forecast:
            q = result.forecast
            policy = source["v3_plus"]["policy"]
            check(
                q.policy_state == policy["state"]
                and q.policy_reason == policy["reason"]
                and q.token_sha256 == source["token_sha256"],
                "Policy drift",
            )
            for slot in q.profiles:
                archived = source["v3_plus"]["by_nanoton"][str(slot.stake_nanoton)]
                differences.extend(
                    (
                        abs(archived["p_stressed_positive"] - slot.p_positive),
                        abs(archived["p_stressed_loss20"] - slot.p_loss20),
                    )
                )
                check(max(differences) < 1e-12, "Archived profile differs")
        out.append(
            {
                "offset": offset,
                "status": result.status,
                "original_first_confirmation": confirmed,
                "simulated_forecast": result.forecast is not None,
            }
        )
    check(
        [x["status"] for x in out] == ["pending", "agreed", "agreed"]
        and out[1]["original_first_confirmation"],
        "Confirmation differs " + str(out),
    )
    return {
        "readings": out,
        "distinct_master_raw_encodings": len(set(raw)),
        "same_policy_when_confirmed": True,
        "numeric_comparisons": len(differences),
        "max_absolute_difference": max(differences),
        "network": False,
        "new_live_prediction": False,
        "coverage_proven": False,
        "execution_allowed": False,
    }


def main():
    sys.addaudithook(no_network)
    result = replay(Session())
    print("Сверка реального журнала без сети и денежных операций")
    for record in result["readings"]:
        suffix = (
            "прогноз доступен"
            if record["simulated_forecast"]
            else "ждём следующего чтения"
        )
        print(f"+{record['offset']} с · {record['status']} · {suffix}")
    print(
        f"Проверено {result['numeric_comparisons']} значений, максимальное расхождение {result['max_absolute_difference']:.2g}."
    )
    print("Согласие двух чтений не подтверждает полноту цепочки.")


if __name__ == "__main__":
    main()
