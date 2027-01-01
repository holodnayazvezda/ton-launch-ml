"""Run a locked test from transaction pages. Labels are read only after all predictions."""

from __future__ import annotations

import json
import math
from hashlib import sha256
from statistics import fmean
from time import perf_counter_ns

from tonml.core import digest, read, require

from . import api, journal, release
from . import market as m


def sample(tag, pin):
    require(
        tag in ("prior", "later", "after_freeze"),
        "Unknown sample set",
    )
    root = release.BASE / "runtime/samples" / tag
    manifest = read(root / "manifest.json", pin)
    jobs = root / "jobs.jsonl"
    require(
        manifest["model"] == release.BUNDLE
        and not manifest["execution_allowed"]
        and manifest["tag"] == tag
        and digest(jobs) == manifest["jobs"],
        "Different raw samples",
    )
    return root, manifest, jobs


def verify(tag, pin, *, repeat=1, log_path=None):
    require(type(repeat) is int and 1 <= repeat <= 1000, "Invalid replay count")
    root, manifest, jobs = sample(tag, pin)
    model = api.load()
    times = []
    batches = []
    expected = None
    for _ in range(repeat):
        start = perf_counter_ns()
        with jobs.open("rb") as source:
            rows = list(model.stream(source, root))
        batches.append(perf_counter_ns() - start)
        require(
            len(rows) == manifest["cases"]
            and all(
                r["status"] == "observed" and r["matched_expected_sha256"] for r in rows
            ),
            "Incomplete replay",
        )
        fingerprints = [
            (r["id"], r["prefix_sha256"], r["v2"]["by_nanoton"]) for r in rows
        ]
        if expected is None:
            expected = fingerprints
        require(fingerprints == expected, "Nondeterministic inference")
        times.extend(r["local_inference_ns"] for r in rows)
    receipt = None
    if log_path is not None:
        with journal.Journal(log_path) as log:
            for row in rows:
                log.add(row)
        receipt = log.footer
    return {
        **grade(rows, root, manifest),
        "receipt": receipt,
        "total_per_pass_ms": fmean(batches) / 1e6,
        "latency": journal.summary_ms(times),
    }


def against(path, expected, tag, pin):
    """Evaluate a complete, closed last pass for the requested immutable period."""
    root, manifest, _ = sample(tag, pin)
    rows = []
    for row in journal.read_journal(path, expected):
        require(len(rows) < manifest["cases"], "Unexpected extra record")
        rows.append(row)
    require(len(rows) == manifest["cases"], "Missing forecasts")
    summary = journal.inspect_rows(rows, receipt_checked=expected is not None)
    summary["matched_evaluation"] = grade(rows, root, manifest)
    return summary


def grade(rows, root, manifest):
    tag = manifest["tag"]
    payload = (root / "reference.jsonl").read_bytes()
    require(sha256(payload).hexdigest() == manifest["scores"], "Reference changed")
    jobs = (root / "jobs.jsonl").read_bytes()
    require(sha256(jobs).hexdigest() == manifest["jobs"], "Jobs changed")
    sources = map(json.loads, jobs.splitlines())
    targets = list(map(json.loads, payload.splitlines()))
    require(len({r["token_sha256"] for r in rows}) == len(rows), "Duplicate launch")
    brier = []
    mse = []
    at_least = positive = correct = watch = amounts = 0
    for r, truth, job in zip(rows, targets, sources, strict=True):
        (reading,) = job["readings"]
        factory, prefix = reading["sha256"]
        require(
            r["id"] == job["id"]
            and r["files_sha256_list"] == [{"factory": factory, "prefix": prefix}],
            "Job or input bytes differ from the sample manifest",
        )
        require(
            (r["id"], r["token_sha256"], r["prefix_sha256"])
            == (truth["id"], truth["token"], truth["prefix"]),
            "Wrong pairing",
        )
        require(
            r["status"] == "observed"
            and r["matched_expected_sha256"]
            and r["run_model_sha256"] == r["v2"]["sha256"] == release.BUNDLE
            and not r["v2"]["execution_allowed"]
            and not r["execution_allowed"],
            "Expected a hash-checked, unmodified single reading",
        )
        panel = r["v2"]["by_nanoton"]
        require(set(panel) == set(m.KEYS) == set(r["profiles"]), "Unexpected amount")
        per = []
        for key in m.KEYS:
            ref = truth["predictions"][key]
            item = panel[key]
            y = truth["outcomes"][key]
            require(
                (ref is None) == (item is None) == (y is None), "Different open amount"
            )
            if ref is None:
                continue
            require(
                item["stake_nanoton"] == int(key)
                and item["coherent"] is ref["coherent"]
                and r["profiles"][key]["min_out_raw"] == ref["proposal_min"]
                and math.isclose(
                    r["profiles"][key]["p_up20"],
                    ref["law"][5] + ref["law"][6],
                    abs_tol=1e-12,
                )
                and math.isclose(
                    r["profiles"][key]["p_up20_delay_5_10"],
                    ref["law"][6],
                    abs_tol=1e-12,
                )
                and math.isclose(item["expected_capped_roi"], ref["roi"], abs_tol=1e-12)
                and math.isclose(item["p_stressed_loss20"], ref["risk"], abs_tol=1e-12)
                and all(
                    math.isclose(r["profiles"][key]["events"][e], q, abs_tol=1e-12)
                    for e, q in zip(release.core.EVENTS, ref["law"], strict=True)
                ),
                "Output drift",
            )
            per.append(
                (
                    (item["expected_capped_roi"] - y["target"]) ** 2,
                    (item["p_stressed_loss20"] - y["tail"]) ** 2,
                    y["event"] >= 5,
                    y["positive"],
                )
            )
        if per:
            amounts += len(per)
            mse.append(fmean(x[0] for x in per))
            brier.append(fmean(x[1] for x in per))
            at_least += int(any(x[2] for x in per))
            positive += int(any(x[3] for x in per))
        chosen = r["v2"]["policy"]
        unguarded = {**r, "v2": {**r["v2"], "policy": release.k.decision(panel)}}
        checked = journal.attach(unguarded, r["local_inference_ns"])
        require(
            checked["over_budget"] is r["over_budget"]
            and chosen == checked["v2"]["policy"],
            "Decision changed",
        )
        if chosen["state"] == "watch":
            watch += 1
            correct += int(truth["outcomes"][str(chosen["stake_nanoton"])]["positive"])
    return {
        "source": tag,
        "ok": True,
        "execution_allowed": False,
        "model": release.BUNDLE,
        "launches": len(rows),
        "post_freeze": sum(r["v2"]["weights_precede_launch"] for r in rows),
        "profiles": amounts,
        "zero_trades": sum(r["trades"] == 0 for r in rows),
        "max_transactions": max(r["transactions"] for r in rows),
        "watch_last_pass": watch,
        "positive_watch_last_pass": correct,
        "positive_tokens": positive,
        "nominal_tokens": at_least,
        "mse": fmean(mse) if mse else None,
        "brier": fmean(brier) if brier else None,
    }


def human(r):
    yield f"Проверено с нуля по страницам транзакций. Совпали прогнозы для {r['launches']} запусков, {r['profiles']} сумм."
    yield f"Из них после фиксации весов {r['post_freeze']}. Наибольшее число транзакций в начале запуска {r['max_transactions']}."
    yield f"За первые 15 секунд не было сделок у {r['zero_trades']} из {r['launches']} запусков."
    yield f"Отмечено {r['watch_last_pass']}, из них в плюсе {r['positive_watch_last_pass']}."
    yield f"Рост ≥20% хотя бы при одной сумме у {r['nominal_tokens']}. Положительный итог после расходов у {r['positive_tokens']}."
    if r["brier"] is not None:
        yield f"Brier риска {r['brier']:.6f}. MSE оценки ROI {r['mse']:.6f}."
    t = r["latency"]
    yield f"Локальный p99 {t['p99_ms']:.3f} мс. Свыше 40 мс у {t['over_budget']} из {t['n']}."
    yield "Использован архив. Доставка за 15 секунд и фактические сделки не проверены."
