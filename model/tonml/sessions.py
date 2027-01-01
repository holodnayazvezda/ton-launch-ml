"""Read-only scorecard for local TON sampling logs. One decision per discovery, no HTTP client."""

from __future__ import annotations

import re
from pathlib import Path

from .core import DATA, OBSERVE, TON, digest, iso, read, require
from .live_models import evaluate, original
from .mark_plan import COST, HOLD, LAG, STAKE
from .verify import check_fields, lines

NS = 10**9
PATTERN = r"[0-9]{8}T[0-9]{6}Z"


def timing(item, forecast, captures, requests):
    """Use the last prefix the scanner accepted before entry. Never backfill from a later read."""
    seq = item["live_seq"]
    source = requests[seq]
    deadline = (item["t0"] + OBSERVE + LAG) * NS
    require(
        source["kind"] in ("live60", "live63")
        and source["account"] == item["account"] == forecast["jetton"]
        and not source["error"]
        and source["prefix_sha256"] == forecast["prefix_sha256"]
        and (item["t0"] + OBSERVE) * NS
        <= source["received_utc_ns"]
        <= source["processed_utc_ns"]
        <= deadline,
        "Wrong pre-entry observation",
    )
    if seq not in captures:
        return "prefix_replay_only", None
    live = captures[seq]
    delta = (deadline - live["scored_ns"]) / 1e6
    check_fields(
        live,
        forecast=forecast,
        received_ns=source["received_utc_ns"],
        deadline_utc=iso(deadline // NS),
        ready_before_65=delta > 0,
        remaining_ms=delta,
    )
    require(source["processed_utc_ns"] <= live["scored_ns"], "Score timestamp precedes prefix")
    return "score_before_entry" if delta > 0 else "score_late", delta


def summary(root, reviews):
    root, reviews = Path(root), Path(reviews)
    require(root.resolve() == root and re.fullmatch(PATTERN, root.name), "Not a local session")
    report = read(root / "report.json")
    totals = report["summary"]
    cfg = read(root / "plan.json", report["plan_sha256"])
    end = read(root / "end.json", report["end_sha256"])
    requests = lines(root / "requests.jsonl")
    request_map = {r["seq"]: r for r in requests}
    require(
        len(requests) == len(request_map) == end["attempts"] == totals["requests"]
        and end["requests_sha256"] == digest(root / "requests.jsonl"),
        "Changed request log",
    )
    for filename in ("observations.jsonl", "asof.jsonl", "later.jsonl"):
        require(digest(root / filename) == report["files"][filename], "Changed prefix data")
    markers = (root / "scoring.json").is_file()
    study = read(root / "scoring.json") if markers else {"study": "quote"}
    bundle = original(root)
    if markers:
        check_fields(study, model_sha256=bundle[1], execution_allowed=False)
    score_path = root / ("scored.json" if markers else "offline_scores.json")
    scores = read(score_path)
    check_fields(
        scores,
        model_sha256=bundle[1],
        execution_allowed=False,
        plan_sha256=report["plan_sha256"],
        requests_sha256=end["requests_sha256"],
        launches=totals["launches"],
        decision_prefixes=totals["decision_prefixes"],
    )
    log = root / "scores.jsonl"
    live = lines(log) if log.is_file() else []
    require(
        len(live) == len({r["seq"] for r in live}) and (markers or not live),
        "Duplicate or unmarked live response",
    )
    captures = {r["seq"]: r for r in live if "forecast" in r}
    obs = lines(root / "observations.jsonl")
    require(len(obs) == totals["launches"] == len({r["account"] for r in obs}), "Repeated discovery")
    rows = []
    prefixes = lines(root / "asof.jsonl")
    preds = {p["launch"]["account"]: evaluate(p, bundle) for p in prefixes}
    require(len(preds) == len(prefixes) == totals["decision_prefixes"], "Wrong score count")
    for entry, saved in zip(obs, scores["observations"], strict=True):
        addr = entry["account"]
        f = preds.get(addr)
        check_fields(saved, account=addr, asof=f)
        require(entry["ready_by_65"] == (f is not None), "Inconsistent as-of coverage")
        if f is None:
            rows.append(dict(jetton=addr, delivery="no_prefix", status=entry["status"]))
            continue
        delivery, remains = timing(entry, f, captures, request_map)
        rows.append(
            dict(
                jetton=addr,
                activation_utc=entry["t0"],
                prefix_sha256=f["prefix_sha256"],
                decision_utc=f["decision_utc"],
                delivery=delivery,
                remaining_ms=remains,
                trades=f["trades"],
                p=f["p_positive_mark"],
                status=f["status"],
                unseen_in_fit=f.get("curve_support", {}).get("unseen_in_fit"),
                adaptive_group_n=f.get("adaptation", {}).get("group_n"),
            )
        )
    available = [r for r in rows if r["delivery"] != "no_prefix"]
    dest = reviews / root.name
    require(dest.resolve() == dest, "Redirected review")
    checked = (dest / "report.json").is_file()
    if checked:
        later = read(dest / "report.json")
        receipt = read(dest / "forecasts.json", later["forecasts_sha256"])
        check_fields(
            receipt,
            session=root.name,
            model_sha256=bundle[1],
            session_forecasts_sha256=digest(score_path),
            captured_scores_sha256=digest(log) if log.is_file() else None,
            decision_prefixes=len(available),
            observed_launches=len(rows),
            clock=OBSERVE,
            lag=LAG,
            hold=HOLD,
            position_nanoton=STAKE,
            extra_cost_nanoton=COST,
        )
        for i, (r, proof, c) in enumerate(
            zip(available, receipt["forecasts"], later["cases"], strict=True), 1
        ):
            check_fields(
                proof, **{k: r[k] for k in ("jetton", "activation_utc", "delivery", "prefix_sha256")}
            )
            val = c["quote_net_nanoton"]
            check_fields(
                c,
                jetton=r["jetton"],
                delivery=r["delivery"],
                original_p=r["p"],
                status=r["status"],
                decision_utc=r["decision_utc"],
                data_sha256=digest(dest / f"{i:02d}.json.gz"),
                strict_execution=None,
                quote_net_ton=None if val is None else val / TON,
                positive_mark=int(val is not None and val > 0),
            )
            r.update(quote_net_ton=c["quote_net_ton"], prefix_confirmed=c["first_minute_still_matches"])
        check_fields(later, launched=len(rows), unavailable_prefix=len(rows) - len(available))
        check_fields(
            later["reviewed"],
            n=len(available),
            known_marks=sum(r["quote_net_ton"] is not None for r in available),
        )
    ontime = [r for r in available if r["delivery"] == "score_before_entry" and r["p"] is not None]
    polls = [r["received_utc_ns"] for r in requests if r["kind"] == "factory" and not r["error"]]
    gap = max(((b - a) / NS for a, b in zip(polls, polls[1:])), default=None)
    return dict(
        session=root.name,
        study=study["study"],
        minutes=cfg["minutes"],
        launches=len(rows),
        requests=len(requests),
        errors=sum(bool(r["error"]) for r in requests),
        max_success_gap_s=gap,
        prefixes=len(available),
        timely=len(ontime),
        reviewed=len(available) if checked else 0,
        timely_signals=sum(r["status"] == "watch_positive_estimate" for r in ontime),
        reviewed_timely=len(ontime) if checked else 0,
        review_complete=checked,
        cases=rows,
    )


def sessions(data=DATA):
    output = {"sessions": [], "unfinished": []}
    for path in sorted((data / "ton_ml_latency").glob("*")):
        if not re.fullmatch(PATTERN, path.name):
            continue
        if not (path / "report.json").is_file() or not any(
            (path / k).is_file() for k in ("scored.json", "offline_scores.json")
        ):
            output["unfinished"].append(path.name)
            continue
        output["sessions"].append(summary(path, data / "ton_ml_review"))
    return output


def show(data=DATA):
    result = sessions(data)
    print(
        "Сеанс UTC           Мин. Запуски  Первые 60 с  Вовремя  Прошли фильтры  Проверено  Ошибки GET"
    )
    names = {
        "prefix_replay_only": "повтор",
        "no_prefix": "нет минуты",
        "score_late": "поздно",
        "score_before_entry": "вовремя",
    }
    for x in result["sessions"]:
        print(
            f"{x['session']}  {x['minutes']:4}  {x['launches']:6}  {x['prefixes']:11}  {x['timely']:7}  {x['timely_signals']:14}  {x['reviewed']:9}  {x['errors']:3}/{x['requests']}"
        )
        for r in x["cases"]:
            p = "н/д" if r.get("p") is None else f"{r['p']:.2%}"
            mark = (
                "нет проверки"
                if "quote_net_ton" not in r
                else ("неизвестно" if r["quote_net_ton"] is None else f"{r['quote_net_ton']:+.6f} TON")
            )
            flag = " · параметры новые для базовых весов" if r.get("unseen_in_fit") else ""
            if r.get("adaptive_group_n") is not None:
                flag += f" · в калибровке группы {r['adaptive_group_n']}"
            if r.get("prefix_confirmed") is False:
                flag += " · первая минута изменилась"
            print(
                f"  {r['jetton'][:14]}…  {names[r['delivery']]} · P(+) {p} · {r['status']} · оценка {mark}{flag}"
            )
    if result["unfinished"]:
        print("Без итогового журнала", ", ".join(result["unfinished"]))
    print("Вовремя — прогноз записан до +65 с. Проверено — число сверок с историей, включая повторы.")
    print("Один прогноз на запуск. Котировки рассчитаны и для пропущенных жетонов. Сделок не было.")
