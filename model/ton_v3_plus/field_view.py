"""Portable audit of the closed observation sessions. This module never polls."""

from __future__ import annotations

from collections import Counter

from tonml.core import digest, iso, read, require

from .sources import HOME
from .weights import BUNDLE

MAIN = "56f6944f95c13bd99000ce637e615bfca470d5ebfe72342ad01f0100ef632fb8"
EXTRA = "b7762d0589c10e6cb92e096caa831aa24ac6468087358b28e75edd7b809b0611"


def aggregate(rows, field):
    keys = set()
    counts = Counter()
    for r in rows:
        require(r["token"] not in keys, "Duplicate observed launch")
        keys.add(r["token"])
        for k, v in r[field].items():
            require(v in (True, False), "Invalid observation flag")
            counts[k] += int(v)
    return keys, dict(counts)


def window(path, key, hours):
    protocol = read(path / "protocol.json", key)
    archive = read(path / "after.json")
    t0, t1 = protocol["start"], protocol["end"]
    stat = archive["statistics"]
    require(
        protocol["v3_plus"] == BUNDLE
        and archive["protocol"] == key
        and not (
            archive["training"]
            or archive["execution_allowed"]
            or archive["live_validated"]
        )
        and list(archive["windows"]) == protocol["after"]
        and t1 - t0 == hours * 3600
        and archive["attempted_hours"] == hours
        and stat["after_weights"] == stat["n"],
        "Wrong chronological release",
    )
    slots = []
    for s, record in archive["windows"].items():
        require(record["name"] == s and record["protocol"] == key, "Reordered result")
        slots.append(
            {
                "name": s,
                "state": record["state"],
                "prefixes": record["prefixes"],
                "index_unknown": record["unknown"],
                "excluded": record["excluded"],
            }
        )
    require(
        sum(s["prefixes"] for s in slots if s["state"] == "sealed") == stat["n"],
        "Unmatched count",
    )
    return {
        "start": iso(t0),
        "end_exclusive": iso(t1),
        "slots": slots,
        "incomplete": archive["incomplete"],
        "n": stat["n"],
        "active": stat["active"],
        "issuers": stat["issuers"],
        "fees": stat["fees"],
        "watch": stat.get("plus", {}).get("selected", 0),
        "any_positive": stat["any_positive"],
        "any_nominal20": stat["any_nominal20"],
        "unknown": stat["unknown"],
        "loss_v3": stat.get("v3", {}).get("loss"),
        "loss_plus": stat.get("plus", {}).get("loss"),
    }, archive


def report():
    if not (HOME / "extension_hour/delivery.json").is_file():
        return {
            "ready": False,
            "execution_allowed": False,
            "training": False,
            "live_validated": False,
        }
    hours = HOME / "extension_hour"
    main, doc = window(HOME / "forward", MAIN, 5)
    extra, one = window(hours, EXTRA, 1)
    first, second, add = (
        read(HOME / p)
        for p in ("field.json", "age80_field.json", "extension_hour/delivery.json")
    )
    require(
        doc["statistics"] == first["reference"]
        and first["version"] == BUNDLE
        and one["previous"]
        == first["after"]
        == second["after"]
        == digest(HOME / "forward/after.json")
        and add["archive"] == digest(hours / "after.json")
        and add["plan"] == digest(hours / "delivery_plan.json")
        and read(hours / "delivery_plan.json")["study"] == EXTRA
        and main["end_exclusive"] == extra["start"]
        and not (
            first["partial"] or second["partial"] or second["smoke"] or add["smoke"]
        ),
        "Unsealed field report",
    )
    k, a = aggregate(first["pairs"], "states")
    j, b = aggregate(second["pairs"], "states")
    m, c = aggregate(add["pairs"], "counts")
    require(
        j <= k
        and not m.intersection(k)
        and len(k) == main["n"]
        and len(m) == extra["n"]
        and a == first["counts"]
        and b == second["counts"]
        and c == add["counts"]
        and one["joint_secondary"]["n"] == len(m) + len(k),
        "Inconsistent matched cohort",
    )
    return {
        "ready": True,
        "version": BUNDLE,
        "original": main,
        "extension": extra,
        "age15": a,
        "age80": b,
        "extension_observed": c,
        "monitored_s_15": first["intervals"]["inside_seconds"],
        "monitored_s_80": second["intervals"]["inside_seconds"],
        "seconds_80": second["intervals"]["seconds"],
        "monitored_s_extra": add["timespan"]["inside_seconds"],
        "execution_allowed": False,
        "training": False,
        "live_validated": False,
    }


def describe(q):
    if not q["ready"]:
        yield "Отдельная проверка новых запусков пока не закрыта."
        return
    yield "Запуски после фиксации весов · 1 января 2027 г., UTC"
    for group in ("original", "extension"):
        part = q[group]
        yield f"{part['start'][11:16]}–{part['end_exclusive'][11:16]} · запусков {part['n']}, доступно {part['active']}, наблюдать {part['watch']}."
        yield f"  Плюс хотя бы для одной суммы у {part['any_positive']}, номинально ≥20% у {part['any_nominal20']}, неопределённых выплат у {part['unknown']}."
        if part["incomplete"]:
            yield f"  Неполных окон {part['incomplete']}. Их исходы в оценку не входят."
    for age, ref, yes, total, secs, horizon in (
        (15, "age15", "twice_same_inside", "opportunity", "monitored_s_15", 18000),
        (
            80,
            "age80",
            "confirmed_eligible_same_inside",
            "eligible_inside",
            "monitored_s_80",
            q["seconds_80"],
        ),
    ):
        n = q[ref].get(total, 0)
        hits = q[ref].get(yes, 0)
        yield f"+{age} с · два своевременных чтения и совпадение с архивом {hits}/{n} при работающем наблюдателе. Наблюдение {q[secs]:.0f} из {horizon} с."
    v = q["extension_observed"]
    yield f"Отдельный шестой час · на +15 с {v.get('confirmed_same15', 0)}/{v.get('opportunity15', 0)}, на +80 с {v.get('eligible_confirmed_same80', 0)}/{v.get('eligible_opportunity80', 0)}. Наблюдение {q['monitored_s_extra']:.0f} из 3600 с."
    yield "На +80 учтены только подходящие запуски. Нулевой знаменатель означает отсутствие наблюдений."
    yield "Результаты рассчитаны по архиву. Время подтверждено локальными журналами. Реальных ордеров нет."
