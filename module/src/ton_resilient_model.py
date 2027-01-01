"""Frozen R1 conditional confirmation at all integer +5..+10 delays. Local, read-only inference."""

from __future__ import annotations

import math
import re
import time
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import ton_pattern_local as pattern_app
import ton_verified_local as local
from tonml.core import DATA, digest, encode, read, require

BASE = DATA / "ton_fleet/sequence/resilient_entry/portable"
CUT = 1798416000
PUBLISHED_CUT = 1798502400
SCHEMA = "ton-resilient-local-v1"
PLAN = "4914aa88705fb7d5a8b6b6bbd8108ad2503203ddf920648efc95473720dfb875"
PUBLISHED = "90edd4389709cb74971e9261c5329a17417287fb06fdce0f67ff1643798e70fd"
AMOUNTS = (100_000_000, 500_000_000, 1_000_000_000, 2_000_000_000)
KEYS = tuple(map(str, AMOUNTS))
MODES = ("published", "r1")
SAFE = {
    "delivery_verified": False,
    "execution_allowed": False,
    "shadow_only": True,
    "promotion": False,
    "training": False,
    "network_requests": 0,
    "requires_wallet_snapshot": False,
    "harvest_allowed": False,
    "input_completeness_verified": False,
    "source_authenticated": False,
    "timeliness_verified": False,
}
Reject = local.Reject


def hashed(obj):
    return sha256(encode(obj)).hexdigest()


def issuer_id(address):
    require(
        type(address) is str and re.fullmatch(r"(?:0|-1):[a-fA-F0-9]{64}", address),
        "Issuer identity",
    )
    return sha256(
        b"ton-resilient/v1/issuer/" + address.upper().encode("ascii")
    ).hexdigest()


def quote(params, state, amount):
    if state is None:
        return None
    s, r = state
    v = amount * 10000 // (10000 + params["base_fee_bps"])
    out = (params["alpha"] - s) * v // (params["beta"] + r + v)
    if (
        out <= 0
        or s + out >= params["on_sell_supply"]
        or r + v >= params["raising_funds"]
    ):
        return None
    return out


def minimum(params, state, amount):
    s, r = state
    return -(-(20 * amount * (params["alpha"] - s)) // (21 * (params["beta"] + r)))


def trial(params, states, amount):
    values = [quote(params, state, amount) for state in states]
    if None in values:
        return 1.0, 1.0
    floor = minimum(params, states[0], amount)
    q0 = values[0]
    trough = min(values)
    fraction = 1.0 if q0 <= floor else min(1.0, (q0 - trough) / (q0 - floor))
    return fraction, float(trough < floor)


def valid_trade(p, state, post, m):
    s, r = state
    u, v = p["alpha"] - s, p["beta"] + r
    for fee in (0, 50, 60) if m.affiliate else (0,):
        mult = 10000 + p["base_fee_bps"] + fee
        if m.op == "sell":
            gross = v * m.principal // (u + m.principal)
            units = gross * 10000 // mult
            after = (s - m.principal, r - gross)
        else:
            paid = m.principal * 10000 // mult
            units = u * paid // (v + paid)
            after = (s + units, r + paid)
        if units == m.output and after == post:
            return True
    return False


def measures(launch, events, marks):
    # Input is already validated. Include unsuccessful decoded orders, even if they have no event.
    p = launch["parameters"]
    t = launch["activation_utc"]
    require(
        marks
        and marks[0].age == 0
        and marks[0].op == "init"
        and all(0 <= m.age < 15 for m in marks)
        and all(t <= e["event_utc"] < t + 15 for e in events),
        "Prefix ages",
    )
    states = []
    age = -1
    i = 0
    lt = -1
    state = (0, 0)
    bought = []
    buyers = set()
    sold = False
    failed = 0
    for k, m in enumerate(marks):
        require(m.age >= age and (m.op == "init") == (k == 0), "Command chronology")
        age = m.age
        if m.fills:
            event = events[i]
            i += 1
            require(
                m.decoded
                and state is not None
                and m.op in ("init", "buy", "sell")
                and event["event_utc"] == t + age
                and event["transaction_lt"] > lt
                and event["side"] == ("sell" if m.op == "sell" else "buy")
                and event["origin"]
                == ("factory_initial_buy" if k == 0 else "ordinary_trade"),
                "Command mismatch",
            )
            lt = event["transaction_lt"]
            post = (
                None
                if event["graduated"]
                else (event["circulating_supply_raw"], event["raised_funds_nanoton"])
            )
            require(
                event["account"].upper() == launch["account"].upper() and not m.aborted,
                "Wrong account or status",
            )
            if post is not None:
                require(
                    m.output
                    == event["quote_nanoton" if m.op == "sell" else "jetton_raw"]
                    and m.output > 0
                    and m.principal > 0
                    and 0 <= m.minimum <= m.output
                    and 0 <= post[0] < p["on_sell_supply"]
                    and 0 <= post[1] < p["raising_funds"]
                    and valid_trade(p, state, post, m),
                    "Unsupported fill",
                )
            state = post
            if m.op == "buy":
                bought.append(age)
                if not m.creator:
                    require(m.actor is not None, "Missing buyer")
                    buyers.add(m.actor)
            if m.creator and m.op == "sell":
                sold = True
        elif m.decoded and not m.creator and m.op == "buy":
            failed += 1
        states.append(state)
    require(i == len(events), "Unused events")
    if state is None:
        return (None,) * 4
    segments = []
    j = 1
    for end in (5, 10, 15):
        k = j
        while j < len(marks) and marks[j].age < end:
            j += 1
        segments.append(states[k - 1 : j])
    late = len({u for u in bought if u >= 10})
    clock = (
        (1 + bought[-1]) / 15 if bought else 0.0,
        late / 5,
        len(buyers) / (len(buyers) + 2),
        float(not buyers),
        float(sold),
        failed / (failed + 2),
    )
    used = max(state[0] / p["on_sell_supply"], state[1] / p["raising_funds"])
    init = states[0][1]
    reserve = p["beta"] + state[1]
    out = []
    for size in AMOUNTS:
        value = quote(p, state, size)
        if value is None:
            out.append(None)
            continue
        low = minimum(p, state, size)
        curve = (
            max(0.0, min(1.0, 20 * (value / low - 1))),
            size / (size + 0.02 * reserve),
            init / (init + 0.02 * p["beta"]),
            used,
        )
        row = (
            *curve,
            *clock,
            *(z for states0 in segments for z in trial(p, states0, size)),
        )
        require(len(row) == 16 and all(0 <= z <= 1 for z in row), "Feature domain")
        out.append(row)
    return tuple(out)


def decoded(payload, rows, first):
    launch = payload["launch"]
    events = payload["events"]
    idx = first.probe.feed.idx
    issuer = launch["request_sender"].upper()
    t = launch["activation_utc"]
    by_hash = {e["transaction_hash"].lower(): e for e in events}
    require(len(by_hash) == len(events), "Duplicate trade")
    markers = []
    ids = []
    for tx in rows:
        r = idx.transaction(tx, t)
        op = r["operation"]
        owner = (r["request_owner"] or r["sender"] or "").upper()
        require(
            0 <= r["age_seconds"] < 15 and r["account"] == launch["account"],
            "Transaction scope",
        )
        if op in ("buy", "sell", "init"):
            require(r["terms"] == "decoded" and owner, "Unknown order terms")
        ev = by_hash.pop(r["hash"], None)
        if ev is not None:
            require(
                not r["aborted"]
                and ev["transaction_lt"] == r["lt"]
                and ev["event_utc"] == r["utime"]
                and (op == "init" or owner == ev["trader"].upper()),
                "Trade linkage",
            )
        markers.append(
            SimpleNamespace(
                age=r["age_seconds"],
                op=op,
                fills=ev is not None,
                decoded=r["terms"] == "decoded",
                creator=owner == issuer,
                actor=owner,
                aborted=r["aborted"],
                principal=r["requested_amount"],
                minimum=r["min_out"],
                output=None
                if ev is None
                else ev["quote_nanoton" if op == "sell" else "jetton_raw"],
                affiliate=r["referrer_id"] is not None or r["partner_id"] is not None,
            )
        )
        ids.append([r["lt"], r["hash"]])
    require(not by_hash and markers, "Trade coverage")
    return measures(launch, events, markers), hashed(ids)


def probability(row, head):
    require(
        len(row) == len(head["center"]) == len(head["coefficient"]) == 16
        and all(0 <= z <= 1 for z in row),
        "Invalid inputs",
    )
    shift = math.fsum(
        0.5 * (x - m) * b
        for x, m, b in zip(row, head["center"], head["coefficient"], strict=True)
    )
    ratio = math.exp(max(-math.log(2), min(math.log(2), shift)))
    r = head["recent"]
    return r * ratio / (1 - r + r * ratio)


def resolve(heads, owner):
    return heads["without"].get(issuer_id(owner), heads["shared"])


def prices(levels, payload, rows, first, heads):
    launch = payload["launch"]
    issuer = launch["request_sender"]
    xs, chain = decoded(payload, rows, first)
    require(
        levels["schema"] == local.levels.MODE
        and levels["clock_seconds"] == [15, 20, 80]
        and levels["t0"] == launch["activation_utc"]
        and levels["token_sha256"]
        == sha256(launch["account"].upper().encode()).hexdigest()
        and levels["chain_sha256"] == chain
        and levels["prefix_sha256"] == hashed(payload)
        and set(levels["profiles"]) == set(KEYS)
        and all(levels[k] is v for k, v in local.levels.SAFE.items()),
        "Forecast identity",
    )
    require(sum(x is None for x in xs) in (0, 4), "Partial profile panel")
    head = resolve(heads, issuer)
    out = {}
    for name, row in zip(KEYS, xs, strict=True):
        cell = levels["profiles"][name]
        status = cell["status"]
        p = cell["p_confirmed_up20"]
        require(cell["stake_nanoton"] == int(name), "Amount")
        if status == "unavailable":
            require(p is None and row is None, "Unsupported price")
            weight = q = None
        elif status == "blocked":
            require(
                type(p) in (float, int) and p == 0.0 and row is not None,
                "Blocked price",
            )
            weight = None
            q = 0.0
        else:
            require(
                status == "ok"
                and type(p) in (float, int)
                and 0 < p < 1
                and row is not None,
                "Prediction",
            )
            weight = probability(row, head)
            q = p * weight
            require(0 < q <= p, "Non-nested probability")
        out[name] = {
            "stake_nanoton": int(name),
            "status": status,
            "p_confirmed_up20": p,
            "retention": weight,
            "p_resilient_up20": q,
        }
    return out, head["launches"]


def runtime():
    from tonml import lab_first15_probe as first

    modules = (
        local,
        local.levels,
        local.levels.pair,
        first.probe.feed,
        first.probe.feed.idx,
        first,
        pattern_app,
        pattern_app.joint,
        local.horizon,
        local.risk,
        local.panel.release,
    )
    return {
        "module": digest(__file__),
        "prefix": local.prefix.runtime_pins(),
        "imports": {m.__name__: digest(m.__file__) for m in modules},
    }


def r1_state(w, stamp):
    weights = {
        k: w[k] for k in ("adaptive", "fixed", "adjustment", "tree", "sales", "coefs")
    }
    base = {"weights": weights, "id": hashed(weights), "issued_ns": stamp, "until": CUT}
    request = {
        "weights": w["request"],
        "base": base,
        "prefix": base["id"],
        "id": hashed([base["id"], w["request"]]),
        "issued_ns": stamp,
        "until": CUT,
    }
    return {
        "parent": request["id"],
        "weights": w["levels"],
        "base": request,
        "id": hashed([request["id"], w["levels"]]),
        "issued_ns": stamp,
        "until": CUT,
    }


def published_state():
    joint = pattern_app.joint.load(pattern_app.RELEASE)
    h = joint["base"]
    r = local.panel.release.load(local.RISK)
    require(
        joint["issued_ns"] == pattern_app.ISSUED_NS
        and joint["id"] == pattern_app.RELEASE
        and h["id"] == local.HORIZON == joint["parent"]
        and r["id"] == local.RISK
        and h["base"] == r["base"]
        and r["parent"] == h["parent"] == h["base"]["id"] == PUBLISHED,
        "Published lineage",
    )
    require(
        h["base"]["until"] == h["base"]["base"]["until"] == CUT
        and h["base"]["base"]["base"]["until"] == PUBLISHED_CUT,
        "Published cut",
    )
    return h["base"], joint, r


def pattern_result(levels, payload, source, joint, risk):
    h = local.horizon.project(levels, joint["base"])
    r = local._risk(levels, payload, risk)
    require(
        h["levels_sha256"] == r["levels_sha256"] == hashed(levels), "Levels ownership"
    )
    prior = {
        "schema": "ton-verified-local-v1",
        **source,
        **local.horizon.SAFE,
        "risk": r,
        "horizon": h,
    }
    return pattern_app._combine(prior, joint)


def _reader(mode, release, issued_ns, state, heads, retention, joint=None, risk=None):
    from tonml import lab_first15_probe as first

    feed = first.probe.feed
    require(
        mode in MODES
        and (mode == "published")
        == (state["id"] == PUBLISHED)
        == (joint is not None)
        == (risk is not None),
        "Mode mismatch",
    )

    def calculate(factory_file, prefix_file, expected, pattern, both):
        try:
            local._need(
                mode == "published" or (pattern is None and not both),
                "Нельзя передавать Pattern в режиме R1",
            )
            pages = [
                local._bytes(path, first.probe.MAX_BODY)
                for path in (factory_file, prefix_file)
            ]
            pins = tuple(sha256(blob).hexdigest() for blob in pages)
            local._need(
                expected is None or tuple(expected) == pins,
                "Контрольные суммы файлов не совпали",
            )
            factory_rows = local._page(pages[0], feed.idx, feed.FACTORY)
            rows = local._page(pages[1], feed.idx)
            pair = feed.factory_candidates(factory_rows).get(rows[0]["account"])
            local._need(pair is not None, "Запуск отсутствует в Factory")
            t0 = rows[0]["now"]
            local._window(pair[0]["factory_tx"]["chain_utc"], t0, issued_ns)
            levels, payload = local._levels(pair, rows, state, first)
            profiles, n = prices(levels, payload, rows, first, heads)
            source = {
                "source": "local_files",
                "files_sha256": {"factory": pins[0], "prefix": pins[1]},
                "matched_expected_sha256": expected is not None,
                **dict.fromkeys(pattern_app.CHECKS, False),
            }
            answer = {
                "schema": SCHEMA,
                "model": release,
                "mode": mode,
                "issued_ns": issued_ns,
                "carrier_model": state["id"],
                "retention_model": retention,
                "prefix_until": state["base"]["base"]["until"],
                "levels_until": state["until"],
                "retention_until": CUT,
                "levels_sha256": hashed(levels),
                "donor_launches": n,
                "profiles": profiles,
                "conditional_payout": True,
                "decision_s": 15,
                "sell_decision_s": 75,
                "price_cap_bps": 500,
                "target_percent": 20,
                "cost_nanoton": 6967256,
                "certificate_required": True,
                "delay_seconds": [5, 6, 7, 8, 9, 10],
                **{
                    k: levels[k]
                    for k in (
                        "t0",
                        "token_sha256",
                        "chain_sha256",
                        "prefix_sha256",
                        "clock_seconds",
                    )
                },
                **source,
                **SAFE,
            }
            if pattern is not None or both:
                reference = pattern_result(levels, payload, source, joint, risk)
                local._need(
                    pattern is None or encode(pattern) == encode(reference),
                    "Pattern не совпадает с пересчётом по исходным файлам",
                )
                if both:
                    return {"pattern": reference, "resilient": deepcopy(answer)}
            return answer
        except Reject:
            raise
        except OSError:
            raise Reject("Не удалось прочитать обычный локальный файл") from None
        except Exception:  # noqa: BLE001
            raise Reject(
                "Не пройдена проверка формата, цепочки, сообщений или расчёта"
            ) from None

    def predict(factory_file, prefix_file, expected=None, *, pattern=None):
        return calculate(factory_file, prefix_file, expected, pattern, False)

    def bundle(factory_file, prefix_file, expected=None):
        return calculate(factory_file, prefix_file, expected, None, True)

    if mode == "published":
        predict.bundle = bundle
    return predict


def load(*, mode, release, issued_ns):
    require(type(mode) is str and mode in MODES, "Explicit mode required")
    require(
        type(release) is str and re.fullmatch("[a-f0-9]{64}", release), "Missing pin"
    )
    doc = read(BASE / "release.json", release)
    require(
        doc["schema"] == SCHEMA
        and doc["plan"] == PLAN
        and doc["runtime"] == runtime()
        and doc["cut"] == CUT
        and doc["published_cut"] == PUBLISHED_CUT
        and doc["published"] == PUBLISHED
        and doc["pattern"] == pattern_app.RELEASE
        and doc["issued_ns"] == issued_ns
        and pattern_app.ISSUED_NS < issued_ns <= time.time_ns(),
        "Release mismatch",
    )
    heads = read(BASE / "retention.json", doc["retention"])
    require(
        heads["cut"] == CUT
        and heads["latest"] < CUT
        and heads["plan"] == PLAN
        and heads["shared"]["launches"] == 157
        and heads["shared"]["profiles"] == 573
        and len(heads["without"]) == 55
        and all(8 <= h["launches"] < 157 for h in heads["without"].values()),
        "Head lineage",
    )
    joint = risk = None
    if mode == "published":
        state, joint, risk = published_state()
    else:
        state = r1_state(read(BASE / "r1.json", doc["r1"]), issued_ns)
        require(state["id"] == doc["r1_carrier"], "R1 carrier")
    return _reader(
        mode, release, issued_ns, state, heads, doc["retention"], joint, risk
    )
