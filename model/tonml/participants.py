"""First-minute participant features. Wallet identifiers are join keys only, never numeric inputs."""

from __future__ import annotations

import gzip
import math
from collections import Counter, defaultdict, deque
from itertools import combinations

from .core import END, OBSERVE, TON, digest, encode, put, read, require, save
from .first_seen import PLAN, ROOT, plan, tag
from .inference import decode
from .mark_runtime import CURRENT, SPLITS, TABLES
from .verify import number, table

SNAPSHOT = ROOT / "interactions.jsonl.gz"
PROOF = ROOT / "interactions.json"
DAY = 86400
TRAIL = DAY * 60
MAX_BUYERS = 24
AGE = ("issuer_first_known", "issuer_age_days", "issuer_first_amount_known", "issuer_first_ton")
NETWORK = (
    "issuer_count",
    "issuer_prior_win",
    "issuer_prior_risk",
    "buyer_ever_share",
    "buyer_frequent_share",
    "buyer_issuer_share",
    "buyer_with_issuer",
    "buyer_prior_win",
    "buyer_prior_risk",
    "buyer_prior_count",
    "pair_weight",
    "pair_recurrence",
    "pair_similarity",
    "cohort_crowding",
    "unlinked_flow",
    "outsiders_not_in_pairs",
)
FAMILIES = {"price": (), "history": NETWORK, "age": AGE, "both": NETWORK + AGE}


def interaction(launch, events):
    a = launch["account"]
    owner = tag(launch["request_sender"])
    spend = Counter()
    for e in events:
        age = e["event_utc"] - launch["activation_utc"]
        require(
            e["account"] == a
            and 0 <= age < OBSERVE
            and e["side"] in ("buy", "sell")
            and e.get("age_seconds", age) == age,
            "Invalid early trade",
        )
        if e["side"] == "buy":
            who = tag(e["trader"])
            if who != owner:
                require(
                    type(e["quote_nanoton"]) is int and e["quote_nanoton"] >= 0, "Bad early purchase"
                )
                spend[who] += e["quote_nanoton"]
    top = sorted(spend.items(), key=lambda pair: (-pair[1], pair[0]))[:MAX_BUYERS]
    return dict(
        jetton=a,
        t0=launch["activation_utc"],
        issuer=owner,
        external=len(spend),
        buyers=[[k, v] for k, v in top],
        turnover=sum(spend.values()),
    )


def prepare():
    from .durations import sources

    plan()
    parts = []
    seen = set()
    for development in (True, False):
        for key, l, tape in sources(development):
            x = interaction(l, (e for e in tape if e["age_seconds"] < OBSERVE))
            require(x["jetton"] not in seen, "Repeated launch")
            seen.add(x["jetton"])
            parts.append(dict(period=key, **x))
    parts.sort(key=lambda r: (r["t0"], r["jetton"]))
    body = b"".join(encode(r) for r in parts)
    doc = dict(
        plan=PLAN,
        rows=len(parts),
        owners=len({r["issuer"] for r in parts}),
        external=sum(r["external"] > 0 for r in parts),
        limited=sum(r["external"] > MAX_BUYERS for r in parts),
        buyers=len({x[0] for r in parts for x in r["buyers"]}),
        maximum=MAX_BUYERS,
        clock="First minute only. All deployments retained. No outcomes in this file.",
    )
    if SNAPSHOT.is_file():
        require(gzip.decompress(SNAPSHOT.read_bytes()) == body, "Changed historical interactions")
    else:
        put(SNAPSHOT, gzip.compress(body, mtime=0))
    doc["sha256"] = digest(SNAPSHOT)
    if PROOF.exists():
        require(read(PROOF) == doc, "Different history coverage")
    else:
        save(PROOF, doc)
    return doc


def interactions():
    plan()
    proof = read(PROOF)
    require(proof["plan"] == PLAN and digest(SNAPSHOT) == proof["sha256"], "Stale interactions")
    with gzip.open(SNAPSHOT, "rb") as stream:
        values = [decode(s) for s in stream]
    require(
        len(values) == proof["rows"] == len(set(r["jetton"] for r in values))
        and sorted(values, key=lambda r: (r["t0"], r["jetton"])) == values,
        "Missing or unordered interactions",
    )
    return values


def labels():
    result = {}
    for period in ("development", *SPLITS):
        base = TABLES if period == "development" else CURRENT
        tags = table(base / (period + "_labels.csv"))
        entries = table(TABLES / (period + "_features.csv"))
        for t, x in zip(tags, entries, strict=True):
            a = x["jetton"]
            require(
                a == t["jetton"] and x["t0"] == t["t0"] and a not in result, "Invalid participant labels"
            )
            net = number(t["net_main"])
            ok = not (int(x["graduated_60s"]) or int(x["no_entry"]))
            result[a] = dict(
                win=int(t["win"]),
                loss=int(t["loss_or_missing"]),
                eligible=ok,
                period=period,
                t0=int(t["t0"]),
                factory=int(x["factory_utc"]),
                net=net,
            )
    return result


def age_values(row, origins):
    first = origins.get(row["issuer"])
    if first is None or first["status"] != "first":
        return dict.fromkeys(AGE, 0)
    t = first["timestamp"]
    require(
        0 < t < row["t0"] and first["prev_lt"] == 0 and first["prev_hash"] == "0" * 64,
        "An origin must be earlier than this launch and have no indexed predecessor",
    )
    value = first["amount"]
    require(value is None or type(value) is int and value >= 0, "Invalid incoming amount")
    return dict(
        zip(AGE, (1, (row["t0"] - t) / DAY, int(value is not None), (value or 0) / TON), strict=True)
    )


class Memory:
    """Only mature launches are admitted. Pair counts never include a concurrent or test launch."""

    def __init__(self):
        self.items = deque()
        self.pending_cutoff = 0
        self.as_creator = defaultdict(Counter)
        self.as_buyer = defaultdict(Counter)
        self.repeated = Counter()
        self.co = Counter()
        self.totals = Counter()

    def _change(self, row, y, step):
        creator = row["issuer"]
        buyers = sorted(k for k, _ in row["buyers"])
        require(
            len(set(buyers)) == len(buyers) <= MAX_BUYERS and creator not in buyers, "Invalid buyer set"
        )
        for p in (self.totals, self.as_creator[creator], *(self.as_buyer[k] for k in buyers)):
            p["n"] += step
            p["win"] += step * y["win"]
            p["loss"] += step * y["loss"]
        for a in buyers:
            self.repeated[creator, a] += step
            if not self.repeated[creator, a]:
                del self.repeated[creator, a]
        for pair in combinations(buyers, 2):
            self.co[pair] += step
            if not self.co[pair]:
                del self.co[pair]

    def advance(self, until, rows):
        require(
            until >= self.pending_cutoff and until % DAY == 0, "History must advance by calendar days"
        )
        self.pending_cutoff = until
        while self.items and self.items[0][0]["t0"] < until - TRAIL:
            x, y = self.items.popleft()
            self._change(x, y, -1)
        for x, y in rows:
            require(
                x["t0"] == y["t0"]
                and x["period"] == y["period"]
                and y["eligible"]
                and until - TRAIL <= x["t0"]
                and x["t0"] + END <= until
                and y["win"] in (0, 1)
                and y["loss"] in (0, 1)
                and (not self.items or x["t0"] >= self.items[-1][0]["t0"]),
                "Immature or unordered history",
            )
            self._change(x, y, 1)
            self.items.append((x, y))
        require(self.totals["n"] == len(self.items), "Broken rolling counts")

    def design(self, x):
        require(x["t0"] >= self.pending_cutoff > 0, "Future participant information")
        issuer = x["issuer"]
        creator = self.as_creator.get(issuer, Counter())
        basket = dict(x["buyers"])
        buyers = sorted(basket)
        require(
            len(basket) == len(x["buyers"]) <= MAX_BUYERS
            and issuer not in basket
            and 0 <= sum(basket.values()) <= x["turnover"]
            and all(v >= 0 for v in basket.values()),
            "Invalid turnover",
        )
        mass = max(1, sum(basket.values()))
        history = {k: self.as_buyer.get(k, Counter()) for k in buyers}

        def share(test):
            return sum(basket[a] for a in buyers if test(a)) / mass

        def prior(person, label):
            # A common base rate computed from the same frozen history. Use neutral zero for an unseen role.
            baseline = (self.totals[label] + (1 if label == "win" else 3)) / (self.totals["n"] + 20)
            return (person[label] - person["n"] * baseline) / (person["n"] + 8)

        prior_win = math.fsum(basket[k] * prior(history[k], "win") for k in buyers) / mass
        prior_risk = math.fsum(basket[k] * prior(history[k], "loss") for k in buyers) / mass
        frequency = math.fsum(basket[k] * math.log1p(history[k]["n"]) for k in buyers) / mass
        weight = seen = recurring = 0
        confidence = []
        linked = set()
        for a, b in combinations(buyers, 2):
            w = basket[a] * basket[b]
            weight += w
            count = self.co[a, b]
            seen += w * int(count > 0)
            similarity = count / math.sqrt(max(1, history[a]["n"] * history[b]["n"]))
            confidence.append(w * similarity)
            if count >= 2:
                recurring += w
                linked.update((a, b))
        out = (
            creator["n"],
            prior(creator, "win"),
            prior(creator, "loss"),
            share(lambda a: history[a]["n"] > 0),
            share(lambda a: history[a]["n"] >= 10),
            share(lambda a: self.as_creator.get(a, Counter())["n"] > 0),
            share(lambda a: self.repeated[issuer, a] > 0),
            prior_win,
            prior_risk,
            frequency,
            seen / max(weight, 1),
            recurring / max(weight, 1),
            math.fsum(confidence) / max(weight, 1),
            share(linked.__contains__),
            sum(basket[k] for k in buyers if k not in linked) / TON,
            len(buyers) - len(linked),
        )
        require(all(math.isfinite(a) for a in out), "Invalid memory features")
        return dict(zip(NETWORK, out, strict=True))


def fixed(history, outcomes, cutoff):
    ledger = Memory()
    ledger.advance(
        cutoff,
        (
            (x, outcomes[x["jetton"]])
            for x in history
            if cutoff - TRAIL <= x["t0"]
            and x["t0"] + END <= cutoff
            and outcomes[x["jetton"]]["eligible"]
        ),
    )
    return ledger


def causal(history, outcomes):
    ledger = Memory()
    values = {}
    i = 0
    for row in history:
        t = row["t0"] // DAY * DAY
        if ledger.pending_cutoff != t:
            end = i
            while end < len(history) and history[end]["t0"] + END <= t:
                end += 1
            added = (
                (x, outcomes[x["jetton"]])
                for x in history[i:end]
                if x["t0"] >= t - TRAIL and outcomes[x["jetton"]]["eligible"]
            )
            ledger.advance(t, added)
            i = end
        values[row["jetton"]] = ledger.design(row)
    require(len(values) == len(history), "Repeated launch")
    return values


if __name__ == "__main__":
    print(prepare())
