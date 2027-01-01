"""Confirm a completed index window against native TON account heads and transaction BOCs."""

from __future__ import annotations

import gzip
import re
import time
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .core import DATA, digest, encode, put, read, require
from .inference import decode
from .market import FACTORY
from .update import SECONDS, config, directory, header, label
from .verify import lines

PINS = {
    "checkpoint": "(-1,8000000000000000,111174304):BABAF424FE1F0FA194910E9F7522CB88BBFCF4C1A6AD96149D9F8C9124D9DC23:7FE353A36AA1D186FF0BE66ABB53D7F24027075B6F993B0D63652ED18C639C54",
    "checkpoint_source": "TON Center v2 previous key block obtained over HTTPS using the TON Center updater procedure",
    "peer_index": 14,
    "executable_sha256": "854003c1dec31ca789385b519081ad4d81b97fe5f511f8c1fd753e52e3315516",
    "config_sha256": "60233365eb4e9ae06d9822f1e4546667ef79d6a5df75686c7cc87d4d7830be3d",
}
TRACE_FIELDS = ("hash", "utime", "lt", "state_update_old", "state_update_new", "raw")
BATCH = 10
PAGE = 75
MAX_BYTES = 4_000_000
MAX_PAGES = 50
ROOT = DATA / "ton_ml_evidence"


def checked(path):
    require(path.resolve() == path, "Redirected native evidence")
    return path


def store(path, body):
    if checked(path).is_file():
        require(path.read_bytes() == body, "Changed proof archive " + path.name)
    else:
        put(path, body)


def compressed(path):
    import io

    with gzip.GzipFile(fileobj=io.BytesIO(checked(path).read_bytes())) as f:
        raw = f.read(2 * MAX_BYTES + 1)
    require(0 < len(raw) <= 2 * MAX_BYTES, "Native record too large")
    return decode(raw)


def client():
    import ton_native_proof as native

    class Measured(native.NativeProofClient):
        def _run(self, action, command, deadline):
            time.sleep(0.6)
            return super()._run(action, command, deadline)

    return Measured(
        executable=DATA / "ton_uranus_tools/lite-client",
        config=DATA / "ton_uranus_tools/mainnet.json",
        timeout_seconds=50,
        max_block_age_seconds=120,
        **PINS,
    )


def check_heads(receipt, keys, src):
    import ton_native_proof as native
    from ton_uranus_trade import check_receipt

    require(
        receipt["checkpoint"] == PINS["checkpoint"]
        and receipt["source"]["network"] == "ton-mainnet"
        and all(receipt["source"][k] == v for k, v in PINS.items() if k != "checkpoint")
        and set(receipt["accounts"]) == set(keys),
        "Unexpected account proof source",
    )
    for command in receipt["commands"]:
        require(
            not any(bad in native.native_lines(command) for bad in native.NATIVE_PROOF_REJECTIONS),
            "Rejected native block proof",
        )
    check_receipt(receipt)
    require(
        receipt["verified_utc_ms"] >= src["available_at"] * 1000
        and min(x["verified_through_utc"] for x in receipt["accounts"].values()) >= src["end"] - 1,
        "Proof precedes this archived window",
    )
    return receipt["accounts"]


def capture(path, keys, src, remote):
    import ton_native_proof as native

    if remote and not checked(path).exists():
        reader = client()
        for attempt in range(3):
            try:
                now = reader.discover_candidate()
                receipt = reader.certify(now["masterchain_block"], keys)
                break
            except (OSError, native.ProofUnavailable):
                if attempt == 2:
                    raise
                time.sleep(5 * 2**attempt)
        check_heads(receipt, keys, src)
        store(path, gzip.compress(encode(receipt), mtime=0))
    return check_heads(compressed(path), keys, src)


def prepare(name):
    import ton_day

    root = directory(name)
    spec = config()
    require(name in [spec["pilot"], *spec["windows"]], "Only the four fixed research windows")
    ton_day.check_window(name)
    src = header(name)
    target = checked(ROOT / name)
    launches = lines(root / "launches.jsonl")
    keys = [FACTORY] + sorted(r["account"] for r in launches)
    require(len(keys) == len(set(keys)) and len(keys) <= 1501, "Duplicate address or excessive window")
    doc = dict(
        window=name,
        inventory=src["results"],
        commitment=src["commitment"],
        batch=BATCH,
        page=PAGE,
        keys=keys,
        requested_horizon=SECONDS,
        pins=PINS,
        policy="Same entries as primary comparison. Compare native transaction chains after reading outcomes. No score replacement.",
    )
    return root, target, src, doc


def heads(name, *, fetch=False):
    root, folder, source, doc = prepare(name)
    file = checked(folder / "scope.json")
    if fetch:
        store(file, encode(doc, pretty=True))
    require(doc == read(file), "Changed membership")
    keys = doc["keys"]
    result = {}
    for i in range(0, len(keys), BATCH):
        path = folder / "proofs" / f"{i:04d}.json.gz"
        part = capture(path, keys[i : i + BATCH], source, fetch)
        result.update(part)
        if fetch:
            print("Native heads", len(result), "/", len(keys), flush=True)
    for r in lines(root / "launches.jsonl"):
        require(
            result[r["account"]]["verified_through_utc"] >= r["activation_utc"] + SECONDS - 1,
            "Early head",
        )
    return root, folder, source, result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Pages:
    def __init__(self, folder, budget):
        self.budget = budget
        self.folder = folder
        self.log = checked(folder / "requests.jsonl")
        self.used = {}
        self.bytes = 0
        self.count = 0
        prior = lines(self.log) if self.log.exists() else []
        for r in prior:
            require(not r.get("denied"), "Previous TonAPI denial")
        if budget:
            from ton_ml_tonapi_rate import PacedOpener

            self.opener = build_opener(NoRedirect)
            self.paced = PacedOpener(self)

    def open(self, request, **kwargs):
        require(
            self.budget > 0 and self.bytes < 150_000_000,
            "Read budget reached. Resume with the same window.",
        )
        self.budget -= 1
        self.count += 1
        start = time.time_ns()
        info = dict(start_ns=start, request=sha256(request.full_url.encode()).hexdigest())
        try:
            r = self.opener.open(request, **kwargs)
        except (URLError, TimeoutError, OSError) as exc:
            code = getattr(exc, "code", None)
            info.update(
                error=type(exc).__name__,
                http=code,
                denied=code is not None and code not in (408, 429, 500, 502, 503, 504),
            )
            raise
        else:
            info.update(http=r.status)
            return r
        finally:
            with self.log.open("ab") as out:
                out.write(encode(dict(**info, end_ns=time.time_ns())))

    def download(self, url):
        for attempt in range(4):
            try:
                req = Request(
                    url,
                    headers={"Accept": "application/json", "User-Agent": "TON-ML-History-Research/1.0"},
                )
                with self.paced.open(req, timeout=22) as response:
                    require(
                        response.status == 200
                        and response.headers.get_content_type() == "application/json",
                        "Unexpected BOC response",
                    )
                    raw = response.read(MAX_BYTES + 1)
                    self.bytes += len(raw)
                    require(0 < len(raw) <= MAX_BYTES, "Native page too large")
                rows = decode(raw)["transactions"]
                require(type(rows) is list and 0 < len(rows) <= PAGE, "No verified transactions")
                return dict(
                    url=url,
                    received_at=int(time.time()),
                    bytes=len(raw),
                    sha256_response=sha256(raw).hexdigest(),
                    transactions=[{k: r[k] for k in TRACE_FIELDS} for r in rows],
                )
            except HTTPError as exc:
                if attempt == 3 or exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                time.sleep(120 if exc.code == 429 else 5 * 2**attempt)
            except (TimeoutError, URLError, OSError):
                if attempt == 3:
                    raise
                time.sleep(4 * 2**attempt)

    def part(self, account, cursor, after):
        require(
            re.fullmatch("0:26[0-9A-F]{62}", account) and type(cursor) is int and cursor > 1,
            "Unexpected BOC request",
        )
        url = f"https://tonapi.io/v2/blockchain/accounts/{account}/transactions?before_lt={cursor}&sort_order=desc&limit={PAGE}"
        key = sha256(url.encode()).hexdigest()
        path = checked(self.folder / "pages" / (key + ".json.gz"))
        if self.budget and not path.is_file():
            payload = self.download(url)
            store(path, gzip.compress(encode(payload), mtime=0))
        data = compressed(path)
        require(
            data["url"] == url
            and after <= data["received_at"] <= time.time()
            and 0 < len(data["transactions"]) <= PAGE
            and key not in self.used,
            "Wrong or repeated BOC page",
        )
        self.used[key] = digest(path)
        return data["transactions"]


def raw_chain(account, head, start, pages):
    """Descend from the independently pinned LT+hash. Never treat a short page as proof of the end."""
    import ton_dedust as dex

    before = head["head_lt"] + 1
    chain = []
    for _ in range(MAX_PAGES):
        part = pages.part(account, before, head["received_utc_ms"] // 1000)
        for record in part:
            t = dex.decode_transaction(record, account)
            require(t.lt < before and t.now <= head["shard_gen_utc"], "Invalid logical time")
            if chain:
                dex.check_link(t, chain[-1])
            else:
                require(
                    t.lt == head["head_lt"] and t.cell.hash.hex() == head["head_hash"],
                    "Different authenticated tip",
                )
            before = t.lt
            chain.append(t)
            if t.prev_trans_lt == 0:
                require(t.prev_trans_hash == bytes(32), "Invalid zero link")
                return list(reversed(chain))
            if account == FACTORY and t.now < start:
                return list(reversed(chain))
    raise ValueError("Reached maximum page depth")


def match_factory(txs, src, records):
    from ton_uranus_factory import factory_candidate

    captured = [t for t in txs if src["start"] <= t.now < src["end"]]
    require(len(records) == len(captured), "Different Factory coverage")
    launches = {}
    for t, old in zip(captured, records, strict=True):
        require(
            (t.cell.hash.hex(), t.lt, t.now) == (old["hash"], old["lt"], old["created_at"])
            and t.prev_trans_lt == old["prev_trans_lt"]
            and t.prev_trans_hash.hex() == old["prev_trans_hash"],
            "Different Factory transaction",
        )
        item = factory_candidate(t)
        if item is not None:
            a = item["destination"]
            require(
                old["status"] == "deployed"
                and old["destination"] == a
                and item["message_hash"] == old["msg_hash"]
                and item["request_sender"] == old["sender"]
                and a not in launches,
                "Deployment envelope differs",
            )
            launches[a] = item
        else:
            require(old["destination"] is None and old["status"] != "deployed", "No native deployment")
    require(len(launches) == src["deployments"], "Unexpected deployment count")
    return launches


def index_chains(root):
    import ton_ml_indexed as idx

    result = defaultdict(list)
    for k in read(root / "results.json")["inventory"]["pages"]:
        p = checked(root / "late/pages" / (k + ".json.gz"))
        for r in idx.decode(idx.unpack(p.read_bytes()))["transactions"]:
            result[r["account"]].append((idx.number(r["lt"]), idx.hexhash(r["hash"]), r["now"]))
    return {k: sorted(v) for k, v in result.items()}


def compare_market(rows, launch, events, candidate, expected):
    from ton_uranus_curve import parameters_from_activation
    from ton_uranus_factory import destination_activation
    from ton_uranus_trade import trade_from_transaction

    a = launch["account"]
    origin = destination_activation(rows[0], candidate)
    t0 = rows[0].now
    require(
        origin["activation_tx"] == launch["activation_tx"]
        and origin["message_hash"] == launch["init_message_hash"]
        and origin["factory_tx"] == launch["factory_tx"]
        and t0 == launch["activation_utc"]
        and origin["request_sender"] == launch["request_sender"]
        and origin["initial_buy_nanoton"] == launch["initial_buy_nanoton"]
        and asdict(parameters_from_activation(rows[0])) == launch["parameters"],
        "Different native launch",
    )
    boundary = t0 + SECONDS
    included = [t for t in rows if t.now < boundary]
    observed = [(t.lt, t.cell.hash.hex(), t.now) for t in included]
    flow = []
    for t in included:
        event = trade_from_transaction(t, a)
        if event is not None:
            event.pop("evidence")
            flow.append(dict(**event, age_seconds=t.now - t0))
    earlier = [{k: v for k, v in e.items() if k != "evidence"} for e in events]
    old = label(launch, earlier)
    second = label(launch, flow)
    return dict(
        account=a,
        t0=t0,
        activation=rows[0].cell.hash.hex(),
        window_last_hash=observed[-1][1],
        head=rows[-1].cell.hash.hex(),
        native_transactions=len(rows),
        index_transactions=len(expected),
        through_exit=len(observed),
        post_exit=len(rows) - len(observed),
        matching_chain=observed == expected,
        events=len(flow),
        index_events=len(earlier),
        matching_events=flow == earlier,
        matching_first_minute=[r for r in flow if r["age_seconds"] < 60]
        == [r for r in earlier if r["age_seconds"] < 60],
        matching_label=old == second,
        positive_mark=second["targets"]["win"],
        net_nanoton=second["net"],
    )


def verify_assets(name):
    folder = checked(ROOT / name)
    source = header(name)
    receipt = read(checked(folder / "audit.json"))
    require(
        receipt["source"] == source["results"] and receipt["scope"] == digest(folder / "scope.json"),
        "Changed study",
    )
    for item, sha in receipt["files"].items():
        require(
            re.fullmatch(r"(?:proofs/[0-9]{4}|pages/[0-9a-f]{64})\.json\.gz|requests\.jsonl", item)
            and digest(checked(folder / item)) == sha,
            "Different audit evidence",
        )
    return receipt


def audit(name, *, fetch=False, budget=0):
    root, folder, src, map_ = heads(name, fetch=fetch)
    pages = Pages(folder, budget if fetch else 0)
    native = raw_chain(FACTORY, map_[FACTORY], src["start"], pages)
    factory = lines(root / "factory.jsonl")
    launches = match_factory(native, src, factory)
    indexed = index_chains(root)
    tape = defaultdict(list)
    for e in lines(root / "events.jsonl"):
        tape[e["account"]].append(e)
    results = []
    for launch in lines(root / "launches.jsonl"):
        a = launch["account"]
        txs = raw_chain(a, map_[a], src["start"], pages)
        results.append(compare_market(txs, launch, tape[a], launches[a], indexed[a]))
        if fetch and len(results) % 10 == 0:
            print("Rechecked", len(results), "/", src["count"], "BOC pages", len(pages.used), flush=True)
    require(len(results) + src["unknown_outcomes"] == src["count"], "Unexplained missing row")
    digest_map = {f"pages/{k}.json.gz": v for k, v in pages.used.items()}
    for p in (folder / "proofs").glob("*.json.gz"):
        digest_map["proofs/" + p.name] = digest(checked(p))
    digest_map["requests.jsonl"] = digest(checked(pages.log))
    requests = lines(pages.log)
    reqs = {r["request"] for r in requests if r.get("http") == 200}
    require(reqs == set(pages.used), "Undocumented native BOCs")
    summary = dict(
        factory_records=len(factory),
        deployments=len(launches),
        checked=len(results),
        unresolved_input=src["unknown_inputs"],
        unresolved_outcome=src["unknown_outcomes"],
        transactions=sum(r["through_exit"] for r in results),
        events=sum(r["events"] for r in results),
        native_pages=len(pages.used),
        **{
            key: sum(r[key] for r in results)
            for key in ("matching_chain", "matching_first_minute", "matching_events", "matching_label")
        },
    )
    data = dict(
        window=name,
        source=src["results"],
        scope=digest(folder / "scope.json"),
        files=digest_map,
        summary=summary,
        results=results,
        note="Native heads and independently decoded transaction histories. Does not verify trade execution, index timeliness or wallet return.",
    )
    if fetch:
        store(folder / "audit.json", encode(data, pretty=True))
    require(data == verify_assets(name), "Different native audit")
    return data
