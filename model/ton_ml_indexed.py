# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""Bounded public TON Center v3 archive of Uranus v3.1 Factory deployments.

Only collect contacts the network. The response archive is a public index, not
an inclusion proof. Build and check operate fully offline from the same pages.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import gzip
from hashlib import file_digest, sha256
import http.client
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import build_opener, HTTPRedirectHandler, Request

from pytoniq_core import Cell, StateInit
from ton_uranus_curve import CurveState, storage_curve
from ton_uranus_factory import (
    FACTORY, MEME_CODE_HASH, MEME_LIBRARY_HASH, INIT_MEME, DEPLOY_REQUESTS,
    affiliate_config, fixed_prefix_address,
)
from ton_uranus_trade import (
    BUY_EVENT, SELL_EVENT, BUY_REQUEST, SELL_REQUEST, event_trade,
)
from ton_dedust import raw_address

ROOT = Path(__file__).resolve().parent / "data" / "ton_ml_indexed"
API = "https://toncenter.com/api/v3/transactions"
LIMIT = 1000
BATCH = 20
SPAN = 12 * 3600
HORIZON = 1800
BUFFER = 240
MAX_PAGES = 100
MIN_INTERVAL = 1.15
MAX_WIRE = 12_000_000
MAX_BODY = 48_000_000
MAX_ARCHIVE = 2_900_000_000  # Shared compressed pages, both periods. Leave room for metadata.
ADDRESS = re.compile(r"(?:0|-1):[0-9A-F]{64}")
NUMBER = re.compile(r"0|[1-9][0-9]*")
EVIDENCE = "toncenter_v3_index_only"


def day_utc(day):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def date_utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


@dataclass(frozen=True)
class Period:
    root: Path
    start: int
    end: int


PERIODS = {
    "aug_nov": Period(ROOT, day_utc("2026-08-01"), day_utc("2026-11-28")),
    "jun_jul": Period(ROOT / "jun_jul", day_utc("2026-06-01"), day_utc("2026-08-01")),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def encode(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def unique(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,"Duplicate field "+k)
        out[k]=v
    return out


def decode(raw):
    return json.loads(raw,object_pairs_hook=unique)


def atomic(path,raw):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(raw)
    tmp.replace(path)


def number(s):
    if type(s) is int:
        require(s>=0,"Negative integer")
        return s
    require(type(s) is str and NUMBER.fullmatch(s),"Non-canonical unsigned integer")
    return int(s)


def b64(s):
    require(type(s) is str,"Expected base64 string")
    return base64.b64decode(s,validate=True)


def hexhash(s):
    value=b64(s)
    require(len(value)==32,"Invalid hash")
    return value.hex()


def address(s):
    require(type(s) is str and ADDRESS.fullmatch(s),"Invalid raw address")
    return s


def opcode(msg):
    s=msg.get("opcode") if msg else None
    if s is None:
        return None
    require(type(s) is str and re.fullmatch("0x[0-9a-fA-F]{1,8}",s),"Malformed opcode")
    return int(s,16)


def query(period,accounts,start,stop,offset):
    require(type(offset) is int and 0<=offset<LIMIT*MAX_PAGES and offset%LIMIT==0,"Invalid page offset")
    require(1<=len(accounts)<=BATCH and len(set(accounts))==len(accounts),"Invalid account list")
    for a in accounts:
        require(address(a).startswith(FACTORY[:4]),"Outside Uranus shard prefix")
    factory=FACTORY in accounts
    require(not factory or len(accounts)==1,"Mixed Factory and Meme accounts")
    require(type(start) is int and type(stop) is int and
            period.start<=start<period.end and start<stop<=min(period.end+(0 if factory else HORIZON),
                                                              day_utc("2026-11-28")),
            "Outside authorized historical interval")
    require(factory or stop-start<=SPAN+HORIZON+BUFFER,"Oversized account window")
    args=dict(account=list(accounts),start_utime=start,end_utime=stop-1,sort="asc",limit=LIMIT,offset=offset)
    return API+"?"+urlencode(args,doseq=True)


def unpack(blob):
    with gzip.GzipFile(fileobj=BytesIO(blob)) as stream:
        raw=stream.read(MAX_BODY+1)
    require(0<len(raw)<=MAX_BODY,"Oversized or empty JSON")
    return raw


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class StopCollection(RuntimeError):
    pass


def retry_seconds(value):
    if not value:
        return 0
    if value.isdigit():
        return int(value)
    try:
        return max(0,parsedate_to_datetime(value).timestamp()-time.time())
    except (ValueError,TypeError,OverflowError):
        return 0


class Public:
    """One HTTP request at a time, retaining budget and backoff across restarts."""
    def __init__(self,root,limit=None):
        self.open=build_opener(NoRedirect).open
        self.journal=root/"requests.jsonl"
        self.ready=0.
        self.limit=limit
        self.used=0
        self.count=0
        for period in PERIODS.values():
            self.used+=sum(f.stat().st_size for f in (period.root/"pages").glob("*.json.gz"))
            log=period.root/"requests.jsonl"
            if log.is_file():
                for raw in log.read_bytes().splitlines():
                    self.ready=max(self.ready,decode(raw)["ready_at"])
        self.ready_monotonic=0.

    def fetch(self,url):
        req=Request(url,headers={"Accept":"application/json","Accept-Encoding":"gzip",
                                 "User-Agent":"TON-Forecast-Research/1.0"})
        for attempt in range(4):
            if self.limit is not None and self.count>=self.limit:
                raise StopCollection("Request limit reached. Resume with collect.")
            if self.used+MAX_WIRE>MAX_ARCHIVE:
                raise StopCollection("Compressed archive budget reached")
            remaining=max(0,self.ready-time.time(),self.ready_monotonic-time.monotonic())
            if remaining>180:
                raise StopCollection("Retry-After exceeds 180s. Resume after the recorded waiting period.")
            time.sleep(remaining)
            start=time.time()
            self.ready=start+MIN_INTERVAL
            self.ready_monotonic=time.monotonic()+MIN_INTERVAL
            self.count+=1
            row=dict(requested_at=start,url_sha256=sha256(url.encode()).hexdigest(),attempt=attempt+1)
            delay=0
            try:
                with self.open(req,timeout=50) as response:
                    row["status"]=response.status
                    require(response.status==200 and response.headers.get_content_type()=="application/json",
                            "Expected HTTP 200 application/json")
                    coding=response.headers.get("Content-Encoding","identity").lower()
                    require(coding in ("identity","gzip"),"Unknown content coding")
                    body=response.read((MAX_WIRE if coding=="gzip" else MAX_BODY)+1)
                    row["wire_bytes"]=len(body)
                    require(0<len(body)<=(MAX_WIRE if coding=="gzip" else MAX_BODY),"Oversized response")
                    raw=unpack(body) if coding=="gzip" else body
                    data=decode(raw)
                    require(isinstance(data,dict) and type(data.get("transactions")) is list,"Missing transactions")
                    packed=body if coding=="gzip" else gzip.compress(raw,compresslevel=5,mtime=0)
                    require(len(packed)<=MAX_WIRE,"Compressed response too large")
                    self.used+=len(packed)
                    row.update(body_bytes=len(raw),body_sha256=sha256(raw).hexdigest(),
                               archive_bytes=len(packed),sha256=sha256(packed).hexdigest(),
                               transactions=len(data["transactions"]))
                    return packed,raw,data
            except HTTPError as exc:
                row["status"]=exc.code
                exc.close()
                if exc.code not in (408,429,500,502,503,504):
                    raise StopCollection("Public endpoint refused HTTP "+str(exc.code)) from exc
                delay=max(retry_seconds(exc.headers.get("Retry-After")), (18 if exc.code==429 else 5)*2**attempt)
            except (URLError,TimeoutError,ConnectionError,http.client.HTTPException,EOFError) as exc:
                row["network_error"]=type(exc).__name__
                delay=5*2**attempt
            finally:
                self.ready=max(self.ready,time.time()+delay)
                row.update(finished_at=time.time(),ready_at=self.ready)
                with self.journal.open("ab") as log:
                    log.write(encode(row))
            print("Temporary read failure",row.get("status",row.get("network_error")),"backoff",delay,flush=True)
        raise StopCollection("Persistent public endpoint error. No alternative host or key will be used.")


class Pages:
    def __init__(self,period,network=None):
        self.period=period
        self.network=network
        self.records={}
        self.folder=period.root/"pages"
        require(self.folder.is_dir() and self.folder.resolve()==self.folder,"Missing page directory")
        log=period.root/"requests.jsonl"
        self.ledger={}
        if log.exists():
            for line in log.read_bytes().splitlines():
                row=decode(line)
                if "sha256" in row:
                    self.ledger[row["url_sha256"]]=row["sha256"]

    def read(self,accounts,start,stop):
        seen=set()
        records=[]
        for i in range(MAX_PAGES):
            url=query(self.period,accounts,start,stop,i*LIMIT)
            key=sha256(url.encode()).hexdigest()
            path=self.folder/(key+".json.gz")
            require(key not in self.records and not path.is_symlink(),"Duplicate or invalid query")
            fresh=not path.is_file()
            if fresh:
                require(self.network is not None,"Page absent, run collect first: "+key)
                packed,raw,data=self.network.fetch(url)
            else:
                packed=path.read_bytes()
                require(sha256(packed).hexdigest()==self.ledger.get(key),"Archived response changed: "+key)
                raw=unpack(packed)
                data=decode(raw)
            rows=data["transactions"]
            require(type(rows) is list and len(rows)<=LIMIT,"Unexpected page size")
            for tx in rows:
                require(tx["account"] in accounts and start<=tx["now"]<stop,"Wrong address or UTC range")
                require(tx["emulated"] is False and tx["finality"]=="finalized","Non-finalized transaction")
                require(tx["hash"] not in seen,"Duplicate transaction, ambiguous page boundary")
                seen.add(tx["hash"])
                records.append(tx)
            if fresh:
                atomic(path,packed)
            self.records[key]=dict(url=url,sha256=sha256(packed).hexdigest(),body_sha256=sha256(raw).hexdigest(),
                                  bytes=len(packed),body_bytes=len(raw),transactions=len(rows))
            if len(rows)<LIMIT:
                return records
        raise StopCollection("Too many pages, narrower batch required")


def successful(tx):
    d=tx["description"]
    compute=d.get("compute_ph") or {}
    action=d.get("action") or {}
    return (d["type"]=="ord" and d["aborted"] is False and d["destroyed"] is False
            and compute.get("success") is True and compute.get("exit_code")==0
            and action.get("success") is True and action.get("result_code")==0)


def tx_key(tx):
    return dict(chain_utc=number(tx["now"]),lt=number(tx["lt"]),hash=hexhash(tx["hash"]))


def chain(rows,account):
    ordered=sorted(rows,key=lambda r:number(r["lt"]))
    for tx in ordered:
        require(tx["account"]==account and tx["emulated"] is False and tx["finality"]=="finalized",
                "Foreign or unfinalized transaction")
        tx_key(tx)
    for a,b in zip(ordered,ordered[1:]):
        require(number(a["lt"])<number(b["lt"]) and a["now"]<=b["now"],
                "Account time is reversed")
        require(a["hash"]==b["prev_trans_hash"] and number(a["lt"])==number(b["prev_trans_lt"]),
                "Broken transaction predecessor for "+account)
        require(hexhash(a["account_state_after"]["hash"])==hexhash(b["account_state_before"]["hash"]),
                "Broken account-state chain for "+account)
    return ordered


def factories(pages):
    p=pages.period
    txs=chain(pages.read([FACTORY],p.start,p.end),FACTORY)
    require(txs,"Empty Factory history")
    found=[]
    for tx in txs:
        outbound=[msg for msg in tx["out_msgs"] if opcode(msg)==INIT_MEME]
        if opcode(tx["in_msg"]) in DEPLOY_REQUESTS and successful(tx):
            require(len(outbound)==1,"Successful request without one InitMeme")
            msg=outbound[0]
            account=address(msg["destination"])
            require(msg["source"]==FACTORY and account.startswith(FACTORY[:4]),"Unknown emitter")
            require(fixed_prefix_address(b64(msg["init_state"]["hash"]))==account,"Wrong StateInit address")
            found.append((account,tx,msg))
        else:
            require(not outbound,"Unrecognized Factory launch")
    require(len(found)==len({a for a,*_ in found})>0,"Duplicate or missing candidate")
    return txs,found


def batches(candidates):
    group=[]
    for row in candidates:
        if group and (len(group)>=BATCH or row[1]["now"]-group[0][1]["now"]>SPAN):
            yield group
            group=[]
        group.append(row)
    if group:
        yield group


def histories(pages,candidates):
    for group in batches(candidates):
        start=group[0][1]["now"]
        stop=min(group[-1][1]["now"]+HORIZON+BUFFER,pages.period.end+HORIZON,day_utc("2026-11-28"))
        accounts=[a for a,*_ in group]
        by_account=defaultdict(list)
        for t in pages.read(accounts,start,stop):
            by_account[t["account"]].append(t)
        for a,tx,msg in group:
            rows=sorted(by_account[a],key=lambda t:number(t["lt"]))
            yield a,tx,msg,rows,stop


def collect(period,limit):
    source=Public(period.root,limit)
    pages=Pages(period,source)
    history,found=factories(pages)
    print("Factory",len(history),"transactions,",len(found),"deployments,",
          sum(1 for _ in batches(found)),"batches",flush=True)
    total=0
    for i,(_,_,_,rows,_) in enumerate(histories(pages,found),1):
        total+=len(rows)
        if i%100==0 or i==len(found):
            print(f"{i}/{len(found)} candidates, {total} indexed transactions, "
                  f"{len(pages.records)} pages, {source.used:,} compressed bytes",flush=True)
    print("Collection complete. Run build for offline verification.",flush=True)


def checked_cell(field):
    cell=Cell.one_from_boc(b64(field["body"]))
    require(cell.hash.hex()==hexhash(field["hash"]),"BOC hash mismatch")
    return cell


def read_body(msg,op):
    body=checked_cell(msg["message_content"]).begin_parse()
    require(body.load_uint(32)==op,"Indexed opcode and payload differ")
    return body


def state_init(msg,creator=None):
    cell=checked_cell(msg["init_state"])
    init=StateInit.deserialize(cell.begin_parse())
    require(cell.hash==init.serialize().hash and init.split_depth==8 and init.special is None
            and init.library is None and init.code is not None and init.data is not None,
            "Unsupported original StateInit")
    require(init.code.type_==2 and len(init.code.bits)==264 and not init.code.refs
            and init.code.hash.hex()==MEME_CODE_HASH
            and init.code.bits.tobytes()==bytes.fromhex("02"+MEME_LIBRARY_HASH),
            "Wrong Meme code or library")
    require(fixed_prefix_address(cell.hash)==msg["destination"],"Mismatched StateInit destination")
    if creator is not None:
        config=init.data.begin_parse().load_ref().begin_parse()
        require(raw_address(config.load_address())==creator,"Factory sender and StateInit creator differ")
    params,state,initialized,migrated,fees=storage_curve(init.data)
    require(not initialized and not migrated and state==CurveState(0,0) and fees==(0,0),
            "Unexpected initial curve state")
    return asdict(params)


def deployment(tx,msg):
    im=tx["in_msg"]
    require(tx["account"]==FACTORY and successful(tx) and opcode(im) in DEPLOY_REQUESTS
            and im["destination"]==FACTORY and im["bounced"] is False,"Invalid deploy request")
    source=address(im["source"])
    require(msg["source"]==FACTORY and msg["bounced"] is False and opcode(msg)==INIT_MEME,
            "Invalid outgoing InitMeme")
    require(number(msg["created_at"])==tx["now"] and number(msg["created_lt"])>number(tx["lt"]),
            "Factory message clock mismatch")
    request=read_body(im,opcode(im))
    launch=read_body(msg,INIT_MEME)
    query_id=request.load_uint(64)
    require(query_id==launch.load_uint(64),"Factory request and InitMeme query IDs differ")
    amount=launch.load_coins()
    partner,referrer=affiliate_config(launch),affiliate_config(launch)
    require(not launch.remaining_bits and not launch.remaining_refs,"Unsupported InitMeme tail")
    return dict(account=address(msg["destination"]),factory_tx=tx_key(tx),request_sender=source,
                parameters=state_init(msg,source),initial_buy_nanoton=amount,
                query_id=query_id,partner_config=partner,referrer_config=referrer,
                deploy_opcode=im["opcode"],init_message_hash=hexhash(msg["hash"]),
                state_init_hash=hexhash(msg["init_state"]["hash"]))


def activate(candidate,msg,tx):
    if (tx["account"]==candidate["account"] and number(tx["prev_trans_lt"])==0
            and (tx.get("in_msg") or {}).get("hash")==msg["hash"] and tx["description"]["aborted"]):
        raise ValueError("InitMeme activation aborted")
    require(candidate["account"]==tx["account"] and successful(tx)
            and number(tx["prev_trans_lt"])==0 and hexhash(tx["prev_trans_hash"])=="00"*32
            and tx["orig_status"]=="nonexist" and tx["end_status"]=="active",
            "Not a canonical successful genesis")
    # TON Center omits the expanded code_hash on some historical state rows.
    # The code is still independently present in the two matching StateInit BOCs.
    code=tx["account_state_after"]["code_hash"]
    require(code is None or hexhash(code)==MEME_CODE_HASH,"Unexpected activation code")
    im=tx["in_msg"]
    require(im and im["hash"]==msg["hash"] and im["bounced"] is False
            and im["source"]==FACTORY and im["destination"]==candidate["account"]
            and opcode(im)==INIT_MEME and im["value"]==msg["value"],
            "Mismatched Factory and activation messages")
    for field in ("message_content","init_state"):
        require(checked_cell(im[field]).hash.hex()==hexhash(msg[field]["hash"]),"Activation payload differs")
    require(number(im["created_lt"])==number(msg["created_lt"])<number(tx["lt"])
            and number(im["created_at"])==number(msg["created_at"])<=tx["now"],
            "Mismatched activation clock")
    return dict(**candidate,activation_utc=tx["now"],activation_tx=tx_key(tx),covered_seconds=HORIZON,
                activation_code_crosscheck="index_missing" if code is None else "matched",
                cohort=date_utc(candidate["factory_tx"]["chain_utc"]),evidence=EVIDENCE)


def affiliate_ref(cell):
    if cell is None:
        return None
    b=cell.begin_parse()
    require(b.remaining_bits in (256,272),"Unexpected affiliate layout")
    # Some accepted requests supply only the ID. Do not invent a missing fee rate.
    config=dict(id=b.load_bytes(32).hex(),fee_bps=b.load_uint(16) if b.remaining_bits else None)
    require(not b.remaining_bits and not b.remaining_refs,"Unexpected affiliate fields")
    return config


def request_details(msg):
    """The amount and minimum are in opposite units for the two directions."""
    op=opcode(msg)
    require(op in (INIT_MEME,BUY_REQUEST,SELL_REQUEST) and msg["bounced"] is False,"Not a direct request")
    sender=address(msg["source"])
    body=read_body(msg,op)
    query_id,amount=body.load_uint(64),body.load_coins()
    if op==INIT_MEME:
        require(sender==FACTORY,"Unexpected InitMeme sender")
        minimum=0
        owner=None
        excess=None
        partner,referrer=affiliate_config(body),affiliate_config(body)
    else:
        minimum=body.load_coins()
        owner=sender if op==BUY_REQUEST else address(raw_address(body.load_address()))
        excess=raw_address(body.load_address())
        partner=affiliate_ref(body.load_maybe_ref())
        referrer=affiliate_ref(body.load_maybe_ref())
    require(not body.remaining_bits and not body.remaining_refs,"Unparsed trade request suffix")
    return dict(query_id=query_id,requested_amount=amount,min_out=minimum,request_owner=owner,
                excess_destination=excess,partner_fee_bps=partner["fee_bps"] if partner else 0,
                referrer_fee_bps=referrer["fee_bps"] if referrer else 0,
                partner_id=partner["id"] if partner else None,referrer_id=referrer["id"] if referrer else None)


OP_NAMES={
    INIT_MEME:"init", BUY_REQUEST:"buy", SELL_REQUEST:"sell",
    0xAD7269A8:"creator_claim", 0x7F4BCBF4:"static_partner_claim",
}
REQUEST_FIELDS=("query_id","requested_amount","min_out","request_owner","excess_destination",
                "partner_fee_bps","referrer_fee_bps","partner_id","referrer_id")


def tx_status(tx):
    return "success" if successful(tx) else "aborted" if tx["description"]["aborted"] else "not_successful"


def transaction(tx,start):
    """Use only the current transaction and incoming payload. No later route outcomes."""
    im=tx["in_msg"] or {}
    desc=tx["description"]
    compute=desc.get("compute_ph") or {}
    action=desc.get("action") or {}
    op=opcode(im)
    details=dict.fromkeys(REQUEST_FIELDS)
    terms="not_trade_request"
    if op in (INIT_MEME,BUY_REQUEST,SELL_REQUEST) and im["bounced"] is False:
        try:
            details=request_details(im)
            terms="decoded"
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as exc:
            # Failed requests may be malformed. They are retained, never silently
            # treated as an executed buy, or as a request for zero principal.
            terms="unparsed_"+type(exc).__name__
    if im:
        require(im["destination"]==tx["account"],"Wrong inbound message destination")
    fees=number(tx["total_fees"])
    op_name="bounce" if im.get("bounced") else OP_NAMES.get(op,"other")
    return dict(account=tx["account"],lt=number(tx["lt"]),hash=hexhash(tx["hash"]),
                prev_trans_lt=number(tx["prev_trans_lt"]),prev_trans_hash=hexhash(tx["prev_trans_hash"]),
                utime=tx["now"],age_seconds=tx["now"]-start,mc_seqno=number(tx["mc_block_seqno"]),
                trace_id=hexhash(tx["trace_id"]) if tx.get("trace_id") else None,
                in_msg_hash=hexhash(im["hash"]) if im else None,sender=im.get("source"),
                op=im.get("opcode"),operation=op_name,bounced=im.get("bounced"),terms=terms,**details,
                message_value_nanoton=number(im["value"]) if im.get("value") is not None else None,
                message_created_utc=number(im["created_at"]) if im.get("created_at") is not None else None,
                status=tx_status(tx),aborted=desc["aborted"],exit_code=compute.get("exit_code"),
                compute_success=compute.get("success"),compute_skipped=compute.get("skipped"),
                action_code=action.get("result_code"),action_success=action.get("success"),
                total_fees_nanoton=fees,
                gas_fees_nanoton=number(compute["gas_fees"]) if compute.get("gas_fees") is not None else None,
                gas_used=number(compute["gas_used"]) if compute.get("gas_used") is not None else None,
                out_messages=len(tx["out_msgs"]),
                state_before=hexhash(tx["account_state_before"]["hash"]),
                state_after=hexhash(tx["account_state_after"]["hash"]))


def trade(tx,row):
    matches=[m for m in tx["out_msgs"] if m["destination"] is None
             and opcode(m) in (BUY_EVENT,SELL_EVENT)]
    if not matches:
        return None
    require(len(matches)==1 and successful(tx) and row["terms"]=="decoded",
            "Trade lacks one supported request and event")
    msg=matches[0]
    op=opcode(tx["in_msg"])
    require(msg["source"]==tx["account"] and number(msg["created_at"])==tx["now"]
            and number(msg["created_lt"])>row["lt"],"Unexpected trade message envelope")
    body=checked_cell(msg["message_content"])
    require(body.begin_parse().load_uint(32)==opcode(msg),"Event opcode and body differ")
    event=event_trade(body)
    require(event.amount_in<=row["requested_amount"] and event.amount_out>=row["min_out"],
            "Execution outside request bounds")
    if op==INIT_MEME:
        require(event.side=="buy" and row["sender"]==FACTORY and row["prev_trans_lt"]==0,
                "Invalid initial purchase")
        origin="factory_initial_buy"
    else:
        require(op==(BUY_REQUEST if event.side=="buy" else SELL_REQUEST)
                and row["request_owner"]==event.trader,"Trade side or owner mismatch")
        origin="ordinary_trade"
    return dict(**asdict(event),project="uranus",account=tx["account"],quote_nanoton=event.quote_nanoton,
                jetton_raw=event.jetton_raw,origin=origin,query_id=row["query_id"],
                transaction_hash=row["hash"],message_hash=hexhash(msg["hash"]),
                event_utc=tx["now"],transaction_lt=row["lt"],age_seconds=row["age_seconds"],
                evidence=EVIDENCE)


def curve_step(params,state,row,event):
    """Check curve amounts from before/after. A graduating buy has a capped branch."""
    supply,raised,done=state
    require(not done,"Trade after graduation")
    j=params["alpha"]-supply
    t=params["beta"]+raised
    q=event["quote_nanoton"]
    u=event["jetton_raw"]
    require(j>0 and t>0 and q>0 and u>0,"Invalid curve inputs")
    gross=row["requested_amount"]
    if event["side"]=="buy":
        new=(supply+u,raised+q,event["graduated"])
        if not event["graduated"]:
            require(u==j*q//(t+q),"Inconsistent buy output")
        else:
            require(new[0]==params["on_sell_supply"] or new[1]==params["raising_funds"],
                    "Graduation not at a reserve threshold")
    else:
        gross=t*u//(j+u)
        require(u==row["requested_amount"] and q<=gross,"Inconsistent sale credit or output")
        new=(supply-u,raised-gross,False)
    require(new[:2]==(event["circulating_supply_raw"],event["raised_funds_nanoton"])
            and min(new[:2])>=0,"Discontinuous curve state")
    # Infer a compatible total rate for the executed amount only. A referral
    # field can be a revenue share. Do not add it to the fee paid by users.
    if not new[2]:
        lo=max(0,gross*10000//(q+1)+1-10000)
        hi=gross*10000//q-10000
        require(0<=lo<=hi,"No integer fee agrees with this event")
        row["total_fee_bps_min"],row["total_fee_bps_max"]=lo,hi
        if row["partner_fee_bps"] is not None:
            given=params["base_fee_bps"]+row["partner_fee_bps"]
            row["base_plus_partner_matches"]=lo<=given<=hi
    return new


def factory_row(tx,account=None):
    data=tx_key(tx)
    im=tx["in_msg"] or {}
    status="deployed" if account else ("failed" if opcode(im) in DEPLOY_REQUESTS else "other")
    msg_hash=None
    if account:
        msg,=(msg for msg in tx["out_msgs"] if opcode(msg)==INIT_MEME)
        require(msg["destination"]==account,"Unexpected deployment destination")
        msg_hash=hexhash(msg["hash"])
    return dict(destination=account,lt=data["lt"],hash=data["hash"],created_at=data["chain_utc"],
                prev_trans_hash=hexhash(tx["prev_trans_hash"]),prev_trans_lt=number(tx["prev_trans_lt"]),
                status=status,sender=im.get("source"),op=im.get("opcode"),transaction_status=tx_status(tx),
                msg_hash=msg_hash)


def market(account,factory,msg,rows,stop):
    candidate=deployment(factory,msg)
    require(rows,"No indexed activation")
    launch=activate(candidate,msg,rows[0])
    start=launch["activation_utc"]
    require(start+HORIZON<=stop,"Indexed window ends before horizon")
    prefix=chain([t for t in rows if t["now"]<start+HORIZON],account)
    transactions=[]
    events=[]
    state=0,0,False
    for t in prefix:
        require(start<=t["now"]<start+HORIZON,"Market time outside horizon")
        record=transaction(t,start)
        record.update(total_fee_bps_min=None,total_fee_bps_max=None,base_plus_partner_matches=None)
        event=trade(t,record)
        record["has_trade"]=event is not None
        record["trade_side"]=event["side"] if event else None
        record["trade_message_hash"]=event["message_hash"] if event else None
        transactions.append(record)
        if event:
            state=curve_step(launch["parameters"],state,record,event)
            events.append(event)
    return launch,events,transactions


TABLES=("launches","events","transactions","factory","exclusions")


class Outputs:
    """Hash the exact reproducible byte stream. Check mode never writes a second copy."""
    def __init__(self,staging=None):
        self.hashes={k:sha256() for k in TABLES}
        self.counts=Counter()
        self.handles={k:(staging/(k+".jsonl")).open("wb") for k in TABLES} if staging else {}

    def add(self,table,row):
        payload=encode(row)
        self.hashes[table].update(payload)
        self.counts[table]+=1
        if self.handles:
            self.handles[table].write(payload)

    def close(self):
        for stream in self.handles.values():
            stream.close()


def ledger(period,pages):
    log=period.root/"requests.jsonl"
    rows=[decode(line) for line in log.read_bytes().splitlines()]
    require(rows and all(a["requested_at"]+1<=b["requested_at"] for a,b in zip(rows,rows[1:])),
            "Unexpected rate in request journal")
    requested={}
    for row in rows:
        if "sha256" in row:
            requested[row["url_sha256"]]=row
    for key,entry in pages.records.items():
        row=requested[key]
        require(row["status"]==200 and row["archive_bytes"]==entry["bytes"] and
                all(row[k]==entry[k] for k in ("body_sha256","sha256","body_bytes","transactions")),
                "Request journal mismatch")
    inventory={p.name for p in (period.root/"pages").glob("*.json.gz")}
    require(inventory=={k+".json.gz" for k in pages.records},"Unexpected archived pages")
    return dict(attempts=len(rows),errors=sum("sha256" not in r for r in rows),
                first_request=rows[0]["requested_at"],last_request=rows[-1]["finished_at"],
                wire_bytes=sum(r.get("wire_bytes",0) for r in rows),
                journal_sha256=digest(log),max_requests_per_second=1)


def excluded_row(account,tx,rows,exc):
    """Report the affected market and time, including the failing transaction when available."""
    first=rows[0]["now"] if rows else None
    item=dict(account=account,factory_tx=tx_key(tx),first_observed_utc=first,
              status="failed" if str(exc)=="InitMeme activation aborted" else "unresolved",
              reason=str(exc)[:240],exception=type(exc).__name__,failure_utc=first,failure_lt=None)
    if rows:
        row=rows[0]
        compute=row["description"].get("compute_ph") or {}
        item.update(first_transaction=tx_key(row),failure_lt=number(row["lt"]),
                    first_input_hash=hexhash(row["in_msg"]["hash"]) if row.get("in_msg") else None,
                    first_aborted=row["description"]["aborted"],compute_success=compute.get("success"),
                    exit_code=compute.get("exit_code"))
    tb=exc.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_name=="market":
            t=tb.tb_frame.f_locals.get("t")
            if isinstance(t,dict):
                item.update(failure_utc=t["now"],failure_lt=number(t["lt"]))
        tb=tb.tb_next
    return item


def export(period,out):
    pages=Pages(period)
    all_factory,candidates=factories(pages)
    by_hash={t["hash"]:a for a,t,_ in candidates}
    factory_status=Counter()
    for tx in all_factory:
        result=factory_row(tx,by_hash.get(tx["hash"]))
        factory_status[result["status"]]+=1
        out.add("factory",result)
    seen=set()
    seen_events=set()
    reasons=Counter()
    activation_codes=Counter()
    actions=Counter()
    reliability=Counter()
    days=defaultdict(Counter)
    n_raw=0
    for i,(a,f,msg,rows,stop) in enumerate(histories(pages,candidates),1):
        today=days[date_utc(f["now"])]
        today["candidates"]+=1
        n_raw+=len(rows)
        try:
            launch,events,transactions=market(a,f,msg,rows,stop)
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError) as exc:
            problem=excluded_row(a,f,rows,exc)
            out.add("exclusions",problem)
            reasons[problem["reason"]]+=1
            today["exclusions"]+=1
            continue
        out.add("launches",launch)
        activation_codes[launch["activation_code_crosscheck"]]+=1
        today["launches"]+=1
        today["zero_event_launches"]+=int(not events)
        today["events"]+=len(events)
        today["transactions"]+=len(transactions)
        for t in transactions:
            require(t["hash"] not in seen,"Duplicate transaction hash")
            seen.add(t["hash"])
            out.add("transactions",t)
            actions[t["operation"]+"/"+t["status"]]+=1
            if t["has_trade"]:
                lo,hi=t["total_fee_bps_min"],t["total_fee_bps_max"]
                if lo is None:
                    reliability["graduating_buy"]+=1
                else:
                    reliability["rate_identified" if lo==hi else "rate_interval"]+=1
                    if t["base_plus_partner_matches"] is True:
                        reliability["base_plus_partner_match"]+=1
                    elif t["base_plus_partner_matches"] is False:
                        reliability["base_plus_partner_mismatch"]+=1
                    else:
                        reliability["missing_partner_rate"]+=1
        for e in events:
            require(e["transaction_hash"] in seen and e["message_hash"] not in seen_events,
                    "Unbound or duplicate event")
            seen_events.add(e["message_hash"])
            out.add("events",e)
        if i%1000==0:
            print("Checked",i,"of",len(candidates),"markets",flush=True)
    require(out.counts["launches"]+out.counts["exclusions"]==len(candidates) and out.counts["launches"]>0,
            "Incomplete market accounting")
    for ts in range(period.start,period.end,86400):
        for k in ("candidates","launches","zero_event_launches","events","transactions","exclusions"):
            days[date_utc(ts)][k]+=0
    issue_count=out.counts["exclusions"]
    return dict(version=1,provider="TON Center /api/v3/transactions",evidence=EVIDENCE,
                contract="Uranus v3.1",factory_address=FACTORY,code_hash=MEME_CODE_HASH,
                library_hash=MEME_LIBRARY_HASH,docs="https://docs.ton.org/api/v3/blockchain-data/get-transactions",
                start_utc=period.start,end_utc_exclusive=period.end,horizon_seconds=HORIZON,
                selection="All successful supported Factory requests by Factory UTC time, including zero-trade launches.",
                coverage="Indexed account history, predecessor links and StateInit validated. No inclusion or terminal-state proof.",
                clock="Age since successful activation. Use 0 <= age_seconds < cutoff for predictors.",
                complete_indexed_markets=issue_count==0,exclusion_reasons=dict(reasons),
                first_factory_transaction=tx_key(all_factory[0]),last_factory_transaction=tx_key(all_factory[-1]),
                candidates=len(candidates),factory_status=dict(factory_status),activation_code_crosscheck=dict(activation_codes),
                fee_checks=dict(reliability),operations=dict(actions),days=dict(days),
                n_indexed_meme_rows_before_window_filter=n_raw,
                counts={k:out.counts[k] for k in TABLES},**{k:out.counts[k] for k in TABLES},
                files={k+".jsonl":h.hexdigest() for k,h in out.hashes.items()},
                network=ledger(period,pages),pages=pages.records,
                archive_bytes=sum(row["bytes"] for row in pages.records.values()))


def verify_or_build(period,build=False):
    root=period.root
    manifest_path=root/"manifest.json"
    previous=decode(manifest_path.read_bytes()) if manifest_path.exists() else None
    if not build:
        require(previous is not None,"Use build first")
        for table in TABLES:
            name=table+".jsonl"
            require(digest(root/name)==previous["files"][name],"Changed table "+name)
    if previous:
        for key,row in previous["pages"].items():
            require(re.fullmatch("[0-9a-f]{64}",key) and
                    digest(root/"pages"/(key+".json.gz"))==row["sha256"],"Changed archived page")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        stage=Path(folder)
        writer=Outputs(stage if build else None)
        try:
            result=export(period,writer)
        finally:
            writer.close()
        payload=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
        if build:
            for name,h in result["files"].items():
                require(digest(stage/name)==h,"Staged file hash differs")
            for name in result["files"]:
                (stage/name).replace(root/name)
            atomic(manifest_path,payload)
        else:
            require(manifest_path.read_bytes()==payload,"Offline export differs from stored manifest")
    print("Verified",result["counts"],"compressed bytes",result["archive_bytes"],
          "exclusions",result["exclusion_reasons"],flush=True)
    print("manifest.json",digest(manifest_path),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("collect","build","check"),default="check",nargs="?")
    parser.add_argument("--period",choices=PERIODS,default="aug_nov")
    parser.add_argument("--limit",type=int,help="stop after N new HTTP requests, including attempts")
    args=parser.parse_args()
    if args.limit is not None and (args.command!="collect" or args.limit<1):
        parser.error("--limit requires collect and a positive integer")
    p=PERIODS[args.period]
    require(ROOT.resolve()==ROOT and p.root.resolve()==p.root,"Invalid data root")
    if args.command=="collect":
        (p.root/"pages").mkdir(parents=True,exist_ok=True)
    require(p.root.is_dir(),"No archive, run collect first")
    # Only network traffic shares a lock across the two periods. An offline
    # export for one period can run while collection continues for the other.
    with (p.root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=="collect":
            with (ROOT/".network.lock").open("a") as network:
                fcntl.flock(network,fcntl.LOCK_EX|fcntl.LOCK_NB)
                try:
                    collect(p,args.limit)
                except StopCollection as exc:
                    parser.exit(2,str(exc)+"\n")
        else:
            verify_or_build(p,args.command=="build")


if __name__=="__main__":
    main()
