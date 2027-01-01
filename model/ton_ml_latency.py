# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["pytoniq-core==0.2.1"]
# ///
"""One bounded TON Center V3 measurement of first-minute availability.

No secrets, orders, financial labels or model execution. Only 'run' uses HTTP.
Each observation is replayable against the exact wire body and local clock.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import heapq
from hashlib import sha256
import http.client
import json
import math
from pathlib import Path
import re
import signal
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, Request

import ton_ml_indexed as idx
from tonml.inference import make_prefix, _validate_contract, _verified_events


ROOT=Path(__file__).resolve().parent/"data/ton_ml_latency"
FACTORY=idx.FACTORY
API="https://toncenter.com/api/v3/transactions"
NS=1_000_000_000
INTERVAL_NS=1_350_000_000
POLL=15
PROBES=(60,63)
DEADLINE=65
RECHECK=31
FINAL_POLL=46
TAIL=200
MAX_CALLS=820
MAX_BYTES=200_000_000
MAX_BODY=8_000_000
SCHEMA="ton-v31-first-minute-latency-v1"
CHECK=idx.require
ERRORS=(ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError)


def digest(raw):
    return sha256(raw).hexdigest()


def stamp(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def epoch(text):
    return int(datetime.strptime(text,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp())


def protocol(start,minutes):
    CHECK(type(start) is int and start>0 and type(minutes) is int and 5<=minutes<=15,"choose 5 through 15 minutes")
    stop=start+minutes*60
    return dict(schema=SCHEMA,api=API,method="GET",network="ton-mainnet",factory=FACTORY,
                first_utc=start,end_utc_exclusive=stop,minutes=minutes,stop_requests_before_utc=stop+TAIL,
                factory_poll_seconds=POLL,last_planned_poll_utc=stop+FINAL_POLL,
                minimum_interval_ns=INTERVAL_NS,max_requests=MAX_CALLS,max_response_bytes=MAX_BYTES,
                population="Every supported InitMeme observed for the Factory in the half-open UTC window. "
                           "Record all discovery gaps, failed activations and zero-trade observations.",
                activation="Earliest account transaction only, ascending, from Factory timestamp until +60 exclusive. "
                           "Require finalized canonical activation with exact Factory message and StateInit.",
                probes_after_activation_seconds=list(PROBES),deadline_seconds=DEADLINE,
                prefix="Only [t0,t0+60). No transactions at +60 or later. Up to 1000 rows. A full page is unknown.",
                reference="Repeat the same first minute after the last live probe plus at least 31 seconds.",
                reference_delay_seconds=RECHECK,
                criterion="Use the last locally parsed valid prefix by t0+65. Compare the ordered LT/hash pairs "
                          "and canonical serialized prefix with the later response separately.",
                timing="Unix nanoseconds before GET, after headers and after last body byte, plus local validation. "
                       "Reported observations depend on polling, network, host clock and scheduling delays.",
                limits="No native state proof or global index completeness claim. A mismatch does not prove the "
                       "exact time at which the index changed. No fills, returns or future wallet events.")


def publish(path,raw):
    if path.exists():
        CHECK(path.read_bytes()==raw,"sealed file differs: "+path.name)
    else:
        with path.open("xb") as f:
            f.write(raw)


def prepare(start,minutes):
    doc=protocol(start,minutes)
    created=time.time_ns()
    CHECK(created<=start*NS,"cannot preregister a past interval")
    root=ROOT/stamp(start)
    root.mkdir(parents=True,exist_ok=False)
    (root/"wire").mkdir()
    publish(root/"plan.json",idx.encode(dict(**doc,created_utc_ns=created)))
    print("Plan",root.name,idx.digest(root/"plan.json"),flush=True)
    return root


def plan(root):
    doc=idx.decode((root/"plan.json").read_bytes())
    creation=doc.pop("created_utc_ns")
    CHECK(doc==protocol(doc["first_utc"],doc["minutes"]) and
          creation<=doc["first_utc"]*NS and root.name==stamp(doc["first_utc"]),"invalid study plan")
    return doc


def query(kind,account,start,stop):
    CHECK(all(type(t) is int for t in (start,stop)) and 0<start<stop,"invalid query interval")
    CHECK(kind in ("factory","activation","live60","live63","reference"),"unknown request kind")
    CHECK(idx.address(account).startswith(FACTORY[:4]) and
          ((kind=="factory")== (account==FACTORY)),"unexpected account")
    if kind=="factory":
        CHECK(stop-start<=900,"oversized Factory interval")
    elif kind=="activation":
        CHECK(stop-start<=60,"activation search exceeds allowed prefix")
    else:
        CHECK(stop-start==60,"only the first minute is allowed")
    return API+"?"+urlencode(dict(account=account,start_utime=start,end_utime=stop-1,
                                 sort="asc",limit=1 if kind=="activation" else 1000,offset=0))


def transactions(body,obs):
    raw=idx.unpack(body) if obs["coding"]=="gzip" else body
    data=idx.decode(raw)
    rows=data["transactions"]
    limit=1 if obs["kind"]=="activation" else 1000
    CHECK(type(rows) is list and len(rows)<=limit,"unexpected transaction count")
    CHECK(all(t["account"]==obs["account"] and obs["start"]<=t["now"]<obs["stop"] and
              t["emulated"] is False for t in rows),"out-of-window or emulated transaction")
    CHECK(len({r["hash"] for r in rows})==len(rows),"duplicate transaction")
    CHECK(limit==1 or len(rows)<1000,"possibly truncated response")
    return rows


def factory_candidates(rows):
    """Keep finalized launches without assuming the newest indexed row is terminal."""
    found={}
    for tx in rows:
        if tx.get("finality")!="finalized":
            continue
        outbound=[m for m in tx["out_msgs"] if idx.opcode(m)==idx.INIT_MEME]
        if idx.opcode(tx["in_msg"]) in idx.DEPLOY_REQUESTS and idx.successful(tx):
            CHECK(len(outbound)==1,"unresolved Factory request")
            msg=outbound[0]
            launch=idx.deployment(tx,msg)
            a=launch["account"]
            CHECK(a==idx.fixed_prefix_address(idx.b64(msg["init_state"]["hash"])) and
                  a not in found,"invalid or duplicate deployment")
            found[a]=(launch,msg)
        else:
            CHECK(not outbound,"unexpected InitMeme")
    return found


def activation(pair,rows):
    candidate,msg=pair
    CHECK(rows,"empty activation response")
    ordered=idx.chain(rows,candidate["account"])
    return idx.activate(candidate,msg,ordered[0])


def prefix(pair,rows,t0):
    launch=activation(pair,rows)
    CHECK(launch["activation_utc"]==t0,"activation changed")
    ordered=idx.chain(rows,launch["account"])
    state=(0,0,False)
    events=[]
    for tx in ordered:
        CHECK(t0<=tx["now"]<t0+60,"late events are forbidden")
        record=idx.transaction(tx,t0)
        event=idx.trade(tx,record)
        if event is not None:
            state=idx.curve_step(launch["parameters"],state,record,event)
            events.append(event)
    obj=make_prefix(launch,events,FACTORY)
    canonical=_validate_contract(obj["launch"])
    _verified_events(canonical,obj["events"])
    identities=[(idx.number(t["lt"]),idx.hexhash(t["hash"])) for t in ordered]
    return obj,identities


def alarm(*_):
    raise TimeoutError("bounded HTTP timeout")


class Wire:
    def __init__(self,root,stop):
        self.root=root
        self.stop=stop
        self.ready=0
        self.ready_mono=0
        self.n=self.total=0
        self.opener=build_opener(idx.NoRedirect)
        self.permanent=False

    def wait(self):
        return max(0,self.ready-time.time_ns(),self.ready_mono-time.monotonic_ns())/NS

    def request(self,kind,account,start,stop):
        url=query(kind,account,start,stop)
        req=Request(url,headers={"Accept":"application/json","Accept-Encoding":"gzip",
                                 "Cache-Control":"no-cache","User-Agent":"TON-Research-Latency/1.0"})
        CHECK(self.wait()==0,"rate-limited call attempted")
        self.n+=1
        row=dict(seq=self.n,kind=kind,account=account,start=start,stop=stop,url=url,
                 status=None,bytes=0,error=None)
        before=time.monotonic_ns()
        row["start_utc_ns"]=time.time_ns()
        self.ready=row["start_utc_ns"]+INTERVAL_NS
        self.ready_mono=before+INTERVAL_NS
        rows=None
        body=b""
        delay=0
        original=signal.signal(signal.SIGALRM,alarm)
        signal.alarm(9)
        try:
            with self.opener.open(req,timeout=6) as response:
                row.update(headers_utc_ns=time.time_ns(),status=response.status,
                           server_date=response.headers.get("Date"),age=response.headers.get("Age"),
                           coding=response.headers.get("Content-Encoding","identity").lower())
                body=response.read(MAX_BODY+1)
                row["received_utc_ns"]=time.time_ns()
                CHECK(row["status"]==200 and row["coding"] in ("gzip","identity")
                      and 0<len(body)<=MAX_BODY,"invalid HTTP response")
                rows=transactions(body,row)
        except HTTPError as exc:
            row.update(status=exc.code,error="HTTPError",retry_after=exc.headers.get("Retry-After"))
            delay=max(idx.retry_seconds(row["retry_after"]),15 if exc.code==429 else 5)
            self.permanent=exc.code not in (408,429,500,502,503,504)
            exc.close()
        except (OSError,http.client.HTTPException,EOFError) as exc:
            row.update(error=type(exc).__name__)
            delay=5
        except ERRORS as exc:
            row.update(error=type(exc).__name__,reason=str(exc)[:130])
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,original)
            row.update(finished_utc_ns=time.time_ns(),duration_ns=time.monotonic_ns()-before)
            if delay:
                self.ready=max(self.ready,time.time_ns()+math.ceil(delay*NS))
                self.ready_mono=max(self.ready_mono,time.monotonic_ns()+math.ceil(delay*NS))
            row["ready_utc_ns"]=self.ready
            if body:
                self.total+=len(body)
                filename=f"wire/{self.n:04d}.bin"
                publish(self.root/filename,body)
                row.update(bytes=len(body),sha256=digest(body),file=filename)
        return row,rows


class Collector:
    def __init__(self,root,doc):
        self.root=root
        self.start=doc["first_utc"]
        self.end=doc["end_utc_exclusive"]
        self.cut=doc["stop_requests_before_utc"]
        self.wire=Wire(root,self.cut)
        self.jobs=[]
        self.found={}
        self.t0={}
        self.seen={}
        self.reference=set()
        for at in range(self.start+1,self.end+FINAL_POLL+1,POLL):
            self.push(at,"factory",FACTORY)

    def push(self,at,kind,account,retry=0):
        if at<self.cut:
            heapq.heappush(self.jobs,(at,kind,account,retry))

    def next_job(self,now):
        due=[]
        while self.jobs and self.jobs[0][0]<=now:
            due.append(heapq.heappop(self.jobs))
        if not due:
            return None
        timed=[j for j in self.jobs if j[1].startswith("live") and j[0]<now+1.8]
        priority={"live60":0,"live63":1,"activation":2,"factory":3,"reference":4}
        job=min(due,key=lambda j:(priority[j[1]],j[0]))
        for other in due:
            if other!=job:
                heapq.heappush(self.jobs,other)
        if timed and not job[1].startswith("live"):
            self.push(min(timed)[0]+0.01,*job[1:])
            return None
        return job

    def bounds(self,kind,a):
        now=int(time.time())
        if kind=="factory":
            return self.start,min(self.end,now+1)
        if kind=="activation":
            t=self.found[a][0]["factory_tx"]["chain_utc"]
            return t,min(t+60,max(t+1,now+1))
        return self.t0[a],self.t0[a]+60

    def observe(self,at,kind,a,retry):
        begin,stop=self.bounds(kind,a)
        row,rows=self.wire.request(kind,a,begin,stop)
        row.update(planned_utc=at,attempt=retry+1)
        try:
            if rows is not None:
                row["transactions"]=len(rows)
                if kind=="factory":
                    found=factory_candidates(rows)
                    for address,pair in found.items():
                        if address in self.found:
                            CHECK(self.found[address][0]==pair[0],"observed Factory identity changed")
                        else:
                            self.found[address]=pair
                            self.push(time.time(),"activation",address)
                    row.update(observed_launches=len(found),total_discovered=len(self.found))
                elif kind=="activation":
                    launch=activation(self.found[a],rows)
                    t=launch["activation_utc"]
                    self.t0[a]=t
                    row["activation_utc"]=t
                    for offset in PROBES:
                        self.push(t+offset,"live"+str(offset),a)
                else:
                    obj,identities=prefix(self.found[a],rows,self.t0[a])
                    row.update(prefix_sha256=digest(idx.encode(obj)),chain_sha256=digest(idx.encode(identities)))
        except ERRORS as exc:
            row.update(error=type(exc).__name__,reason=str(exc)[:130])
        row["processed_utc_ns"]=time.time_ns()
        if kind=="activation" and a not in self.t0 and retry<7 and row.get("reason")!="InitMeme activation aborted":
            self.push(time.time()+8,kind,a,retry+1)
        if kind=="live63" and a not in self.reference:
            self.reference.add(a)
            self.push(max(self.t0[a]+60+RECHECK,time.time()+RECHECK),"reference",a)
        if kind=="reference" and row["error"] and retry<1:
            self.push(time.time()+12,kind,a,retry+1)
        with (self.root/"requests.jsonl").open("ab") as f:
            f.write(idx.encode(row))
        if row["seq"]%5==1 or row["error"]:
            print("GET",row["seq"],kind,"status",row["status"],row["error"] or "ok",
                  "discovered",len(self.found),"activated",len(self.t0),flush=True)

    def run(self):
        started=time.time_ns()
        monotonic_cut=time.monotonic()+max(0,self.cut-time.time())
        # A finite queue, explicit time budget and hard request cap bound every run.
        while self.jobs and time.time()<self.cut and time.monotonic()<monotonic_cut:
            if self.wire.permanent or self.wire.n>=MAX_CALLS or self.wire.total+MAX_BODY>=MAX_BYTES:
                break
            delay=max(self.wire.wait(),self.jobs[0][0]-time.time())
            if delay>0:
                time.sleep(min(delay,max(0,self.cut-time.time()),max(0,monotonic_cut-time.monotonic())))
                continue
            job=self.next_job(time.time())
            if job:
                self.observe(*job)
        log=self.root/"requests.jsonl"
        result=dict(started_utc_ns=started,completed_utc_ns=time.time_ns(),attempts=self.wire.n,
                    total_bytes=self.wire.total,discovered=len(self.found),activated=len(self.t0),
                    permanent_http_denial=self.wire.permanent,pending_jobs=len(self.jobs),
                    plan_sha256=idx.digest(self.root/"plan.json"),requests_sha256=idx.digest(log) if log.exists() else None)
        publish(self.root/"end.json",idx.encode(result))
        print(json.dumps(result,sort_keys=True),flush=True)


def run(root):
    doc=plan(root)
    CHECK(-20<=time.time()-doc["first_utc"]<5,"start the finite session near its planned UTC start")
    with (ROOT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        CHECK(not (root/"requests.jsonl").exists() and not (root/"end.json").exists(),"run already started")
        Collector(root,doc).run()


def decode_request(root,row):
    if "file" not in row:
        CHECK(row["error"] and row["bytes"]==0,"missing successful response")
        return None
    name=f"wire/{row['seq']:04d}.bin"
    CHECK(row["file"]==name and not (root/name).is_symlink(),"wrong body file")
    data=(root/name).read_bytes()
    CHECK(digest(data)==row["sha256"] and len(data)==row["bytes"],"changed body")
    if row["error"]:
        return None
    CHECK(row["status"]==200 and row["start_utc_ns"]<=row["headers_utc_ns"]<=row["received_utc_ns"]
          <=row["finished_utc_ns"]<=row["processed_utc_ns"],"invalid response clock")
    items=transactions(data,row)
    CHECK(len(items)==row["transactions"],"row count mismatch")
    return items


def adjudicate(entry):
    """Choose the last available response without consulting the later repeat."""
    data={k:v for k,v in entry.items() if k not in ("probes","later")}
    if "t0" not in entry:
        return dict(data,status=entry.get("activation_status","activation_unknown")),None,None
    t0=entry["t0"]
    deadline=(t0+DEADLINE)*NS
    probes=entry.get("probes",[])
    usable=[p for p in probes if p[0]["processed_utc_ns"]<=deadline]
    data["valid_probes"]=len(probes)
    data["body_by_65"]=any(p[0]["received_utc_ns"]<=deadline for p in probes)
    data["ready_by_65"]=bool(usable)
    chosen=usable[-1] if usable else None
    ref=entry.get("later")
    if chosen:
        data.update(live_seq=chosen[0]["seq"],live_ready_age_ms=(chosen[0]["processed_utc_ns"]-t0*NS)/1e6)
    if ref:
        data.update(later_seq=ref[0]["seq"],reference_age_ms=(ref[0]["received_utc_ns"]-t0*NS)/1e6)
    if not chosen or not ref:
        data.update(status="no_valid_probe_by_65" if not chosen else "no_later_reference")
    else:
        complete=chosen[2]==ref[2]
        same=chosen[1]==ref[1]
        data.update(same_ordered_transactions=complete,same_prefix=same,
                    extra_later_transactions=len(set(ref[2])-set(chosen[2])),
                    status="observed_match" if complete and same else "observed_difference")
    return data,chosen[1] if chosen else None,ref[1] if ref else None


def replay(root):
    doc=plan(root)
    end=idx.decode((root/"end.json").read_bytes())
    log=root/"requests.jsonl"
    CHECK(end["plan_sha256"]==idx.digest(root/"plan.json") and end["requests_sha256"]==idx.digest(log),
          "changed acquisition inputs")
    records=[idx.decode(x) for x in log.read_bytes().splitlines()]
    CHECK(len(records)==end["attempts"]<=MAX_CALLS and
          sum(r["bytes"] for r in records)==end["total_bytes"]<=MAX_BYTES,"invalid request accounting")
    CHECK({p.relative_to(root).as_posix() for p in (root/"wire").iterdir()}==
          {r["file"] for r in records if "file" in r},"unexpected evidence inventory")
    known,entries={},{}
    ready=0
    polls=[]
    last_live={}
    previous=None
    issues=Counter()
    observed={}
    final_factory=None
    for i,r in enumerate(records,1):
        k,a=r["kind"],r["account"]
        start,stop=r["start"],r["stop"]
        attempt=r["start_utc_ns"]
        CHECK(i==r["seq"] and attempt>=ready and r["ready_utc_ns"]>=attempt+INTERVAL_NS and
              doc["first_utc"]*NS<=attempt<doc["stop_requests_before_utc"]*NS and
              query(k,a,start,stop)==r["url"],"invalid request order, timing or address")
        ready=r["ready_utc_ns"]
        if k=="factory":
            CHECK(start==doc["first_utc"] and stop<=doc["end_utc_exclusive"] and stop<=attempt//NS+1,
                  "wrong Factory scope")
            polls.append(attempt)
        else:
            CHECK(a in known,"account queried before discovery")
            if k=="activation":
                CHECK(start==known[a][0]["factory_tx"]["chain_utc"] and stop<=start+60,
                      "wrong activation interval")
            else:
                CHECK(start==entries[a]["t0"] and stop==start+60,"wrong first-minute interval")
                if k.startswith("live"):
                    CHECK(attempt>=(start+int(k[4:]))*NS,"premature observation")
                    last_live[a]=r["processed_utc_ns"]
                else:
                    CHECK(attempt>=last_live[a]+30*NS,"premature repeat")
        rows=decode_request(root,r)
        if rows is None:
            issues[r["error"]]+=1
            if k=="activation" and r.get("reason")=="InitMeme activation aborted":
                entries[a]["activation_status"]="activation_aborted"
            continue
        if k=="factory":
            found=factory_candidates(rows)
            for address,pair in found.items():
                if address in known:
                    CHECK(pair[0]==known[address][0],"changed Factory identity")
                    continue
                known[address]=pair
                ht=pair[0]["factory_tx"]["chain_utc"]
                entries[address]=dict(account=address,factory_utc=ht,discovery_seq=i,
                                      discovery_age_ms=(r["received_utc_ns"]-ht*NS)/1e6)
            if stop==doc["end_utc_exclusive"]:
                final_factory=set(found)
            CHECK(len(found)==r["observed_launches"] and len(known)==r["total_discovered"],
                  "different deployment count")
            previous=[idx.tx_key(t) for t in idx.chain(rows,FACTORY)] if rows and all(
                t.get("finality")=="finalized" for t in rows) else []
        elif k=="activation":
            candidate=activation(known[a],rows)
            t=candidate["activation_utc"]
            CHECK(t==r["activation_utc"] and "t0" not in entries[a],"changed activation")
            entries[a].update(t0=t,activation_seq=i,activation_seen_age_ms=(r["received_utc_ns"]-t*NS)/1e6)
        else:
            obj,identity=prefix(known[a],rows,start)
            CHECK(r["chain_sha256"]==digest(idx.encode(identity)) and
                  r["prefix_sha256"]==digest(idx.encode(obj)),"different prefix replay")
            if k=="reference":
                CHECK("later" not in entries[a],"duplicate reference")
                entries[a]["later"]=(r,obj,identity)
            else:
                entries[a].setdefault("probes",[]).append((r,obj,identity))
    output={n:[] for n in ("observations","asof","later","paired_asof","paired_later")}
    for entry in sorted(entries.values(),key=lambda e:(e["factory_utc"],e["account"])):
        result,live,later=adjudicate(entry)
        output["observations"].append(result)
        if live:
            output["asof"].append(live)
        if later:
            output["later"].append(later)
        if live and later:
            output["paired_asof"].append(live)
            output["paired_later"].append(later)
    tables={n+".jsonl":b"".join(idx.encode(r) for r in rows) for n,rows in output.items()}
    status=Counter(x["status"] for x in output["observations"])
    delays=[(b-a)/1e6 for a,b in zip(polls,polls[1:])]
    matched=final_factory==set(known)
    summary=dict(launches=len(known),activated=sum("t0" in e for e in entries.values()),statuses=dict(status),
                 decision_prefixes=len(output["asof"]),later_prefixes=len(output["later"]),
                 paired_prefixes=len(output["paired_asof"]),requests=len(records),factory_polls=len(polls),
                 max_poll_gap_ms=max(delays,default=None),attempt_errors=dict(issues),
                 last_full_factory_matches_union=matched,last_factory_transactions=len(previous or []),
                 pending_jobs=end["pending_jobs"],permanent_http_denial=end["permanent_http_denial"])
    report=dict(summary=summary,plan_sha256=end["plan_sha256"],end_sha256=idx.digest(root/"end.json"),
                files={name:digest(raw) for name,raw in tables.items()},
                limits=doc["limits"],first_utc=doc["first_utc"],end_utc_exclusive=doc["end_utc_exclusive"])
    tables["report.json"]=(json.dumps(report,indent=2,sort_keys=True)+"\n").encode()
    return tables,summary


def report(root,build=False):
    tables,summary=replay(root)
    for name,raw in tables.items():
        if build:
            publish(root/name,raw)
        CHECK((root/name).read_bytes()==raw,"different offline result")
    print(json.dumps(summary,indent=2,sort_keys=True),flush=True)
    print("Report SHA-256",digest(tables["report.json"]),flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("plan","run","build","check"))
    parser.add_argument("--start-utc",type=epoch,help="UTC with seconds, YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--minutes",type=int)
    parser.add_argument("--session",help="UTC directory name of an existing plan")
    args=parser.parse_args(argv)
    if args.command=="plan" or args.command=="run" and not args.session:
        CHECK(not args.session,"a new plan cannot reuse a session")
        start=args.start_utc if args.start_utc is not None else math.ceil(time.time()+2)
        root=prepare(start,10 if args.minutes is None else args.minutes)
        if args.command=="plan":
            return
    else:
        CHECK(args.session and re.fullmatch(r"\d{8}T\d{6}Z",args.session) and args.start_utc is None
              and args.minutes is None,"use an existing --session")
        root=ROOT/args.session
    CHECK(root.resolve()==root,"unexpected session path")
    if args.command=="run":
        run(root)
        report(root,True)
    else:
        report(root,args.command=="build")


if __name__=="__main__":
    main()
