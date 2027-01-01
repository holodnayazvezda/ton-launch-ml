"""One causal implementation for batch training and single-contract inference."""
from __future__ import annotations

from collections import Counter
import math
from typing import NamedTuple

from .core import DUST, END, ENTRY, EXIT, OBSERVE, TON, PROJECTS, require


class Trade(NamedTuple):
    age: int
    owner: str | None
    buy: bool
    ton: int
    units: int


def check_trade(t, limit=OBSERVE):
    require(type(t.age) is int and 0 <= t.age < limit,"Event outside requested horizon")
    require(type(t.buy) is bool and type(t.ton) is int and type(t.units) is int
            and 0<t.ton<2**128 and 0<t.units<2**128,"Expected positive raw amounts and a Boolean side")
    require(t.owner is None or (isinstance(t.owner,str) and t.owner.strip()),"Invalid owner")


def weighted_price(rows):
    return sum(t.ton for t in rows)/sum(t.units for t in rows) if rows else 0.


def relative(a,b):
    # Finite, scale-free. A missing comparison also has an explicit support indicator.
    return max(-6.,min(6.,math.log(a/b))) if a>0 and b>0 else 0.


def prefix_features(project, trades):
    """Reject any future event. The caller must pass only the observed prefix."""
    require(project in PROJECTS,"Unsupported TON venue")
    buys, sells = [], []
    spend = Counter()
    revenue = Counter()
    times = Counter()
    for t in trades:
        check_trade(t)
        (buys if t.buy else sells).append(t)
        if t.owner is not None:
            (spend if t.buy else revenue)[t.owner]+=t.ton
        times[t.age]+=1
    n = len(buys)+len(sells)
    b = sum(t.ton for t in buys)
    s = sum(t.ton for t in sells)
    first = min(times,default=OBSERVE)
    last = max(times,default=-1)
    biggest = max(spend.values(),default=0)
    largest_amount=max((t.ton for t in buys),default=0)
    late=[t for t in buys if t.age>=30]
    early=[t for t in buys if t.age<30]
    late_ton=sum(t.ton for t in late)
    late_out=sum(t.ton for t in sells if t.age>=30)
    returning=spend.keys() & revenue.keys()
    early_owners = {t.owner for t in early if t.owner}
    late_owners = {t.owner for t in late if t.owner}
    first_owners = {t.owner for t in buys if t.owner and t.age==first}
    age_buy=max((t.age for t in buys),default=-1)
    first_buy=min((t.age for t in buys),default=OBSERVE)
    current=[t for t in buys if t.age==age_buy]
    initial=[t for t in buys if t.age==first_buy]
    late_price=weighted_price(late)
    early_price=weighted_price(early)
    recent_price=weighted_price(current)
    # This is the marked net flow in our slice. It is not the circulating supply or a market cap.
    net_units = sum(t.units for t in buys)-sum(t.units for t in sells)
    def in_ton(x):
        return x / TON
    x = dict(
        buy_ton=in_ton(b), sell_ton=in_ton(s), buyers=len(spend), sellers=len(revenue),
        buys=len(buys), sells=len(sells), trades=n, late_buy_ton=in_ton(late_ton),
        other_buy_ton=in_ton(b-biggest), late_sell_ton=in_ton(late_out),
        max_buyer_ton=in_ton(biggest), max_buy_ton=in_ton(largest_amount),
        mean_buy_ton=in_ton(b)/max(1,len(buys)), mean_sell_ton=in_ton(s)/max(1,len(sells)),
        net_ton=in_ton(b-s),late_net_ton=in_ton(late_ton-late_out),
        imbalance=(b-s)/max(1,b+s),late_fraction=late_ton/max(1,b),
        largest_share=biggest/max(1,b),buy_hhi=sum(v*v for v in spend.values())/max(1,b*b),
        max_seller_share=max(revenue.values(),default=0)/max(1,s),
        buyers_half2=len(late_owners),new_buyers_half2=len(late_owners-early_owners),
        repeat_share=(len(buys)-len(spend))/max(1,len(buys)),
        distinct_size_share=len({t.ton for t in buys})/max(1,len(buys)),
        dual_side=len(returning),dual_bought_fraction=sum(spend[o] for o in returning)/max(1,b),
        first_group_sold=in_ton(sum(revenue[o] for o in first_owners)),
        unknown_owners=n-sum(t.owner is not None for t in buys)-sum(t.owner is not None for t in sells),
        active_seconds=len(times),span=max(0,last-first),first_age=first,
        idle_buy_seconds=OBSERVE-1-age_buy,idle_seconds=OBSERVE-1-last,
        simultaneous_share=max(times.values(),default=0)/max(1,n),
        first_second_buy_ton=in_ton(sum(t.ton for t in initial)),
        noninitial_buy_ton=in_ton(sum(t.ton for t in buys if t.age>first_buy)),
        price_halves=relative(late_price,early_price),has_both_halves=int(bool(late and early)),
        price_last_to_first=relative(recent_price,weighted_price(initial)),
        price_sell_vs_buy=relative(weighted_price(sells),weighted_price(buys)),
        marked_flow_ton=net_units*recent_price/TON,negative_units=int(net_units<0))
    for i in range(4):
        bucket = [t for t in buys if t.age//15==i]
        x[f"buy_q{i}"]=in_ton(sum(t.ton for t in bucket))
        x[f"sell_q{i}"]=in_ton(sum(t.ton for t in sells if t.age//15==i))
        x[f"buyers_q{i}"]=len({t.owner for t in bucket if t.owner})
    for venue in PROJECTS:
        x["venue_"+venue.replace(".","_")]=int(project==venue)
    return x


# Explicit schemas, shared between training and scoring. No IDs, timestamps or labels in the fit.
FEATURES = tuple(prefix_features("uranus",[]))
VENUE = tuple(k for k in FEATURES if k.startswith("venue_"))
DYNAMIC = tuple(k for k in FEATURES if k not in VENUE)
FLOW = ("buy_ton","sell_ton","buyers","sellers","buys","sells","late_buy_ton","late_sell_ton",
        "other_buy_ton","largest_share","buyers_half2","new_buyers_half2","idle_buy_seconds")
REFERENCE = ("buy_ton","buyers","other_buy_ton","late_buy_ton")


def labels(trades):
    """A missing leg is a non-event for the joint target. Its price, return and downside stay unknown."""
    entry,exits=[],[]
    early=set()
    for t in trades:
        check_trade(t,END)
        if t.age<OBSERVE and t.buy and t.owner:
            early.add(t.owner)
        if t.ton < DUST:
            continue
        if ENTRY<=t.age<EXIT and t.buy:
            entry.append(t)
        if EXIT<=t.age<END and not t.buy:
            exits.append(t)
    state="no_buy" if not entry else ("no_sale" if not exits else "observed")
    both=state=="observed"
    a=sum(t.ton for t in entry)
    u=sum(t.units for t in entry)
    b=sum(t.ton for t in exits)
    v=sum(t.units for t in exits)
    high=set()
    excluded=early.union(t.owner for t in entry if t.owner)
    peak=0.
    hits={2:False,4:False,11:False}
    if both:
        for t in exits:
            # Python integers preserve exact price thresholds, even for large token amounts.
            num,den=t.ton*u,t.units*a
            peak=max(peak,num/den)
            if t.owner and 5*num>=6*den:
                high.add(t.owner)
            for multiple in hits:
                hits[multiple] |= num>=multiple*den
    return dict(status=state,both=int(both),rise20=int(len(high)>=2),
                strict20=int(len(high-excluded)>=2),high_sellers=len(high),
                vwap_up20=int(both and 5*b*u>=6*a*v),
                fall20=int(5*b*u<=4*a*v) if both else None,
                peak2x=int(hits[2]),peak4x=int(hits[4]),peak11x=int(hits[11]),
                peak_multiple=peak if both else None,vwap_multiple=b*u/(a*v) if both else None,
                reference_buys=len(entry),observed_sells=len(exits))


def native_state(launch, events):
    """Mark issued supply at the marginal pre-fee curve price, never at a later quoted price."""
    require(all(0<=e["age_seconds"]<OBSERVE for e in events),"Future state in native features")
    p=launch["parameters"]
    requester=launch["request_sender"]
    last=max(events,key=lambda e:e["transaction_lt"],default=None)
    supply=last["circulating_supply_raw"] if last else 0
    raised=last["raised_funds_nanoton"] if last else 0
    sells=sum(e["quote_nanoton"] for e in events if e["side"]=="sell" and e["trader"]==requester)
    others=sum(e["quote_nanoton"] for e in events if e["side"]=="buy" and e["trader"]!=requester
               and e["origin"]=="ordinary_trade")
    migrated=any(e["graduated"] for e in events)
    state=dict(curve_known=int(p is not None),base_fee_bps=p["base_fee_bps"] if p else 0,
               initial_ton=launch["initial_buy_nanoton"]/TON,raised_ton=raised/TON,
               fraction_raised=0.,fraction_sold=0.,curve_cap_ton=0.,reserve_ton=0.,
               requester_sales_ton=sells/TON,other_inflow_ton=others/TON,graduated_60s=int(migrated))
    if p:
        require(p["alpha"]>supply>=0 and raised>=0,"Invalid supply at the minute boundary")
        state.update(fraction_raised=raised/p["raising_funds"],fraction_sold=supply/p["on_sell_supply"],
                     reserve_ton=(p["beta"]+raised)/TON)
        if not migrated:
            state["curve_cap_ton"]=supply*(p["beta"]+raised)/(p["alpha"]-supply)/TON
    return state


def native_prefix(launch,events,source="native"):
    t0=launch["activation_utc"]
    trades=[Trade(e["age_seconds"],e["trader"],e["side"]=="buy",e["quote_nanoton"],e["jetton_raw"]) for e in events]
    return dict(project="uranus",jetton=launch["account"],t0=t0,source=source,
                **prefix_features("uranus",trades),**native_state(launch,events))
