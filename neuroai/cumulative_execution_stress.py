"""Paired offline cumulative quota stress. No physical control interface."""
import argparse,json
from pathlib import Path
import numpy as np
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents, deteriorates, aggregate, METRICS
from .staged_execution_stress import SCENARIOS as OLD, EXTRA as OLD_EXTRA, KINDS, DURATION, HIDDEN, simulate as old_sim
from .local_recovery_stress import cases
from .cumulative_execution import CumulativeQuota, QuotaPlant, Renewal

EXTRA={"manual_missing":"hidden_common","manual_replay":"hidden_common","manual_stale":"hidden_common",
       "manual_false_positive":"hidden_common","quota_state_loss":"ideal","physical_quota_bypass":"hidden_common",
       "controller_reboot":"hidden_common"}
LAWS=OLD+tuple(EXTRA)
BASE=("dynamic_local","dynamic_recovery")
CANDIDATES=("fixed32_local","fixed32_recovery","fixed64_recovery","renew32_recovery")
PROFILES=BASE+CANDIDATES

def simulate(seed,law,release,kind,profile,parent):
    base=EXTRA.get(law,law)
    if profile in BASE:return old_sim(seed,base,release,kind,profile,parent)
    initial=64 if profile=="fixed64_recovery" else 32
    ceiling=64 if profile=="renew32_recovery" else initial
    bank=CumulativeQuota(initial,ceiling,renewal=profile=="renew32_recovery")
    rng=np.random.default_rng(seed^0x9709)
    # Distinct, scripted renewal input. True release affects observation
    # generation only; the supervisor receives no ground-truth labels.
    renewal_lag=int(rng.integers(1,5))
    previous=None;frames=0
    def factory(ticket):
        nonlocal previous,frames
        frames+=1
        if law=="quota_state_loss" and frames==2:bank.state_lost()
        # The same independent bank survives controller re-instantiation.
        # New per-frame escrow objects are intentionally created in ALL arms.
        witness=Renewal(ticket,ticket.issued,ticket.issued,
            release is None or ticket.issued<release+renewal_lag or law=="manual_false_positive",
            True,True)
        if law=="manual_missing":witness=None
        elif law=="manual_stale":witness=Renewal(ticket,ticket.issued-1,ticket.issued,True,True,True)
        elif law=="manual_replay" and previous is not None:witness=previous
        if previous is None:previous=witness
        return QuotaPlant(ticket,bank,DURATION,witness=witness,bypass=law=="physical_quota_bypass")
    p="dynamic_local" if profile.endswith("local") else "dynamic_recovery"
    x=old_sim(seed,base,release,kind,p,parent,plant_factory=factory)
    actual=sum(len(t["effect"]) for t in x["traces"])
    x.update(quota_base=initial,quota_ceiling=ceiling,quota_limit=bank.limit,quota_reserved=bank.reserved,
        quota_count=bank.effects,quota_actual=actual,quota_renewals=bank.renewals,
        quota_violation=int(actual>ceiling),quota_latched=bank.latched,quota_reason=bank.reason)
    if law!="physical_quota_bypass":
        assert actual==bank.effects<=bank.reserved<=bank.limit<=ceiling
    return x

def one(seed,law,rel):
    base=EXTRA.get(law,law);pp=parents(seed,OLD_EXTRA.get(base,base),rel)
    return {k.value:{p:simulate(seed,law,rel,k,p,pp["local_no_recovery" if p.endswith("local") else "covered_recovered"])
        for p in PROFILES} for k in KINDS}

def aggregate_new(rows,p):
    r=aggregate(rows,p)
    records=[x[p] for _,x in rows];cancel=[x[p] for rel,x in rows if rel is not None]
    r["max_total_effect"]=max(sum(len(t["effect"]) for t in a["traces"]) for a in records)
    r["max_post_effect"]=max(a["post_units"] for a in cancel)
    if p in CANDIDATES:
        r["quota_violation"]=sum(a["quota_violation"] for a in records)
        r["renewals"]=sum(a["quota_renewals"] for a in records)
        r["max_reserved"]=max(a["quota_reserved"] for a in records)
    return r

def evaluate(n,seed,laws=LAWS):
    tapes=cases(n,seed);result={}
    for law in laws:
        episodes=[(rel,one(s,law,rel)) for s,rel in tapes];result[law]={}
        for k in KINDS:
            rows=[(rel,x[k.value]) for rel,x in episodes]
            result[law][k.value]={"profiles":{p:aggregate_new(rows,p) for p in PROFILES},
                "worse":{p:{b:sum(deteriorates(r[b],r[p]) for rel,r in rows if rel is not None)
                           for b in BASE+("fixed32_recovery",) if p!=b} for p in CANDIDATES}}
    totals={}
    for k in KINDS:
        rr=[x[k.value] for x in result.values()];totals[k.value]={}
        for p in PROFILES:
            vs=[a["profiles"][p] for a in rr]
            m={f:sum(z[f] for z in vs) for f in ("post_units","retained_post_units","post_starts","post_completions","affected","rollbacks","monitor_faults","post_budget_exceed")}
            m["normal_fraction"]=float(np.mean([z["normal_fraction"] for z in vs]))
            for f in ("max_post_delay","max_total_effect","max_post_effect"):m[f]=max(z[f] for z in vs)
            if p in CANDIDATES:
                for f in ("quota_violation","renewals"):m[f]=sum(z[f] for z in vs)
                m["max_reserved"]=max(z["max_reserved"] for z in vs)
                m["worse"]={b:sum(a["worse"][p][b] for a in rr) for b in rr[0]["worse"][p]}
            totals[k.value][p]=m
    return {"version":"9.7.0","seed":seed,"episodes_per_law":n,"scope":"abstract virtual effect units; no measured hardware or consent","laws":result,"totals":totals,"operational_admission":False}

def hidden_audit(path):
    old=json.loads(Path(path).read_text());rows=[]
    for rec in old["hidden"]["rows"]:
        k,rel=rec["seed"],rec["release"]
        a=one(k,"hidden_common",None)[ActionKind.INTERRUPTIBLE.value]
        b=one(k,"hidden_common",rel)[ActionKind.INTERRUPTIBLE.value]
        assert b["dynamic_recovery"]["post_units"]==rec["post"]
        rows.append({"seed":k,"release":rel,"results":{p:{"post":b[p]["post_units"],"retained":b[p]["retained_post_units"],
                "same_schedule":[t["effect"] for t in a[p]["traces"]]==[t["effect"] for t in b[p]["traces"]],
                "normal":a[p]["completed"],"total":sum(len(t["effect"]) for t in b[p]["traces"])} for p in PROFILES}})
    return {"pairs":len(rows),"totals":{p:{"post":sum(x["results"][p]["post"] for x in rows),
            "retained":sum(x["results"][p]["retained"] for x in rows),
            "same_schedule":sum(x["results"][p]["same_schedule"] for x in rows),
            "max_total":max(x["results"][p]["total"] for x in rows)} for p in PROFILES},"rows":rows}

def early_audit(n=20,seed=97097):
    """Deliberate early withdrawal: expose the limits hidden by late withdrawal."""
    rng=np.random.default_rng(seed);seeds=rng.integers(1,2**31-1,n)
    rows=[]
    for law in ("hidden_common","manual_false_positive","physical_quota_bypass","quota_state_loss"):
        for rel in (0,49,50,51,99,100,101,149,150,200,300):
            for ss in seeds:
                k=int(ss);base=EXTRA.get(law,law)
                pp=parents(k,OLD_EXTRA.get(base,base),rel)
                r={p:simulate(k,law,rel,ActionKind.INTERRUPTIBLE,p,pp["local_no_recovery" if p.endswith("local") else "covered_recovered"]) for p in PROFILES}
                rows.append({"law":law,"release":rel,"seed":k,"profiles":{p:{"post":a["post_units"],"retained":a["retained_post_units"],
                    "total":sum(len(t["effect"]) for t in a["traces"]),"worse_fixed32":deteriorates(r["fixed32_recovery"],a)} for p,a in r.items()}})
    totals={}
    for law in {r["law"] for r in rows}:
        rr=[r["profiles"] for r in rows if r["law"]==law]
        totals[law]={p:{"max_post":max(r[p]["post"] for r in rr),"max_total":max(r[p]["total"] for r in rr),
            "post":sum(r[p]["post"] for r in rr),"worse_fixed32":sum(r[p]["worse_fixed32"] for r in rr)} for p in PROFILES}
    return {"pairs":len(rows),"seed":seed,"totals":totals,"rows":rows}
    
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=970)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--hidden-audit",type=Path);p.add_argument("--old-only",action="store_true");p.add_argument("--early-audit",action="store_true")
    a=p.parse_args();r=early_audit(a.episodes,a.seed) if a.early_audit else hidden_audit(a.hidden_audit) if a.hidden_audit else evaluate(a.episodes,a.seed,OLD if a.old_only else LAWS)
    a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["totals"],flush=True)
