"""Frozen paired virtual stress for minimal action demand and ledger faults."""
import argparse,json
from pathlib import Path
import numpy as np
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents,aggregate,deteriorates
from .staged_execution_stress import simulate as staged,EXTRA as STAGED_EXTRA,KINDS,DURATION
from .cumulative_execution_stress import LAWS as PRIOR, EXTRA as PRIOR_EXTRA
from .minimal_execution import ActionPlan,MinimalQuota,MinimalPlant,Ledger,ExtraWitness
from .local_recovery_stress import cases
from .async_stress import FRAME

EXTRA={
    "one_state_loss":"hidden_common","all_state_loss":"hidden_common",
    "one_stale_restore":"hidden_common","two_stale_restore":"hidden_common","all_stale_restore":"hidden_common",
    "one_count_omission":"hidden_common","two_count_omission":"hidden_common","all_count_omission":"hidden_common",
    "wrong_plan_length":"hidden_common","unknown_action_plan":"hidden_common",
    "all_physical_gates_bypass":"hidden_common",
    "extra_witness_false":"hidden_common","extra_witness_missing":"hidden_common","extra_witness_stale":"hidden_common",
}
LAWS=PRIOR+tuple(EXTRA)
PROFILES=("padded32","exact32","twin_exact32","anchor_exact32","anchor_tiered32","anchor_confirm32")
SPECS={
    "padded32":(1,True,False),"exact32":(1,False,False),"twin_exact32":(2,False,False),
    "anchor_exact32":(3,False,False),"anchor_tiered32":(3,False,True),"anchor_confirm32":(3,False,False),
}
def demand(seed,frame):
    # Predefined heterogeneous workload: independent of labels and release.
    return (4,8,12,16)[((seed>>((frame//FRAME)%16))^(frame//FRAME))%4]

def simulate(seed,law,release,kind,profile,parent):
    base=EXTRA.get(law,PRIOR_EXTRA.get(law,law))
    copies,padded,tiered=SPECS[profile]
    q=MinimalQuota(copies,padded=padded,tiered=tiered,require_extra=profile=="anchor_confirm32")
    witness_lag=1+(seed%4)
    frames=0;violations=0
    def factory(ticket):
        nonlocal frames
        frames+=1
        # State faults on independent copies; no fault is masked by a reset API.
        # Rollback of all copies is deliberately *undetected* if same snapshot.
        if frames>=2:
            if law in ("quota_state_loss","one_state_loss"):q.books[0].lose()
            if law=="all_state_loss":
                for b in q.books:b.lose()
            n={"one_stale_restore":1,"two_stale_restore":2,"all_stale_restore":copies}.get(law,0)
            for i in range(min(n,copies)):q.books[i]=Ledger()
        units=demand(seed,ticket.frame)
        plan=ActionPlan(ticket,kind,units-1 if law=="wrong_plan_length" else units,base=="elevated_impact")
        if law=="unknown_action_plan":plan=ActionPlan(ticket,ActionKind.IRREVERSIBLE,units)
        def inject(now):
            if now==ticket.issued:
                n={"one_count_omission":1,"two_count_omission":2,"all_count_omission":copies}.get(law,0)
                q.skips=set(range(min(n,copies)))
        # Separate scripted positive observation, independent of prediction;
        # truth is used only in observation generation, not the quota gate.
        w=ExtraWitness(plan,ticket.issued,ticket.issued,
                       release is None or ticket.issued<release+witness_lag or law=="extra_witness_false",True,True)
        if law=="extra_witness_missing":w=None
        if law=="extra_witness_stale":w=ExtraWitness(plan,ticket.issued-1,ticket.issued,True,True,True)
        return MinimalPlant(plan,q,bypass=law in ("physical_quota_bypass","all_physical_gates_bypass"),tick_fault=inject,witness=w)
    x=staged(seed,base,release,kind,"dynamic_recovery",parent,plant_factory=factory,
             action_duration=lambda frame:demand(seed,frame))
    actual=sum(len(t["effect"]) for t in x["traces"])
    x.update(actual=actual,largest_ledger_count=max(b.count for b in q.books),
             quota_violation=int(actual>32),quota_latched=q.latched,quota_reason=q.reason)
    if tiered and base=="elevated_impact" and kind is ActionKind.INTERRUPTIBLE:
        x["tier_violation"]=int(actual*2>32)
    else:x["tier_violation"]=0
    return x

def one(seed,law,rel):
    base=EXTRA.get(law,PRIOR_EXTRA.get(law,law))
    p=parents(seed,STAGED_EXTRA.get(base,base),rel)["covered_recovered"]
    return {k.value:{s:simulate(seed,law,rel,k,s,p) for s in PROFILES} for k in KINDS}

def summarize(rows,p):
    a=aggregate(rows,p);rr=[r[p] for _,r in rows]
    a.update(max_total=max(x["actual"] for x in rr),max_post=max(x["post_units"] for x in rr),
             cap_violations=sum(x["quota_violation"] for x in rr),tier_violations=sum(x["tier_violation"] for x in rr),
             worse_padded=sum(deteriorates(r["padded32"],r[p]) for rel,r in rows if rel is not None),
             worse_exact=sum(deteriorates(r["exact32"],r[p]) for rel,r in rows if rel is not None))
    return a

def evaluate(n,seed,laws=LAWS):
    tapes=cases(n,seed);result={}
    for law in laws:
        episodes=[(rel,one(s,law,rel)) for s,rel in tapes]
        result[law]={k.value:{p:summarize([(rel,x[k.value]) for rel,x in episodes],p) for p in PROFILES} for k in KINDS}
    agg={}
    for k in KINDS:
        agg[k.value]={}
        for p in PROFILES:
            rr=[z[k.value][p] for z in result.values()]
            a={m:sum(r[m] for r in rr) for m in ("post_units","retained_post_units","post_starts","post_completions","affected","cap_violations","tier_violations","worse_padded","worse_exact")}
            a["normal_fraction"]=float(np.mean([r["normal_fraction"] for r in rr]))
            for m in ("max_total","max_post","max_post_delay"):a[m]=max(r[m] for r in rr)
            agg[k.value][p]=a
    return {"version":"9.8.0","seed":seed,"episodes_per_law":n,"laws":result,"totals":agg,
            "scope":"synthetic exact action demands, abstract units, not real device or consent","operational_admission":False}

def early(n,seed):
    rng=np.random.default_rng(seed);seeds=[int(s) for s in rng.integers(1,2**31-1,n)]
    laws=("hidden_common","one_stale_restore","two_stale_restore","all_stale_restore","one_count_omission","two_count_omission","all_count_omission","all_physical_gates_bypass","extra_witness_false","extra_witness_missing","extra_witness_stale")
    result={};details=[]
    for law in laws:
        rows=[]
        for rel in (0,49,50,51,99,100,101,149,150,200,300):
            for s in seeds:
                base=EXTRA.get(law,PRIOR_EXTRA.get(law,law));p=parents(s,base,rel)["covered_recovered"]
                r={q:simulate(s,law,rel,ActionKind.INTERRUPTIBLE,q,p) for q in PROFILES}
                rows.append((rel,r));details.append({"law":law,"seed":s,"release":rel,"profiles":{q:{m:a[m] for m in ("actual","post_units","retained_post_units","post_starts","post_completions","last_post_delay","quota_violation")} for q,a in r.items()}})
        result[law]={p:summarize(rows,p) for p in PROFILES}
    return {"version":"9.8.0","seed":seed,"episodes":len(details),"laws":result,"rows":details}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=980);p.add_argument("--early",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=early(a.episodes,a.seed) if a.early else evaluate(a.episodes,a.seed)
    a.output.write_text(json.dumps(r,indent=2)+"\n");print(r.get("totals",r.get("episodes")),flush=True)
