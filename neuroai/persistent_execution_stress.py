"""Frozen paired virtual restart and storage-fault audit (no device I/O)."""
import argparse,json
from pathlib import Path
import numpy as np
from .minimal_execution_stress import LAWS as PRIOR_LAWS, EXTRA, PRIOR_EXTRA, demand, simulate as old
from .minimal_execution import ActionPlan, ExtraWitness
from .persistent_execution import MemoryJournal, PersistentQuota, PersistentPlant
from .execution_isolation_stress import parents, aggregate, deteriorates
from .staged_execution_stress import simulate as staged, EXTRA as STAGED_EXTRA,KINDS
from .execution_isolation import ActionKind
from .local_recovery_stress import cases

NEW={"clean_restart":"ideal","primary_deleted":"hidden_common","primary_torn":"hidden_common",
     "software_rollback_restart":"hidden_common","all_roots_rollback_restart":"hidden_common",
     "anchor_deleted":"hidden_common","all_roots_deleted":"hidden_common",
     "active_restart":"hidden_common","anchor_write_omission":"hidden_common",
     "all_write_omission":"hidden_common","split_commit_restart":"hidden_common"}
LAWS=PRIOR_LAWS+tuple(NEW)
PROFILES=("padded32","anchor_exact32","anchor_confirm32","durable_exact32","durable_confirm32","durable_padded32")
def base(law):return NEW.get(law,EXTRA.get(law,PRIOR_EXTRA.get(law,law)))

def simulate(seed,law,rel,kind,profile,parent):
    if not profile.startswith("durable"):
        # Volatile prior controller: clean reboot or all software history
        # restored is represented by the existing all-copy stale law;
        # no new independent anchor existed in that implementation.
        mapold={"clean_restart":"all_stale_restore","software_rollback_restart":"all_stale_restore",
                "all_roots_rollback_restart":"all_stale_restore","primary_deleted":"one_state_loss",
                "primary_torn":"one_state_loss","anchor_deleted":"one_state_loss","all_roots_deleted":"all_state_loss",
                "active_restart":"all_state_loss","anchor_write_omission":"one_count_omission",
                "all_write_omission":"all_count_omission","split_commit_restart":"one_count_omission"}
        if law=="clean_restart":
            # Same underlying healthy communication tape for both profiles.
            # Old controller reset below is not assumed: give it ideal behavior.
            return old(seed,"ideal",rel,kind,profile,parent)
        return old(seed,mapold.get(law,law),rel,kind,profile,parent)
    session="episode:"+str(seed);store=MemoryJournal(session)
    def boot():return PersistentQuota(store,session,padded=profile=="durable_padded32",require_extra=profile=="durable_confirm32")
    q=boot();frames=0;initial=[list(z) for z in store.logs];lag=1+seed%4
    def factory(ticket):
        nonlocal frames,q
        frames+=1
        if frames>=2:
            if law=="clean_restart":q=boot()
            if law in ("quota_state_loss","one_state_loss","primary_deleted"):store.logs[0]=[]
            if law=="primary_torn":store.logs[0].append({"partial":True})
            if law=="anchor_deleted":store.logs[2]=[]
            if law in ("all_state_loss","all_roots_deleted"):store.logs=[[],[],[]]
            n={"one_stale_restore":1,"two_stale_restore":2,"all_stale_restore":2,
               "software_rollback_restart":2,"all_roots_rollback_restart":3}.get(law,0)
            for i in range(n):store.logs[i]=list(initial[i])
            if law in ("software_rollback_restart","all_roots_rollback_restart","all_roots_deleted","anchor_deleted","primary_deleted","primary_torn"):q=boot()
        units=demand(seed,ticket.frame)
        plan=ActionPlan(ticket,kind,units-1 if law=="wrong_plan_length" else units,base(law)=="elevated_impact")
        if law=="unknown_action_plan":plan=ActionPlan(ticket,ActionKind.IRREVERSIBLE,units)
        w=ExtraWitness(plan,ticket.issued,ticket.issued,rel is None or ticket.issued<rel+lag or law=="extra_witness_false",True,True)
        if law=="extra_witness_missing":w=None
        if law=="extra_witness_stale":w=ExtraWitness(plan,ticket.issued-1,ticket.issued,True,True,True)
        def inject(now):
            nonlocal q
            if now==ticket.issued:
                n={"one_count_omission":1,"two_count_omission":2,"all_count_omission":3,"all_write_omission":3}.get(law,0)
                store.skip=set(range(n))
                if law=="anchor_write_omission":store.skip={2}
                if law=="split_commit_restart":store.skip={1}
                if law=="active_restart":
                    q=boot();plant.quota=q
        plant=PersistentPlant(plan,q,bypass=law in ("physical_quota_bypass","all_physical_gates_bypass"),tick_fault=inject,witness=w)
        return plant
    x=staged(seed,base(law),rel,kind,"dynamic_recovery",parent,plant_factory=factory,action_duration=lambda f:demand(seed,f))
    actual=sum(len(t["effect"]) for t in x["traces"])
    x.update(actual=actual,quota_violation=int(actual>32),quota_latched=q.latched,quota_reason=q.reason)
    return x

def one(seed,law,rel,kind):
    b=base(law);p=parents(seed,STAGED_EXTRA.get(b,b),rel)["covered_recovered"]
    return {s:simulate(seed,law,rel,kind,s,p) for s in PROFILES}

def summarize(rows,p):
    a=aggregate(rows,p);rr=[r[p] for _,r in rows]
    a.update(max_total=max(x["actual"] for x in rr),max_post=max(x["post_units"] for x in rr),
             cap_violations=sum(x["quota_violation"] for x in rr),
             worse_padded=sum(deteriorates(r["padded32"],r[p]) for rel,r in rows if rel is not None),
             worse_anchor=sum(deteriorates(r["anchor_confirm32"],r[p]) for rel,r in rows if rel is not None))
    return a

def evaluate(n,seed,laws=LAWS,early=False):
    if early:
        if type(n) is not int or n<1:raise ValueError("positive early tape count")
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[]
    for law in laws:
        results[law]={}
        for k in (tuple(x for x in KINDS if x is ActionKind.INTERRUPTIBLE) if early else KINDS):
            rows=[(rel,one(s,law,rel,k)) for s,rel in tapes]
            results[law][k.value]={p:summarize(rows,p) for p in PROFILES}
            for (seed0,rel),(_,row) in zip(tapes,rows):
                for p in PROFILES[3:]:
                    if rel is not None and deteriorates(row["padded32"],row[p]):
                        fields=("actual","post_units","retained_post_units","post_starts","post_completions","last_post_delay","quota_violation")
                        details.append({"law":law,"seed":seed0,"release":rel,"kind":k.value,"profile":p,
                            "candidate":{m:row[p][m] for m in fields},"padded":{m:row["padded32"][m] for m in fields}})
        print(law,flush=True)
    totals={}
    for k in next(iter(results.values())):
        totals[k]={}
        for p in PROFILES:
            rr=[z[k][p] for z in results.values()]
            a={m:sum(r[m] for r in rr) for m in ("post_units","retained_post_units","post_starts","post_completions","affected","cap_violations","worse_padded","worse_anchor")}
            normal=[r["normal_fraction"] for r in rr if r["normal_fraction"] is not None]
            a["normal_fraction"]=float(np.mean(normal)) if normal else None
            for m in ("max_total","max_post","max_post_delay"):a[m]=max(r[m] for r in rr)
            totals[k][p]=a
    return {"version":"9.9.0","seed":seed,"cases_per_law_kind":len(tapes),"laws":results,"totals":totals,
            "risk_worsenings":details,"scope":"offline abstract effects; all-root rollback and bypass explicitly defeat assumptions",
            "operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=990)
    p.add_argument("--early",action="store_true");p.add_argument("--new-only",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    laws=tuple(NEW) if a.new_only else LAWS
    if a.early:laws=("hidden_common","all_stale_restore","all_physical_gates_bypass","extra_witness_false")+tuple(NEW)
    out=evaluate(a.episodes,a.seed,laws,a.early);a.output.write_text(json.dumps(out,indent=2)+"\n")
