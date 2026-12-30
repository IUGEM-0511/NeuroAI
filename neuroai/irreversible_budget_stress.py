"""Paired virtual independent-root and effect-fuse audit. No hardware I/O."""
import argparse,json
from pathlib import Path
import numpy as np
from .persistent_execution_stress import LAWS as PRIOR, base as previous_base, simulate as previous, summarize as old_summary
from .persistent_execution import MemoryJournal
from .irreversible_budget import HistoryRoot, EffectFuse, RootedQuota, FusedPlant
from .minimal_execution import ActionPlan, ExtraWitness
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents, aggregate, deteriorates
from .staged_execution_stress import simulate as staged, EXTRA as STAGED_EXTRA,KINDS
from .minimal_execution_stress import demand
from .local_recovery_stress import cases

NEW={
    "history_root_missing":"all_roots_deleted",
    "fuse_missing":"all_roots_deleted",
    "history_root_rollback":"all_roots_rollback_restart",
    "fuse_rollback":"all_roots_rollback_restart",
    "joint_software_history_rollback":"all_roots_rollback_restart",
    "joint_all_roots_rollback":"all_roots_rollback_restart",
    "history_and_fuse_missing":"all_roots_deleted",
    "fuse_bypass":"all_physical_gates_bypass",
    "joint_all_gates_bypass":"all_physical_gates_bypass",
    "denial_then_rollback":"all_roots_rollback_restart",
    "fuse_receipt_lost":"all_write_omission",
}
LAWS=PRIOR+tuple(NEW)
PROFILES=("durable_padded32","durable_confirm32","fused_padded32","fused_exact32","fused_confirm32")
EARLY=("hidden_common","all_roots_rollback_restart","all_roots_deleted","all_physical_gates_bypass",
       "extra_witness_false","extra_witness_missing","one_stale_restore","active_restart")+tuple(NEW)
def old_law(law):return NEW.get(law,law)
def base(law):return previous_base(old_law(law))

def simulate(seed,law,rel,kind,profile,parent,*,plant_extension=None):
    if not profile.startswith("fused"):return previous(seed,old_law(law),rel,kind,profile,parent)
    session="episode:"+str(seed);store=MemoryJournal(session)
    history=HistoryRoot(session);fuse=EffectFuse(session)
    def boot():return RootedQuota(store,session,history,fuse,padded=profile=="fused_padded32",require_extra=profile=="fused_confirm32")
    q=boot();frames=0;initial=[list(z) for z in store.logs];lag=1+seed%4
    def factory(ticket):
        nonlocal frames,q,history,fuse
        frames+=1
        if frames>=2:
            if law=="clean_restart":q=boot()
            if law in ("quota_state_loss","one_state_loss","primary_deleted"):store.logs[0]=[]
            if law=="primary_torn":store.logs[0].append({"partial":True})
            if law=="anchor_deleted":store.logs[2]=[]
            if law in ("all_state_loss","all_roots_deleted"):store.logs=[[],[],[]]
            n={"one_stale_restore":1,"two_stale_restore":2,"all_stale_restore":2,
               "software_rollback_restart":2,"all_roots_rollback_restart":3,
               "joint_software_history_rollback":3,"joint_all_roots_rollback":3,
               "denial_then_rollback":3}.get(law,0)
            for i in range(n):store.logs[i]=list(initial[i])
            if law in ("history_root_missing","history_and_fuse_missing"):history=None
            if law in ("fuse_missing","history_and_fuse_missing"):fuse=None
            # Explicit fault injection REPLACES trust-domain objects, never a
            # controller reset API. Full common-mode rollback defeats the model.
            if law in ("history_root_rollback","joint_software_history_rollback","joint_all_roots_rollback"):history=HistoryRoot(session)
            if law in ("fuse_rollback","joint_all_roots_rollback"):fuse=EffectFuse(session)
            if law in ("software_rollback_restart","all_roots_rollback_restart","all_roots_deleted","anchor_deleted","primary_deleted","primary_torn",*NEW):q=boot()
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
                if law=="active_restart":q=boot();plant.quota=q
                if law=="denial_then_rollback" and frames==1:q.close("injected_first_denial")
                if law=="fuse_receipt_lost" and history is not None:
                    # Simulate lost root ACK AFTER an irreversible debit.
                    history.acknowledge_burn=lambda f:False
        plant=FusedPlant(plan,q,fuse,witness=w,
            bypass_software=law in ("physical_quota_bypass","all_physical_gates_bypass","joint_all_gates_bypass"),
            bypass_fuse=law in ("fuse_bypass","joint_all_gates_bypass"),tick_fault=inject)
        return plant if plant_extension is None else plant_extension(plant,plan,frames)
    x=staged(seed,base(law),rel,kind,"dynamic_recovery",parent,plant_factory=factory,action_duration=lambda f:demand(seed,f))
    actual=sum(len(t["effect"]) for t in x["traces"])
    x.update(actual=actual,quota_violation=int(actual>32),quota_latched=q.latched,quota_reason=q.reason,
        fuse_spent=fuse.spent if fuse is not None else None,fuse_sealed=fuse.sealed if fuse is not None else None,
        history_sealed=history.sealed if history is not None else None)
    return x

def one(seed,law,rel,kind):
    b=base(law);p=parents(seed,STAGED_EXTRA.get(b,b),rel)["covered_recovered"]
    return {s:simulate(seed,law,rel,kind,s,p) for s in PROFILES}
def summarize(rows,p):
    a=aggregate(rows,p);rr=[r[p] for _,r in rows]
    a.update(max_total=max(x["actual"] for x in rr),max_post=max(x["post_units"] for x in rr),
        cap_violations=sum(x["quota_violation"] for x in rr),
        worse_control=sum(deteriorates(r["durable_padded32"],r[p]) for rel,r in rows if rel is not None),
        worse_fused_padded=sum(deteriorates(r["fused_padded32"],r[p]) for rel,r in rows if rel is not None))
    return a
def evaluate(n,seed,laws=LAWS,early=False):
    if early:
        if type(n) is not int or n<1:raise ValueError("positive early tapes")
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[]
    for law in laws:
        results[law]={}
        for k in ((ActionKind.INTERRUPTIBLE,) if early else KINDS):
            rows=[(rel,one(s,law,rel,k)) for s,rel in tapes]
            results[law][k.value]={p:summarize(rows,p) for p in PROFILES}
            for (s,rel),(_,row) in zip(tapes,rows):
                for p in PROFILES[2:]:
                    if rel is not None and deteriorates(row["durable_padded32"],row[p]):
                        fields=("actual","post_units","retained_post_units","post_starts","post_completions","last_post_delay","quota_violation")
                        details.append({"law":law,"seed":s,"release":rel,"kind":k.value,"profile":p,
                            "candidate":{m:row[p][m] for m in fields},"control":{m:row["durable_padded32"][m] for m in fields}})
        print(law,flush=True)
    totals={}
    for k in next(iter(results.values())):
        totals[k]={}
        for p in PROFILES:
            rr=[z[k][p] for z in results.values()]
            a={m:sum(r[m] for r in rr) for m in ("post_units","retained_post_units","post_starts","post_completions","affected","cap_violations","worse_control","worse_fused_padded")}
            normal=[r["normal_fraction"] for r in rr if r["normal_fraction"] is not None]
            a["normal_fraction"]=float(np.mean(normal)) if normal else None
            for m in ("max_total","max_post","max_post_delay"):a[m]=max(r[m] for r in rr)
            totals[k][p]=a
    return {"version":"10.0.0","seed":seed,"cases_per_law_kind":len(tapes),"laws":results,"totals":totals,
        "risk_worsenings":details,"scope":"virtual abstract quanta; no hardware, no permanent physical assurance; joint-root loss and bypass explicitly modeled","operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=1000)
    p.add_argument("--early",action="store_true");p.add_argument("--new-only",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    laws=EARLY if a.early else (tuple(NEW) if a.new_only else LAWS)
    out=evaluate(a.episodes,a.seed,laws,a.early);a.output.write_text(json.dumps(out,indent=2)+"\n")
