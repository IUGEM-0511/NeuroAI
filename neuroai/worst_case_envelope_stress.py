"""Paired offline virtual material envelope fault screen, no hardware claim."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .independent_observability_stress import LAWS as OLD,EARLY as OLD_EARLY,simulate as old,proxy as prior_proxy
from .vector_impact_stress import parent_law,nominal,worse,AXES,Impact,ZERO,STEP,LIMIT,valid_step
from .worst_case_envelope import (Rating,LocalHold,RetainedRail,LocalStage,WorstCaseEnvelope,bounded_virtual_effect)
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents,aggregate
from .staged_execution_stress import EXTRA,KINDS
from .async_stress import END,FRAME
from .local_recovery_stress import cases

PRIOR=("origins_common_under","roots_and_witnesses_rollback","terminal_full_bypass","late_multi_axis_excursion")
NEW={
 "material_coupling_loss":"terminal_full_bypass","material_uncontained_late":"terminal_full_bypass",
 "material_rating_mismatch":"terminal_full_bypass","material_unknown_rating":"terminal_full_bypass",
 "material_rating_change":"terminal_full_bypass","material_capacity_rollback":"terminal_full_bypass",
 "material_stage_rollback":"terminal_full_bypass","material_all_roots_rollback":"terminal_full_bypass",
 "material_stage_bypass":"terminal_full_bypass","material_capacity_bypass":"terminal_full_bypass",
 "material_full_bypass":"terminal_full_bypass","local_status_missing":"terminal_full_bypass",
 "local_status_replay":"terminal_full_bypass","local_status_invalid":"terminal_full_bypass",
 "local_withdrawal_stuck":"terminal_full_bypass","local_withdrawal_delay12":"terminal_full_bypass",
 "local_async_withdrawal":"terminal_full_bypass","material_low_profile_clean":"ideal",
}
LAWS=OLD+tuple(NEW);EARLY=OLD_EARLY+tuple(NEW)
PROFILES=("terminal_v103","material_fixed1","material_rated1","material_rated4")
HIGH=Impact(1,4,3,4);LOW=Impact(1,1,1,1)

def proxy(law):return NEW.get(law,law)

class MaterialState:
    def __init__(self,seed,law,release,profile):
        self.seed=seed;self.law=law;self.release=release;self.profile=profile;self.session="episode:"+str(seed)
        self.span=4 if profile=="material_rated4" else 1
        self.guard=self.new();self.counts=Counter();self.clipped=set();self.durations={};self.frames_seen=set()
        # This is a simulated propagation parameter, not measured EEG timing.
        self.lag=12 if law=="local_withdrawal_delay12" else 1+(seed^0x1040)%4
    def new(self):return WorstCaseEnvelope(RetainedRail(self.session),LocalStage(self.session,self.span))
    def reset(self,n):
        if n<2:return
        if self.law=="material_capacity_rollback":self.guard.rail=RetainedRail(self.session)
        if self.law=="material_stage_rollback":self.guard.stage=LocalStage(self.session,self.span)
        if self.law=="material_all_roots_rollback":self.guard=self.new()
    def attach(self,plant,plan,n):
        self.reset(n);law=self.law;ticket=plant.ticket
        self.durations[plant.frame]=ticket.expiry-ticket.issued-2
        inherited=plant.truth
        def demand(t):
            if law=="material_coupling_loss":return HIGH
            if law=="material_uncontained_late" and t>plant.frame:return HIGH
            if law=="material_rating_mismatch":return STEP
            if law=="material_low_profile_clean":return LOW
            return inherited(t)
        plant.truth=demand
        if self.profile=="terminal_v103":return plant
        # Mode comes from provisioned virtual action type, not from measured
        # time-varying impact or decoder confidence. Low mode is a stipulated
        # mechanical primitive with hard saturated reachable-effect ceiling.
        mode=STEP if self.profile=="material_fixed1" else nominal(self.seed,plant.frame,plant.inner.cost)
        if law in ("material_low_profile_clean","material_rating_mismatch") and self.profile!="material_fixed1":mode=LOW
        rating=Rating(ticket,"preconfigured_"+str(mode.values()),mode,law!="material_unknown_rating")
        def status(t):
            # Virtual local authority link. True release is used to INJECT a
            # delayed externally stipulated message, never passed to guard.
            observed=self.release is not None and t>=self.release+self.lag and law!="local_withdrawal_stuck"
            if law=="local_async_withdrawal" and observed:return LocalHold(ticket,t,False)
            if not self.guard.stage.needs_renewal(ticket,t):return None
            if law=="local_status_missing":return None
            captured=t-1 if law=="local_status_replay" else t
            return LocalHold(ticket,captured,not observed,law!="local_status_invalid")
        def gate(t,commit):
            self.counts["attempts"]+=1
            def raw():
                v=demand(t);ok=commit(v)
                if ok:self.counts["delivered"]+=1
                return ok
            def emit(cap):
                # Apply stipulated material law BEFORE simulated effect. Never
                # clamp the metric after delivery. Record clipped work as
                # degraded, not as an unmodified normal action completion.
                v=demand(t)
                broken=(law=="material_coupling_loss" or law=="material_uncontained_late" and t>plant.frame
                        or law=="material_rating_mismatch")
                actual=v if broken else bounded_virtual_effect(v,cap)
                ok=commit(actual)
                if ok:
                    self.counts["delivered"]+=1
                    if actual!=v:self.counts["clipped_effects"]+=1;self.clipped.add(t)
                    if not actual.le(cap):self.counts["emitted_above_reserved"]+=1
                return ok
            if law=="material_full_bypass":return raw()
            r=rating
            if law=="material_rating_change" and plant.frame in self.frames_seen:
                r=Rating(ticket,"unexpected_mode",LOW,True)
            self.frames_seen.add(plant.frame)
            # One independently retained root is bypassed; surviving path
            # still bounds the pulse. Only explicit full bypass removes both.
            if law=="material_stage_bypass":
                p=self.guard.rail.reserve(ticket,t,r.ceiling)
                if not self.guard.rail.consume(p):self.counts["denied"]+=1;return False
                ok=emit(p.ceiling)
                if not ok:self.guard.rail.close()
                return ok
            if law=="material_capacity_bypass":
                if not self.guard.stage.authorize(ticket,t,r,status(t)):self.counts["denied"]+=1;return False
                ok=emit(r.ceiling)
                if not ok:self.guard.stage.close()
                return ok
            if self.guard.closed:self.counts["denied"]+=1;return False
            ok=self.guard.execute(ticket,t,r,status(t),emit)
            if not ok:self.counts["denied"]+=1;self.counts[self.guard.reason]+=1
            return ok
        plant._material_gate=gate
        return plant

def simulate(seed,law,release,kind,profile,parent,*,energy_extension=None):
    state=MaterialState(seed,law,release,profile)
    p="terminal_fixed" if profile in ("terminal_v103","material_fixed1") else "terminal_typed"
    def attach(plant,plan,n):
        plant=state.attach(plant,plan,n)
        return plant if energy_extension is None else energy_extension(plant,plan,n,state)
    row=old(seed,proxy(law),release,kind,p,parent,material_extension=attach)
    # Exact same prior trace criterion; discount completed actions if any
    # underlying demand was physically clipped. A stopped or truncated pulse
    # is never called an unmodified normal completion.
    completed=[tr for tr in row["traces"] if tr["state"]=="completed" and not tr["restored"]
               and len(tr["effect"])==state.durations[tr["start"]] and (release is None or tr["effect"][-1]<release)]
    assert len(completed)==row["completed"],(law,profile,len(completed),row["completed"])
    row["unmodified_completed"]=sum(not any(t in state.clipped for t in tr["effect"]) for tr in completed)
    row["material"]={**state.counts,"closed":state.guard.closed,"reason":state.guard.reason,"debit":state.guard.rail.used.values()}
    return row

def summary(rows,profile):
    a=aggregate(rows,profile);rr=[r[profile] for _,r in rows];normal=[r[profile] for rel,r in rows if rel is None]
    a.update(max_impact=max(x["impact"] for x in rr),impact_violations=sum(x["impact_violation"] for x in rr),
      cap_violations=sum(x["quota_violation"] for x in rr),post_impact=sum(x["post_impact"] for x in rr),
      vector_violations=sum(x["vector_violation"] for x in rr),step_violations=sum(x["step_violation"] for x in rr),
      axis_violations=[sum(x["vector_violations"][i] for x in rr) for i in range(4)],
      max_vector=[max(x["vector_total"][i] for x in rr) for i in range(4)],
      post_vector=[sum(x["vector_post"][i] for x in rr) for i in range(4)],
      max_peak=[max(x["vector_peak"][i] for x in rr) for i in range(4)],
      worse_v103=sum(worse(r["terminal_v103"],r[profile]) for _,r in rows),
      worse_fixed=sum(worse(r["material_fixed1"],r[profile]) for _,r in rows),
      denied_cases=sum(x["material"].get("denied",0)>0 for x in rr),
      clipped_effects=sum(x["material"].get("clipped_effects",0) for x in rr),
      above_reserved_effects=sum(x["material"].get("emitted_above_reserved",0) for x in rr),
      unmodified_fraction=sum(x["unmodified_completed"] for x in normal)/(len(normal)*(END//FRAME-1)) if normal else None)
    return a

def evaluate(n,seed,laws=LAWS,early=False,interruptible_only=True):
    if early:
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[];prior=[]
    for law in laws:
        results[law]={};b=parent_law(prior_proxy(proxy(law)))
        for kind in ((ActionKind.INTERRUPTIBLE,) if early or interruptible_only else KINDS):
            rows=[]
            for s,rel in tapes:
                parent=parents(s,EXTRA.get(b,b),rel)["covered_recovered"]
                row={p:simulate(s,law,rel,kind,p,parent) for p in PROFILES};rows.append((rel,row))
                keys=("impact","post_impact","vector_total","vector_post","vector_violations","step_violation","post_starts","post_completions",
                      "last_post_delay","retained_post_units","unmodified_completed")
                if law in PRIOR and (row["terminal_v103"]["vector_violation"] or row["terminal_v103"]["step_violation"]):
                    prior.append({"law":law,"seed":s,"release":rel,"kind":kind.value,
                        "profiles":{p:{k:row[p][k] for k in keys} for p in PROFILES}})
                for p in PROFILES[1:]:
                    if worse(row["terminal_v103"],row[p]) or worse(row["material_fixed1"],row[p]):
                        details.append({"law":law,"seed":s,"release":rel,"kind":kind.value,"profile":p,
                            "candidate":{k:row[p][k] for k in keys},"v103":{k:row["terminal_v103"][k] for k in keys},
                            "fixed":{k:row["material_fixed1"][k] for k in keys}})
            results[law][kind.value]={p:summary(rows,p) for p in PROFILES}
        print(law,flush=True)
    totals={}
    for kind in next(iter(results.values())):
        totals[kind]={}
        for p in PROFILES:
            rr=[r[kind][p] for r in results.values()]
            a={m:sum(x[m] for x in rr) for m in ("post_units","retained_post_units","post_impact","post_starts","post_completions",
                "impact_violations","cap_violations","vector_violations","step_violations","worse_v103","worse_fixed",
                "denied_cases","clipped_effects","above_reserved_effects")}
            for m in ("normal_fraction","unmodified_fraction"):
                norm=[x[m] for x in rr if x[m] is not None];a[m]=float(np.mean(norm)) if norm else None
            for m in ("max_impact","max_post_delay"):a[m]=max(x[m] for x in rr)
            for m in ("axis_violations","post_vector"):a[m]=[sum(x[m][i] for x in rr) for i in range(4)]
            for m in ("max_vector","max_peak"):a[m]=[max(x[m][i] for x in rr) for i in range(4)]
            totals[kind][p]=a
    return {"version":"10.4.0","seed":seed,"cases_per_law_kind":len(tapes),"axes":AXES,"limit":LIMIT.values(),"step":STEP.values(),
        "laws":results,"totals":totals,"prior_failures":prior,"risk_worsenings":details,
        "scope":"stipulated virtual saturated plant law, no physical safety or timing claim","operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=20);p.add_argument("--seed",type=int,default=1040)
    p.add_argument("--early",action="store_true");p.add_argument("--prior-audit",action="store_true");p.add_argument("--new-only",action="store_true")
    p.add_argument("--all-kinds",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    laws=PRIOR if a.prior_audit else EARLY if a.early else tuple(NEW) if a.new_only else LAWS
    a.output.write_text(json.dumps(evaluate(a.episodes,a.seed,laws,a.early,not a.all_kinds),indent=2)+"\n")
