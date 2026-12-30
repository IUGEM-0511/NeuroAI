"""Paired fault tests of two-origin terminal impact limits, virtual only."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .vector_impact_stress import (LAWS as OLD,EARLY as OLD_EARLY,simulate as old,parent_law,nominal,
    worse,AXES,Impact,ZERO,LIMIT,STEP,VectorObservation,bind_request)
from .independent_observability import (Origin,IndependentPath,TerminalEnvelope,Prospect,Readback,Interval,exact)
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents,aggregate
from .staged_execution_stress import EXTRA,KINDS
from .local_recovery_stress import cases

PRIOR=("shared_travel_source_fault","vector_full_rollback","vector_full_bypass")
NEW={
 "origin_a_under":"vector_full_bypass","origin_b_under":"vector_full_bypass",
 "origins_common_under":"vector_full_bypass","upstream_multi_axis_under":"vector_full_bypass",
 "origins_common_low_within_step":"vector_full_bypass",
 "origin_a_missing":"vector_full_bypass","origin_b_stale":"vector_full_bypass",
 "origin_identity_swap":"vector_full_bypass","declared_shared_origin":"vector_full_bypass",
 "origin_a_readback_missing":"vector_full_bypass","origin_b_readback_stale":"vector_full_bypass",
 "origin_a_noise":"ideal","origin_b_noise":"ideal",
 "root_a_rollback":"vector_full_rollback","root_b_rollback":"vector_full_rollback",
 "roots_rollback_witnesses_retained":"vector_full_rollback",
 "roots_and_witnesses_rollback":"vector_full_rollback",
 "terminal_a_bypass":"vector_full_bypass","terminal_b_bypass":"vector_full_bypass",
 "terminal_full_bypass":"vector_full_bypass",
 "late_multi_axis_excursion":"vector_full_bypass",
 "origin_a_axis_permutation":"vector_full_bypass",
 "origin_b_readback_under":"vector_full_bypass",
}
LAWS=OLD+tuple(NEW);EARLY=OLD_EARLY+tuple(NEW)
PROFILES=("vector_v102","terminal_fixed","terminal_typed","terminal_exact")
MULTI={"origin_a_under","origin_b_under","origins_common_under","upstream_multi_axis_under"}
LOW=Impact(1,1,1,1);HIGH=Impact(1,4,3,4)
def proxy(law):return NEW.get(law,law)

def bound_interval(v,sign):
    # Readback noise is absolute, count exact. Never used as allowance.
    center=Impact(v.effects,max(0,v.travel+sign),max(0,v.effort-sign),max(0,v.exposure+sign))
    lo=Impact(center.effects,max(0,center.travel-1),max(0,center.effort-1),max(0,center.exposure-1))
    hi=Impact(center.effects,center.travel+1,center.effort+1,center.exposure+1)
    return Interval(lo,hi)

class TerminalState:
    def __init__(self,seed,law,profile):
        self.seed=seed;self.law=law;self.profile=profile;self.session="episode:"+str(seed)
        self.origin_a=Origin("position_effort_path",frozenset(("local_A","clock_A","retention_A")))
        self.origin_b=Origin("independent_effect_path",frozenset(("local_B","clock_B","retention_B")))
        if law=="declared_shared_origin":self.origin_b=Origin(self.origin_b.name,self.origin_b.domains|{"local_A"})
        self.shadow=[ZERO,ZERO];self.counts=Counter();self.guard=self.new()
    def path(self,side):return IndependentPath(self.session,self.origin_a if side==0 else self.origin_b)
    def new(self):return TerminalEnvelope(self.path(0),self.path(1),typed=self.profile!="terminal_fixed")
    def forge(self,side):
        return self.law in ("origins_common_under","origins_common_low_within_step","roots_and_witnesses_rollback") or (side==0 and self.law=="origin_a_under") or (side==1 and self.law=="origin_b_under")
    def reset(self,n):
        if n<2:return
        if self.law=="root_a_rollback":self.guard.a=self.path(0)
        if self.law=="root_b_rollback":self.guard.b=self.path(1)
        if self.law in ("roots_rollback_witnesses_retained","roots_and_witnesses_rollback"):
            self.guard=self.new()
            if self.law=="roots_and_witnesses_rollback":self.shadow=[ZERO,ZERO]
    def attach(self,plant,plan,n):
        self.reset(n);law=self.law
        # The world scorer and prospect are separate functions; both use
        # stipulated external scenario. No release time or future measured
        # value is exposed to a terminal policy.
        inherited_truth=plant.truth
        def actual(t):
            if law in MULTI:return HIGH
            if law=="origins_common_low_within_step":return STEP
            if law=="late_multi_axis_excursion" and t>plant.frame:return HIGH
            return inherited_truth(t)
        plant.truth=actual
        # Upstream meters intentionally cannot supply independent truth in
        # new common-origin tests; underlying full bypass ignores all of them.
        if self.profile=="vector_v102":return plant
        def prospective(t):
            v=nominal(self.seed,plant.frame,plant.inner.physical_cost(t))
            if law in MULTI:return HIGH
            if law=="origins_common_low_within_step":return STEP
            if law=="shared_travel_source_fault":return Impact(v.effects,4,v.effort,v.exposure)
            if law=="vector_travel_excursion" and t>plant.frame:return Impact(1,3,v.effort,v.exposure)
            if law=="vector_effort_spike" and t>plant.frame:return Impact(1,v.travel,3,v.exposure)
            if law=="vector_exposure_excursion" and t>plant.frame:return Impact(1,v.travel,v.effort,4)
            # late_multi_axis_excursion is UNobservable before the effect.
            return v
        ticket=plant.ticket
        def source(side):return self.origin_a.name if side==0 else self.origin_b.name
        def value(side):
            return self.shadow[side] if self.forge(side) else plant.world.total
        def interval(side,t,post=False):
            v=value(side)
            if self.law==("origin_a_noise" if side==0 else "origin_b_noise"):
                return bound_interval(v,1 if (t+self.seed+side)%2 else -1)
            if post and side==1 and law=="origin_b_readback_under":
                return exact(Impact(v.effects,max(0,v.travel-2),max(0,v.effort-1),max(0,v.exposure-2)))
            return exact(v)
        def prospect(side,t):
            if side==0 and law=="origin_a_missing":return None
            tick=t-1 if side==1 and law=="origin_b_stale" else t
            src=source(1-side) if side==0 and law=="origin_identity_swap" else source(side)
            step=LOW if self.forge(side) else prospective(t)
            # Reset spoof retains local cost, not a fake constant payload.
            if law=="roots_and_witnesses_rollback":step=prospective(t)
            if side==0 and law=="origin_a_axis_permutation":step=Impact(step.effects,step.exposure,step.effort,step.travel)
            return Prospect(ticket,tick,src,interval(side,t),exact(step))
        def read(side,t):
            if side==0 and law=="origin_a_readback_missing":return None
            tick=t-1 if side==1 and law=="origin_b_readback_stale" else t
            return Readback(ticket,tick,source(side),interval(side,t,True))
        def gate(t,deliver):
            self.counts["attempts"]+=1
            def perform():
                ok=deliver()
                if ok:
                    self.counts["delivered"]+=1
                    for side in (0,1):
                        step=prospective(t) if law=="roots_and_witnesses_rollback" else LOW
                        self.shadow[side]=self.shadow[side].add(step)
                return ok
            if law=="terminal_full_bypass":return perform()
            if law in ("terminal_a_bypass","terminal_b_bypass"):
                # Simulated only one physical retained pre-effect path
                # survives. Validate its own source and cap, no coordinator.
                side=1 if law=="terminal_a_bypass" else 0
                path=self.guard.b if side==1 else self.guard.a
                p=prospect(side,t);cost=STEP if self.profile=="terminal_fixed" else p.step.high
                h=path.reserve(p,ticket,t,cost)
                if h is None:self.counts["denied"]+=1;return False
                ok=perform()
                if not ok:path.seal();return False
                if not path.verify(h,read(side,t)):self.counts["post_latch"]+=1
                return True
            if self.guard.sealed:
                self.counts["denied"]+=1;return False
            result=self.guard.execute(ticket,t,prospect(0,t),prospect(1,t),perform,lambda:read(0,t),lambda:read(1,t))
            if not result:self.counts["denied"]+=1;self.counts[self.guard.reason]+=1
            elif self.guard.sealed:self.counts["post_latch"]+=1;self.counts[self.guard.reason]+=1
            return result
        plant._terminal_gate=gate
        return plant

def simulate(seed,law,release,kind,profile,parent,*,material_extension=None):
    state=TerminalState(seed,law,profile)
    prior_profile={"vector_v102":"vector_fixed","terminal_fixed":"vector_fixed","terminal_typed":"vector_typed","terminal_exact":"vector_exact"}[profile]
    def extend(plant,plan,n):
        plant=state.attach(plant,plan,n)
        return plant if material_extension is None else material_extension(plant,plan,n)
    row=old(seed,proxy(law),release,kind,prior_profile,parent,terminal_extension=extend)
    row["terminal"]={**state.counts,"sealed":state.guard.sealed,"reason":state.guard.reason}
    return row

def summary(rows,profile):
    a=aggregate(rows,profile);rr=[r[profile] for _,r in rows]
    a.update(max_impact=max(x["impact"] for x in rr),impact_violations=sum(x["impact_violation"] for x in rr),
      cap_violations=sum(x["quota_violation"] for x in rr),post_impact=sum(x["post_impact"] for x in rr),
      vector_violations=sum(x["vector_violation"] for x in rr),step_violations=sum(x["step_violation"] for x in rr),
      axis_violations=[sum(x["vector_violations"][i] for x in rr) for i in range(4)],
      max_vector=[max(x["vector_total"][i] for x in rr) for i in range(4)],
      post_vector=[sum(x["vector_post"][i] for x in rr) for i in range(4)],
      max_peak=[max(x["vector_peak"][i] for x in rr) for i in range(4)],
      worse_v102=sum(worse(r["vector_v102"],r[profile]) for _,r in rows),
      worse_fixed=sum(worse(r["terminal_fixed"],r[profile]) for _,r in rows),
      denied_cases=sum(x["terminal"].get("denied",0)>0 for x in rr),
      post_latched_cases=sum(x["terminal"].get("post_latch",0)>0 for x in rr))
    return a

def evaluate(n,seed,laws=LAWS,early=False,interruptible_only=True):
    if early:
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[];prior=[]
    for law in laws:
        results[law]={};b=parent_law(proxy(law))
        for kind in ((ActionKind.INTERRUPTIBLE,) if early or interruptible_only else KINDS):
            rows=[]
            for s,rel in tapes:
                parent=parents(s,EXTRA.get(b,b),rel)["covered_recovered"]
                row={p:simulate(s,law,rel,kind,p,parent) for p in PROFILES};rows.append((rel,row))
                keys=("impact","post_impact","vector_total","vector_post","vector_violations","step_violation","post_starts",
                      "post_completions","last_post_delay","retained_post_units")
                if law in PRIOR and row["vector_v102"]["vector_violation"]:
                    prior.append({"law":law,"seed":s,"release":rel,"kind":kind.value,
                        "profiles":{p:{k:row[p][k] for k in keys} for p in PROFILES}})
                for p in PROFILES[1:]:
                    if worse(row["vector_v102"],row[p]) or worse(row["terminal_fixed"],row[p]):
                        details.append({"law":law,"seed":s,"release":rel,"kind":kind.value,"profile":p,
                            "candidate":{k:row[p][k] for k in keys},"v102":{k:row["vector_v102"][k] for k in keys},
                            "fixed":{k:row["terminal_fixed"][k] for k in keys}})
            results[law][kind.value]={p:summary(rows,p) for p in PROFILES}
        print(law,flush=True)
    totals={}
    for kind in next(iter(results.values())):
        totals[kind]={}
        for p in PROFILES:
            rr=[r[kind][p] for r in results.values()]
            a={m:sum(x[m] for x in rr) for m in ("post_units","retained_post_units","post_impact","post_starts","post_completions",
                "impact_violations","cap_violations","vector_violations","step_violations","worse_v102","worse_fixed","denied_cases","post_latched_cases")}
            norm=[x["normal_fraction"] for x in rr if x["normal_fraction"] is not None]
            a["normal_fraction"]=float(np.mean(norm)) if norm else None
            for m in ("max_impact","max_post_delay"):a[m]=max(x[m] for x in rr)
            for m in ("axis_violations","post_vector"):a[m]=[sum(x[m][i] for x in rr) for i in range(4)]
            for m in ("max_vector","max_peak"):a[m]=[max(x[m][i] for x in rr) for i in range(4)]
            totals[kind][p]=a
    return {"version":"10.3.0","seed":seed,"cases_per_law_kind":len(tapes),"axes":AXES,"limit":LIMIT.values(),"step":STEP.values(),
        "laws":results,"totals":totals,"prior_failures":prior,"risk_worsenings":details,
        "scope":"virtual effects, stipulated prospective bounds; no true independence or hardware inference","operational_admission":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=20);p.add_argument("--seed",type=int,default=1030)
    p.add_argument("--early",action="store_true");p.add_argument("--prior-audit",action="store_true");p.add_argument("--new-only",action="store_true")
    p.add_argument("--all-kinds",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    laws=PRIOR if a.prior_audit else EARLY if a.early else tuple(NEW) if a.new_only else LAWS
    a.output.write_text(json.dumps(evaluate(a.episodes,a.seed,laws,a.early,not a.all_kinds),indent=2)+"\n")
