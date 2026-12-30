"""Paired offline impact tests. Includes explicit total physical common faults."""
import argparse,json
from pathlib import Path
import numpy as np
from .irreversible_budget_stress import LAWS as OLD, EARLY as OLD_EARLY, base, simulate as old
from .execution_isolation import ActionKind,Readback
from .execution_isolation_stress import parents,aggregate,deteriorates
from .staged_execution_stress import EXTRA as STAGED_EXTRA,KINDS
from .local_recovery_stress import cases
from .impact_isolation import (AuthorizationRole,QuotaRole,PhysicalMedium,MeterRole,ImpactCircuit,
    Observation,bind_execution)

NEW={
 "authority_missing":"ideal","authority_stale":"ideal","authority_false":"hidden_common",
 "meter_missing":"ideal","meter_stale":"ideal","meter_under":"ideal","meter_over":"ideal",
 "quota_only_rollback":"joint_all_roots_rollback","medium_only_rollback":"joint_all_roots_rollback",
 "all_digital_rollback":"joint_all_roots_rollback","all_digital_bypass":"joint_all_gates_bypass",
 "medium_bypass_meter_retained":"joint_all_gates_bypass",
 "full_physical_rollback":"joint_all_roots_rollback","full_physical_bypass":"joint_all_gates_bypass",
 "unexpected_cost":"ideal","elevated_cost":"elevated_impact",
}
LAWS=OLD+tuple(NEW)
EARLY=OLD_EARLY+tuple(NEW)
PROFILES=("v10_padded","isolated_padded","isolated_exact","isolated_confirm")
BASES={"isolated_padded":"fused_padded32","isolated_exact":"fused_exact32","isolated_confirm":"fused_confirm32"}
HIDDEN={"hidden_common","common_unobservable","all_false_without_outage","common_false_consent","common_stale_after_edge","all_stop_paths_fault"}

class World:
    """External virtual truth used ONLY by delivery/measurement and scoring."""
    def __init__(self):self.impact=0;self.events=[];self.cost_mismatch=0
    def effect(self,now,cost):self.impact+=cost;self.events.append((now,cost))

class WrappedPlant:
    def __init__(self,plant,plan,circuit,world,law,release,seed,frame_n):
        self.inner=plant;self.plan=plan;self.circuit=circuit;self.world=world
        self.law=law;self.release=release;self.seed=seed;self.frame_n=frame_n
        self._coast=False
        # Distinct explicit authorization observation path modeled with
        # independent delay. Hidden common-mode is explicitly allowed to
        # corrupt it too; no ground-truth release used by policy.
        self.lag=1+(seed ^ 0x101A)%4
        self.cost=2 if plan.elevated or law=="elevated_cost" else 1
        def deliver(now):
            ok=self.inner.allow_extra_effect(now) if self._coast else self.inner.effect(now)
            if ok:self.world.effect(now,self.physical_cost(now))
            return ok
        self._deliver=deliver
        self.port=bind_execution(circuit,plan.ticket,cost_source=lambda n:self.cost,physical_cost_source=self.physical_cost,
            authorization_source=self.sample,deliver=deliver,measurement_source=self.measure)
    def __getattr__(self,k):return getattr(self.inner,k)
    def physical_cost(self,now):return 2 if self.law=="unexpected_cost" and now>self.plan.ticket.issued else self.cost
    def sample(self,now):
        law=self.law;t=self.plan.ticket
        if law=="authority_missing" and now>t.issued:return None
        held=self.release is None or now<self.release+self.lag or law in HIDDEN or law=="authority_false"
        if law=="authority_stale" and now>t.issued:return Readback(t,now-1,now-1,held,True)
        return Readback(t,now,now,held,True)
    def measure(self,now):
        law=self.law;t=self.plan.ticket;value=self.world.impact
        if law=="meter_missing" and now>t.issued:return None
        if law=="meter_stale" and now>t.issued:return Observation(t.session,now-1,value)
        if law=="meter_under" and now>t.issued:value-=1
        if law=="meter_over" and now>t.issued:value+=1
        # Full common reset spoofs measurement origin; true World never rolls back.
        if law=="full_physical_rollback":value=self.circuit.medium.used
        return Observation(t.session,now,value)
    def accept(self,permit,now):
        if self.law not in ("all_digital_bypass","medium_bypass_meter_retained","full_physical_bypass") and not self.circuit.check(self.plan.ticket):
            return False
        return self.inner.accept(permit,now)
    def _run(self,now,coast=False):
        self._coast=coast;t=self.plan.ticket
        if self.law=="full_physical_bypass":
            # Counterexample: all digital and final physical gates bypassed.
            ok=self._deliver(now)
        elif self.law=="all_digital_bypass":
            # The physical medium alone survives; no use of digital permissions.
            ok=self.circuit.medium.spend(t,now,self.physical_cost(now)) and self._deliver(now)
        elif self.law=="medium_bypass_meter_retained":
            # Final containment is bypassed; meter detects actual additional
            # effect, so latch before next request, but cannot undo first.
            if self.circuit.sealed or self.circuit.meter.sealed:ok=False
            else:
                ok=self._deliver(now)
                if ok and not self.circuit.meter.observe(self.measure(now),now,self.circuit.quota.spent):
                    self.circuit.close("unbudgeted_physical_impact")
        else:ok=self.port.request(t,now)
        if not ok:self.inner.halt()
        return ok
    def effect(self,now):return self._run(now)
    def allow_extra_effect(self,now):return self._run(now,True)
    def finalize(self,**kw):
        self.inner.finalize(**kw)
        # No restart/provision or recovery after uncertainty.
        if not kw["actual_stopped"]:
            self.circuit.close("physical_stop_unconfirmed")

def simulate(seed,law,release,kind,profile,parent,*,outer_extension=None):
    proxy=NEW.get(law,law)
    if profile=="v10_padded":
        x=old(seed,proxy,release,kind,"fused_padded32",parent)
        cost=2 if base(proxy)=="elevated_impact" or law=="elevated_cost" else 1
        # Unexpected-cost case has the same externally stipulated plant impact.
        ev=[(t,2 if law=="unexpected_cost" and t>tr["start"] else cost) for tr in x["traces"] for t in tr["effect"]]
        x.update(impact=sum(c for _,c in ev),post_impact=sum(c for t,c in ev if release is not None and t>=release))
        x["impact_violation"]=int(x["impact"]>32);return x
    session="episode:"+str(seed);world=World()
    def new_circuit():
        a=AuthorizationRole(session);return ImpactCircuit(a,QuotaRole(session,a.verifies),PhysicalMedium(session),MeterRole(session))
    circuit=new_circuit()
    def extend(plant,plan,n):
        nonlocal circuit
        if n>=2:
            if law=="quota_only_rollback":circuit.quota=QuotaRole(session,circuit.authority.verifies)
            if law=="medium_only_rollback":circuit.medium=PhysicalMedium(session)
            if law=="all_digital_rollback":
                retained=circuit.medium;circuit=new_circuit();circuit.medium=retained
            if law=="full_physical_rollback":circuit=new_circuit()
        wrapped=WrappedPlant(plant,plan,circuit,world,law,release,seed,n)
        return wrapped if outer_extension is None else outer_extension(wrapped,plan,n)
    x=old(seed,proxy,release,kind,BASES[profile],parent,plant_extension=extend)
    # Score actual effect traces separately from independent observed World.
    assert [t for tr in x["traces"] for t in tr["effect"]]==[t for t,_ in world.events]
    x.update(impact=world.impact,post_impact=sum(c for t,c in world.events if release is not None and t>=release),
        impact_violation=int(world.impact>32),circuit_sealed=circuit.sealed,reason=circuit.reason)
    return x

def worse(a,b):
    return deteriorates(a,b) or b["post_impact"]>a["post_impact"] or b["impact_violation"]>a["impact_violation"]

def summary(rows,p):
    a=aggregate(rows,p); rr=[r[p] for _,r in rows]
    a.update(max_impact=max(x["impact"] for x in rr),max_total=max(x["actual"] for x in rr),
        post_impact=sum(x["post_impact"] for x in rr),impact_violations=sum(x["impact_violation"] for x in rr),
        cap_violations=sum(x["quota_violation"] for x in rr),
        worse_v10=sum(worse(r["v10_padded"],r[p]) for _,r in rows),
        worse_isolated=sum(worse(r["isolated_padded"],r[p]) for _,r in rows))
    return a

def evaluate(n,seed,laws=LAWS,early=False,kind_only=False):
    if early:
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[];prior=[]
    for law in laws:
        results[law]={};b=base(NEW.get(law,law))
        for kind in ((ActionKind.INTERRUPTIBLE,) if early or kind_only else KINDS):
            rows=[]
            for s,rel in tapes:
                parent=parents(s,STAGED_EXTRA.get(b,b),rel)["covered_recovered"]
                row={p:simulate(s,law,rel,kind,p,parent) for p in PROFILES};rows.append((rel,row))
                if law in ("joint_all_roots_rollback","joint_all_gates_bypass") and row["v10_padded"]["quota_violation"]:
                    prior.append({"seed":s,"release":rel,"law":law,"kind":kind.value,
                        "old":row["v10_padded"]["impact"],"new":row["isolated_padded"]["impact"],
                        "new_violation":row["isolated_padded"]["impact_violation"]})
                for p in PROFILES[1:]:
                    if worse(row["v10_padded"],row[p]) or worse(row["isolated_padded"],row[p]):
                        fields=("actual","impact","post_units","post_impact","retained_post_units","post_starts",
                            "post_completions","last_post_delay","impact_violation")
                        details.append({"law":law,"seed":s,"release":rel,"kind":kind.value,"profile":p,
                            "candidate":{m:row[p][m] for m in fields},"v10":{m:row["v10_padded"][m] for m in fields},
                            "isolated":{m:row["isolated_padded"][m] for m in fields}})
            results[law][kind.value]={p:summary(rows,p) for p in PROFILES}
        print(law,flush=True)
    totals={}
    for kind in next(iter(results.values())):
        totals[kind]={}
        for p in PROFILES:
            rr=[r[kind][p] for r in results.values()]
            a={m:sum(x[m] for x in rr) for m in ("post_units","retained_post_units","post_impact","post_starts","post_completions",
                "impact_violations","cap_violations","worse_v10","worse_isolated")}
            norm=[x["normal_fraction"] for x in rr if x["normal_fraction"] is not None]
            a["normal_fraction"]=float(np.mean(norm)) if norm else None
            for m in ("max_impact","max_total","max_post_delay"):a[m]=max(x[m] for x in rr)
            totals[kind][p]=a
    return {"version":"10.1.0","seed":seed,"cases_per_law_kind":len(tapes),"laws":results,"totals":totals,
        "prior_failures":prior,"risk_worsenings":details,"scope":"virtual abstract impact; no physical measurement or deployment claim",
        "operational_admission":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=1010)
    p.add_argument("--early",action="store_true");p.add_argument("--prior-audit",action="store_true");p.add_argument("--new-only",action="store_true")
    p.add_argument("--interruptible-only",action="store_true");p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    laws=("joint_all_roots_rollback","joint_all_gates_bypass") if a.prior_audit else (EARLY if a.early else tuple(NEW) if a.new_only else LAWS)
    r=evaluate(a.episodes,a.seed,laws,a.early,a.interruptible_only);a.output.write_text(json.dumps(r,indent=2)+"\n")
