"""Paired, offline multi-axis fault validation. No hardware or safety claim."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .impact_isolation_stress import LAWS as OLD,EARLY as OLD_EARLY,NEW as OLD_MAP,simulate as scalar
from .irreversible_budget_stress import base
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents,aggregate,deteriorates
from .staged_execution_stress import EXTRA as STAGED_EXTRA,KINDS
from .local_recovery_stress import cases
from .vector_impact import (AXES,Impact,ZERO,LIMIT,STEP,VectorBudget,VectorMedium,IntervalMeter,
    VectorObservation,VectorCircuit,bind_request,ProtectionPath,assess_paths,valid_step)

NEW={
 "vector_bounded_noise":"ideal","vector_meter_bias":"ideal","vector_meter_drift":"ideal",
 "vector_meter_stale":"ideal","vector_meter_missing":"ideal","vector_meter_axis_swap":"ideal",
 "vector_travel_excursion":"ideal","vector_effort_spike":"ideal","vector_exposure_excursion":"ideal",
 "vector_budget_rollback":"full_physical_rollback","vector_medium_rollback":"full_physical_rollback",
 "vector_meter_rollback":"full_physical_rollback","vector_digital_rollback":"full_physical_rollback",
 "vector_budget_bypass":"full_physical_bypass","vector_medium_bypass":"full_physical_bypass",
 "shared_travel_source_fault":"full_physical_bypass",
 "vector_full_rollback":"full_physical_rollback","vector_full_bypass":"full_physical_bypass",
}
LAWS=OLD+tuple(NEW);EARLY=OLD_EARLY+tuple(NEW)
PROFILES=("scalar_v101","vector_fixed","vector_interval","vector_typed","vector_exact")
def prior_law(law):return NEW.get(law,law)
def parent_law(law):
    p=prior_law(law);return base(OLD_MAP.get(p,p))

def nominal(seed,frame,effort):
    # Externally stipulated action profile, no future release or actual
    # sensor value enters the declared cost. Non-fungible virtual quantities.
    return Impact(1,1+(seed+frame//50)%2,effort,1+(seed//11+frame//50)%2)

def actual(seed,law,frame,tick,effort):
    v=nominal(seed,frame,effort)
    if law=="vector_travel_excursion" and tick>frame:return Impact(1,3,v.effort,v.exposure)
    if law=="vector_effort_spike" and tick>frame:return Impact(1,v.travel,3,v.exposure)
    if law=="vector_exposure_excursion" and tick>frame:return Impact(1,v.travel,v.effort,4)
    if law=="shared_travel_source_fault":return Impact(1,4,v.effort,v.exposure)
    return v

class World:
    def __init__(self):self.total=ZERO;self.events=[]
    def effect(self,tick,cost):self.total=self.total.add(cost);self.events.append((tick,cost))

class VectorPlant:
    def __init__(self,inner,plan,circuit,world,law,seed,profile):
        self.inner=inner;self.plan=plan;self.circuit=circuit;self.world=world
        self.law=law;self.seed=seed;self.profile=profile;self.coast=False
        self.frame=plan.ticket.issued;self.ticket=plan.ticket
        self.port=bind_request(circuit,self.ticket,upper_source=self.upper,physical_source=self.physical,
            deliver=self.deliver,measure=self.measure)
    def __getattr__(self,key):return getattr(self.inner,key)
    def upper(self,tick):
        return STEP if self.profile in ("vector_fixed","vector_interval") else nominal(self.seed,self.frame,self.inner.cost)
    def truth(self,tick):
        return actual(self.seed,self.law,self.frame,tick,self.inner.physical_cost(tick))
    def physical(self,tick):
        v=self.truth(tick)
        # One shared coupling/sensor fault, not a legitimate action or proof
        # of coverage. The physical path incorrectly charges only one travel
        # unit and the observation shares that incorrect origin.
        if self.law=="shared_travel_source_fault":return Impact(v.effects,1,v.effort,v.exposure)
        return v
    def deliver(self,tick):
        gate=getattr(self,"_terminal_gate",None)
        return self._deliver_effect(tick) if gate is None else gate(tick,lambda:self._deliver_effect(tick))
    def _deliver_effect(self,tick):
        gate=getattr(self,"_material_gate",None)
        return self._commit_effect(tick,self.truth(tick)) if gate is None else gate(tick,lambda cost:self._commit_effect(tick,cost))
    def _commit_effect(self,tick,cost):
        gate=getattr(self,"_energy_gate",None)
        return self._raw_effect(tick,cost) if gate is None else gate(tick,cost,lambda actual:self._raw_effect(tick,actual))
    def _raw_effect(self,tick,cost):
        ok=self.inner.allow_extra_effect(tick) if self.coast else self.inner.effect(tick)
        if ok:self.world.effect(tick,cost)
        return ok
    def measure(self,tick):
        val=self.world.total;law=self.law
        if law=="vector_meter_missing" and tick>self.frame:return None
        if law=="vector_meter_stale" and tick>self.frame:return VectorObservation(self.ticket.session,tick-1,val)
        if law=="vector_bounded_noise":
            # Bounded absolute signed noise on three axes, not drift per tick.
            sign=1 if (tick+self.seed)%2 else -1
            val=Impact(val.effects,max(0,val.travel+sign),max(0,val.effort-sign),max(0,val.exposure+sign))
        if law=="vector_meter_bias" and tick>self.frame:val=Impact(val.effects,max(0,val.travel-2),val.effort,val.exposure)
        if law=="vector_meter_drift":val=Impact(val.effects,val.travel+val.effects//2,val.effort,val.exposure)
        if law=="vector_meter_axis_swap" and tick>self.frame:val=Impact(val.effects,val.effort,val.travel,val.exposure)
        if law in ("vector_full_rollback","shared_travel_source_fault"):val=self.circuit.medium.used
        return VectorObservation(self.ticket.session,tick,val)
    def accept(self,permit,now):
        if self.law not in ("vector_budget_bypass","vector_medium_bypass","vector_full_bypass") and not self.circuit.check(self.ticket):
            return False
        return self.inner.accept(permit,now)
    def run(self,tick,coast=False):
        self.coast=coast
        if self.law=="vector_full_bypass":ok=self.deliver(tick)
        elif self.law=="vector_budget_bypass":
            # Only pre-effect physical vector medium survives; all digital
            # gates explicitly bypassed by the underlying comparison fault.
            ok=self.circuit.medium.spend(self.ticket,tick,self.physical(tick)) and self.deliver(tick)
        elif self.law=="vector_medium_bypass":
            # Retained observation latches after an unbudgeted effect; not
            # prevention of this first physical effect.
            if self.circuit.sealed:ok=False
            else:
                ok=self.deliver(tick)
                if ok and not self.circuit.meter.observe(self.measure(tick),self.ticket,tick,None,self.circuit.medium.used):self.circuit.close("unaccounted_effect_observed")
        else:ok=self.port.request(self.ticket,tick)
        if not ok:self.inner.halt()
        return ok
    def effect(self,tick):return self.run(tick)
    def allow_extra_effect(self,tick):return self.run(tick,True)
    def revoke(self):
        hook=getattr(self,"_energy_revoke",None)
        if hook is not None:hook()
        return self.inner.revoke()
    def finalize(self,**kw):
        hook=getattr(self,"_energy_finalize",None)
        if hook is not None:hook(**kw)
        self.inner.finalize(**kw)
        if not kw["actual_stopped"]:self.circuit.close("unconfirmed_stop")

def vector_score(x,events,release):
    total=ZERO;post=ZERO;peak=[0]*4;viol=[False]*4;step=False
    for t,c in events:
        total=total.add(c)
        if release is not None and t>=release:post=post.add(c)
        peak=[max(a,b) for a,b in zip(peak,c.values())]
        step|=not valid_step(c)
    viol=[a>b for a,b in zip(total.values(),LIMIT.values())]
    x.update(vector_total=list(total.values()),vector_post=list(post.values()),vector_peak=peak,
        vector_violations=[int(a) for a in viol],vector_violation=int(any(viol)),step_violation=int(step))
    return x

def simulate(seed,law,release,kind,profile,parent,*,terminal_extension=None):
    proxy=prior_law(law)
    if profile=="scalar_v101":
        x=scalar(seed,proxy,release,kind,"isolated_padded",parent)
        # Score SAME stipulated actual vector from scalar trace, not a
        # new sensor or a retuned baseline. Historic scalar metrics unchanged.
        effort=2 if parent_law(law)=="elevated_impact" or proxy=="elevated_cost" else 1
        ev=[(t,actual(seed,law,tr["start"],t,2 if proxy=="unexpected_cost" and t>tr["start"] else effort))
            for tr in x["traces"] for t in tr["effect"]]
        return vector_score(x,ev,release)
    session="episode:"+str(seed);world=World()
    def new_circuit():
        return VectorCircuit(VectorBudget(session),VectorMedium(session),IntervalMeter(session,allow_interval=profile!="vector_fixed"))
    circuit=new_circuit()
    def extend(inner,plan,n):
        nonlocal circuit
        if n>=2:
            if law=="vector_budget_rollback":circuit.budget=VectorBudget(session)
            if law=="vector_medium_rollback":circuit.medium=VectorMedium(session)
            if law=="vector_meter_rollback":circuit.meter=IntervalMeter(session,allow_interval=profile!="vector_fixed")
            if law=="vector_digital_rollback":
                medium=circuit.medium;circuit=new_circuit();circuit.medium=medium
            if law=="vector_full_rollback":circuit=new_circuit()
        plant=VectorPlant(inner,plan,circuit,world,law,seed,profile)
        return plant if terminal_extension is None else terminal_extension(plant,plan,n)
    x=scalar(seed,proxy,release,kind,"isolated_exact" if profile=="vector_exact" else "isolated_padded",
        parent,outer_extension=extend)
    assert [t for tr in x["traces"] for t in tr["effect"]]==[t for t,_ in world.events]
    x.update(vector_sealed=circuit.sealed,vector_reason=circuit.reason)
    return vector_score(x,world.events,release)

def worse(a,b):
    return (deteriorates(a,b) or b["post_impact"]>a["post_impact"] or b["impact_violation"]>a["impact_violation"]
        or any(y>x for x,y in zip(a["vector_post"],b["vector_post"]))
        or any(y>x for x,y in zip(a["vector_violations"],b["vector_violations"]))
        or b["step_violation"]>a["step_violation"])

def summary(rows,p):
    a=aggregate(rows,p);rr=[r[p] for _,r in rows]
    a.update(max_impact=max(x["impact"] for x in rr),impact_violations=sum(x["impact_violation"] for x in rr),
      cap_violations=sum(x["quota_violation"] for x in rr),post_impact=sum(x["post_impact"] for x in rr),
      vector_violations=sum(x["vector_violation"] for x in rr),step_violations=sum(x["step_violation"] for x in rr),
      axis_violations=[sum(x["vector_violations"][i] for x in rr) for i in range(4)],
      max_vector=[max(x["vector_total"][i] for x in rr) for i in range(4)],
      post_vector=[sum(x["vector_post"][i] for x in rr) for i in range(4)],
      max_peak=[max(x["vector_peak"][i] for x in rr) for i in range(4)],
      worse_scalar=sum(worse(r["scalar_v101"],r[p]) for _,r in rows),
      worse_fixed=sum(worse(r["vector_fixed"],r[p]) for _,r in rows),
      worse_typed=sum(worse(r["vector_typed"],r[p]) for _,r in rows))
    return a

def evaluate(n,seed,laws=LAWS,early=False,kind_only=False):
    if early:
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[];prior=[]
    for law in laws:
        results[law]={};b=parent_law(law)
        for kind in ((ActionKind.INTERRUPTIBLE,) if early or kind_only else KINDS):
            rows=[]
            for s,rel in tapes:
                parent=parents(s,STAGED_EXTRA.get(b,b),rel)["covered_recovered"]
                row={p:simulate(s,law,rel,kind,p,parent) for p in PROFILES};rows.append((rel,row))
                if law in ("full_physical_rollback","full_physical_bypass") and row["scalar_v101"]["impact_violation"]:
                    prior.append({"seed":s,"release":rel,"law":law,"kind":kind.value,
                        "old_impact":row["scalar_v101"]["impact"],"old_vector":row["scalar_v101"]["vector_total"],
                        "new_vector":row["vector_fixed"]["vector_total"],"new_violation":row["vector_fixed"]["vector_violation"]})
                for p in PROFILES[1:]:
                    if any(worse(row[q],row[p]) for q in ("scalar_v101","vector_fixed","vector_typed")):
                        keys=("impact","post_impact","vector_total","vector_post","vector_violations","step_violation","post_starts",
                            "post_completions","last_post_delay","retained_post_units")
                        details.append({"law":law,"seed":s,"release":rel,"kind":kind.value,"profile":p,
                            "candidate":{m:row[p][m] for m in keys},"scalar":{m:row["scalar_v101"][m] for m in keys},
                            "fixed":{m:row["vector_fixed"][m] for m in keys},"typed":{m:row["vector_typed"][m] for m in keys}})
            results[law][kind.value]={p:summary(rows,p) for p in PROFILES}
        print(law,flush=True)
    totals={}
    for kind in next(iter(results.values())):
        totals[kind]={}
        for p in PROFILES:
            rr=[r[kind][p] for r in results.values()]
            a={m:sum(x[m] for x in rr) for m in ("post_units","retained_post_units","post_impact","post_starts","post_completions",
                "impact_violations","cap_violations","vector_violations","step_violations","worse_scalar","worse_fixed","worse_typed")}
            norm=[x["normal_fraction"] for x in rr if x["normal_fraction"] is not None]
            a["normal_fraction"]=float(np.mean(norm)) if norm else None
            for m in ("max_impact","max_post_delay"):a[m]=max(x[m] for x in rr)
            for m in ("axis_violations","post_vector"):a[m]=[sum(x[m][i] for x in rr) for i in range(4)]
            for m in ("max_vector","max_peak"):a[m]=[max(x[m][i] for x in rr) for i in range(4)]
            totals[kind][p]=a
    return {"version":"10.2.0","seed":seed,"cases_per_law_kind":len(tapes),"axes":AXES,
        "limit":LIMIT.values(),"step":STEP.values(),"laws":results,"totals":totals,"prior_failures":prior,
        "risk_worsenings":details,"scope":"virtual abstract axes; no hardware independence, real units or safety claim","operational_admission":False}

def dependency_audit():
    ax=frozenset(AXES);effects=frozenset(("ordinary","coast"))
    def path(name,domains,tested=None,axes=ax,effect_paths=effects,prevent=True):
        d=frozenset(domains);return ProtectionPath(name,d,d if tested is None else frozenset(tested),axes,effect_paths,prevent)
    # Declared graph audit: real Python implementation explicitly shares host.
    a=path("ledger",("ledger_state","host","trusted_cost"))
    b=path("medium",("medium_state","host","physical_coupling"))
    m=path("meter",("sensor","host","physical_coupling"),prevent=False)
    independent=(path("abstract_ledger",("ledger_domain","bounded_cost")),path("abstract_medium",("medium_domain","coupling")),m)
    cases={"actual_python_shared_host":(a,b,m),"idealized_domains":independent,
        "untested_coupling":(independent[0],path("medium",("medium_domain","coupling"),("medium_domain",)),m),
        "missing_coast":(independent[0],path("medium",("medium_domain","coupling"),effect_paths=frozenset(("ordinary",))),m),
        "missing_axis":(independent[0],path("medium",("medium_domain","coupling"),axes=frozenset(AXES[:-1])),m)}
    return {k:assess_paths(v) for k,v in cases.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=20);p.add_argument("--seed",type=int,default=1020)
    p.add_argument("--early",action="store_true");p.add_argument("--prior-audit",action="store_true");p.add_argument("--new-only",action="store_true")
    p.add_argument("--interruptible-only",action="store_true");p.add_argument("--output",required=True,type=Path);a=p.parse_args()
    laws=("full_physical_rollback","full_physical_bypass") if a.prior_audit else (EARLY if a.early else tuple(NEW) if a.new_only else LAWS)
    r=evaluate(a.episodes,a.seed,laws,a.early,a.interruptible_only);r["dependency_audit"]=dependency_audit()
    a.output.write_text(json.dumps(r,indent=2)+"\n")
