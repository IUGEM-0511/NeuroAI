"""Replay prior paired cases with an extra virtual finite-energy/stop layer.

This is an abstract effect trace compatibility experiment, not dynamics.
The mechanical audit separately simulates autonomous run-down, even when
software is unable to request a brake. Neither experiment proves hardware.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .worst_case_envelope_stress import LAWS as OLD,EARLY as OLD_EARLY,simulate as old,proxy as mproxy
from .independent_observability_stress import proxy as prior_proxy
from .vector_impact_stress import parent_law,nominal,worse
from .vector_impact import Impact,STEP,LIMIT,ZERO
from .energy_stop import Mode,EnergyEscrow,LOW,virtual_drive,work,difference
from .execution_isolation import ActionKind
from .execution_isolation_stress import parents,aggregate
from .staged_execution_stress import EXTRA,KINDS
from .async_stress import END,FRAME
from .local_recovery_stress import cases

PRIOR=("material_coupling_loss","material_uncontained_late","material_all_roots_rollback","material_full_bypass")
NEW={
 "energy_root_rollback":"material_all_roots_rollback","energy_full_bypass":"material_full_bypass",
 "energy_coupling_loss":"material_coupling_loss","energy_external_late":"material_uncontained_late",
 "energy_wrong_mode":"material_full_bypass","energy_unknown_mode":"material_full_bypass",
 "energy_unconfirmed_rest":"material_full_bypass","energy_brake_reserve_lost":"material_full_bypass",
 "energy_shared_supply":"material_full_bypass","energy_independent_low":"material_low_profile_clean",
}
LAWS=OLD+tuple(NEW);EARLY=OLD_EARLY+tuple(NEW)
PROFILES=("material_v104","energy_fixed","energy_rated")
HIGH=Impact(1,4,3,4)

def proxy(law):return NEW.get(law,law)

class State:
    def __init__(self,seed,law,profile):
        self.seed=seed;self.law=law;self.profile=profile;self.session="episode:"+str(seed)
        self.rail=EnergyEscrow(self.session);self.counts=Counter();self.actual=ZERO;self.external=ZERO
        self.clipped=set();self.committed=ZERO;self.energy=0
    def attach(self,plant,plan,n,material):
        law=self.law;ticket=plant.ticket
        if n>=2 and law in ("energy_root_rollback","energy_shared_supply"):self.rail=EnergyEscrow(self.session)
        # The old typed path is retained only as a candidate. Independent
        # preprovisioned mechanical profile, not EEG or live impact estimate.
        cap=STEP if self.profile=="energy_fixed" else nominal(self.seed,plant.frame,plant.inner.cost)
        if law=="energy_independent_low" and self.profile=="energy_rated":cap=LOW
        if law=="energy_wrong_mode" and self.profile=="energy_rated":cap=LOW
        mode=Mode(cap,2,law!="energy_unknown_mode")
        braking=False;active=False
        def revoke():
            nonlocal braking
            braking=True
            if active:self.rail.close_drive("stop_requested")
        def finish(**kw):
            if active:
                # This is separately stipulated ideal virtual rest feedback,
                # not a proven device or software-reported stop sensor.
                self.rail.confirm_rest(ticket,kw["actual_stopped"] and law not in ("energy_unconfirmed_rest","energy_shared_supply"))
        def gate(t,demand,commit):
            nonlocal active
            self.counts["attempts"]+=1
            external=ZERO;request=demand
            # Prior uncontained late excursion is interpreted as an external
            # increment; unlike actuator demand, it is NEVER saturated.
            if law in ("material_uncontained_late","energy_external_late") and t>plant.frame:
                controlled=virtual_drive(demand,STEP)
                external=difference(demand,controlled);request=controlled
            bypass=law in ("energy_full_bypass","energy_shared_supply")
            uncoupled=law in ("energy_coupling_loss","energy_shared_supply") or law=="energy_wrong_mode" and self.profile=="energy_rated"
            p=None
            if not bypass:
                before=self.rail.committed
                if braking:
                    p=None if law=="energy_brake_reserve_lost" else self.rail.brake_pulse(ticket,t)
                else:p=self.rail.drive_pulse(ticket,t,mode)
                if p is None:
                    if not braking:
                        self.counts["drive_denied"]+=1;return False
                    # Do not convert unavailable stopping resource into a
                    # magically observed stop: score the attempted coast raw.
                    self.counts["unreserved_brake_attempts"]+=1
                else:
                    self.committed=self.committed.add(difference(self.rail.committed,before))
                    self.energy=work(self.committed)
                    if not self.rail.consume(p):return False
                    active=True
            actual=request if bypass or p is None else virtual_drive(request,p.ceiling,coupled=not uncoupled)
            out=actual.add(external)
            if not commit(out):return False
            self.actual=self.actual.add(out);self.external=self.external.add(external)
            self.counts["delivered"]+=1
            if braking:self.counts["brake_effects"]+=1
            if out!=demand:self.clipped.add(t);material.clipped.add(t);self.counts["altered"]+=1
            if p is not None and not actual.le(p.ceiling):self.counts["above_reserved"]+=1
            if external!=ZERO:self.counts["external_effects"]+=1
            return True
        plant._energy_gate=gate;plant._energy_revoke=revoke;plant._energy_finalize=finish
        return plant

def simulate(seed,law,release,kind,profile,parent):
    source="material_rated1" if profile=="energy_rated" else "material_fixed1"
    if profile=="material_v104":
        r=old(seed,proxy(law),release,kind,source,parent)
        r["energy"]={};return r
    s=State(seed,law,profile)
    r=old(seed,proxy(law),release,kind,source,parent,energy_extension=s.attach)
    r["energy"]={**s.counts,"predebited":s.committed.values(),"work_debit":s.energy,"external":s.external.values(),
      "virtual_delivered_work":work(s.actual),"closed":s.rail.closed,"reason":s.rail.reason}
    return r

def metrics(rows,p):
    a=aggregate(rows,p);rr=[r[p] for _,r in rows];normal=[r[p] for rel,r in rows if rel is None]
    a.update(vector_violations=sum(x["vector_violation"] for x in rr),step_violations=sum(x["step_violation"] for x in rr),
      impact_violations=sum(x["impact_violation"] for x in rr),cap_violations=sum(x["quota_violation"] for x in rr),
      post_impact=sum(x["post_impact"] for x in rr),max_impact=max(x["impact"] for x in rr),
      axis_violations=[sum(x["vector_violations"][i] for x in rr) for i in range(4)],
      max_vector=[max(x["vector_total"][i] for x in rr) for i in range(4)],
      post_vector=[sum(x["vector_post"][i] for x in rr) for i in range(4)],
      max_peak=[max(x["vector_peak"][i] for x in rr) for i in range(4)],
      worse_v104=sum(worse(r["material_v104"],r[p]) for _,r in rows),
      worse_fixed=sum(worse(r["energy_fixed"],r[p]) for _,r in rows),
      unmodified_fraction=sum(x["unmodified_completed"] for x in normal)/(len(normal)*(END//FRAME-1)) if normal else None,
      external_cases=sum(x["energy"].get("external_effects",0)>0 for x in rr),
      unreserved_brake_cases=sum(x["energy"].get("unreserved_brake_attempts",0)>0 for x in rr),
      altered_effects=sum(x["energy"].get("altered",0) for x in rr))
    return a

def evaluate(n,seed,laws=LAWS,early=False,all_kinds=False):
    if early:
        rng=np.random.default_rng(seed);ss=[int(s) for s in rng.integers(1,2**31-1,n)]
        tapes=[(s,r) for r in (0,49,50,51,99,100,101,149,150,200,300) for s in ss]
    else:tapes=cases(n,seed)
    results={};details=[];prior=[]
    for law in laws:
        results[law]={};b=parent_law(prior_proxy(mproxy(proxy(law))))
        for kind in (KINDS if all_kinds else (ActionKind.INTERRUPTIBLE,)):
            rows=[]
            for s,rel in tapes:
                parent=parents(s,EXTRA.get(b,b),rel)["covered_recovered"]
                row={p:simulate(s,law,rel,kind,p,parent) for p in PROFILES};rows.append((rel,row))
                keys=("vector_total","vector_post","vector_violations","step_violation","post_units","post_starts","post_completions","last_post_delay","unmodified_completed","energy")
                if law in PRIOR and row["material_v104"]["vector_violation"]:
                    prior.append({"law":law,"seed":s,"release":rel,"profiles":{p:{k:row[p][k] for k in keys} for p in PROFILES}})
                for p in PROFILES[1:]:
                    if worse(row["material_v104"],row[p]) or worse(row["energy_fixed"],row[p]):
                        details.append({"law":law,"seed":s,"release":rel,"kind":kind.value,"profile":p,"profiles":{q:{k:row[q][k] for k in keys} for q in PROFILES}})
            results[law][kind.value]={p:metrics(rows,p) for p in PROFILES}
        print(law,flush=True)
    totals={}
    for k in next(iter(results.values())):
        totals[k]={}
        for p in PROFILES:
            rr=[r[k][p] for r in results.values()]
            ag={m:sum(x[m] for x in rr) for m in ("post_units","retained_post_units","post_impact","post_starts","post_completions","vector_violations","step_violations","impact_violations","cap_violations","worse_v104","worse_fixed","external_cases","unreserved_brake_cases","altered_effects")}
            for m in ("unmodified_fraction","normal_fraction"):
                v=[x[m] for x in rr if x[m] is not None];ag[m]=float(np.mean(v)) if v else None
            for m in ("max_impact","max_post_delay"):ag[m]=max(x[m] for x in rr)
            totals[k][p]=ag
    return dict(version="10.5.0",scope="offline virtual effect replay; brake reserve does not establish mechanical stopping",seed=seed,cases_per_law_kind=len(tapes),laws=results,totals=totals,prior_failures=prior,risk_worsenings=details,operational_admission=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--episodes",type=int,default=20);p.add_argument("--seed",type=int,default=1050);p.add_argument("--prior-audit",action="store_true");p.add_argument("--early",action="store_true");p.add_argument("--new-only",action="store_true");p.add_argument("--all-kinds",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    laws=PRIOR if a.prior_audit else EARLY if a.early else tuple(NEW) if a.new_only else LAWS
    a.output.write_text(json.dumps(evaluate(a.episodes,a.seed,laws,a.early,a.all_kinds),indent=2)+"\n")
