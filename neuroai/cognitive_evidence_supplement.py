"""Historical-only follow-up after first tuning failure, frozen before held scoring.

Double negative class mass so the two MI background kinds retain their
original mass relative to each hand when two cognitive kinds are added.
Exploratory follow-up; never change the primary v6.5 route.
"""
import argparse,json
from pathlib import Path
import numpy as np
from . import cognitive_evidence as ce, cognitive_evidence_benchmark as bench
from . import typed_ocular_benchmark as old
from .delayed_intent_benchmark import lock
THRESHOLDS=(.50,.60,.70,.80,.90)

def veto(raw,negative,gate,t):
    """Two score views agree on non-target; may only veto, never create or flip."""
    if not .5<=t<=1:raise ValueError("threshold")
    q=np.isfinite(raw).all(1)&np.isfinite(negative).all(1)&np.isfinite(gate)
    reject=q&(old.commands(raw)>0)&(negative[:,0]>=t)&(gate<=1-t)
    z=raw.copy();z[reject]=[1.,0.,0.]
    return z

def run(out,cache,prepare):
    fit,tune,check,held=bench.partitions()
    f,_=bench.assemble(fit,cache,prepare)
    t,_=bench.assemble(tune,cache,prepare)
    c,_=bench.assemble(check,cache,prepare)
    original=json.loads((out/"freeze.json").read_text())
    raw=ce.Head("retain",np.ones(ce.D)).fit(ce.subset(f,f["domain"]=="mi"))
    if not np.allclose(raw.clf.coef_,original["model"]["heads"]["retain"]["coefficients"],atol=1e-8,rtol=1e-7):raise ValueError("frozen raw head mismatch")
    w,_,_=ce.stable_effects(f);heads={"preserve":ce.Head("cognitive_retain",np.ones(ce.D)).fit(f,negative_multiplier=2.),
        "preserve_reweight":ce.Head("cognitive_retain",w).fit(f,negative_multiplier=2.)}
    gate=ce.Head("gate",np.ones(f["topo"].shape[1]+f["local"].shape[1])).fit(f,(f["y"]>0).astype(int),negative_multiplier=2.)
    def score(r):
        a=raw.predict(r);g=gate.predict(r)[:,1];z={"retain":a}
        for k,v in heads.items():z[k]=v.predict(r)
        for t in THRESHOLDS:z[f"dual_veto:{t:.2f}"]=veto(a,z["preserve_reweight"],g,t)
        return z,g
    ts,tg=score(t);cs,cg=score(c)
    route,h=ce.freeze(t,ts,c,cs)
    lock(out/"supplement-freeze.json",dict(policy="Post-primary-tune exploratory non-dilution comparator; same two frozen historical subject blocks, no held result used for design. Class y=0 mass 2x each hand; dual-view veto only; no primary route change.",route=h,heads={k:v.coefficients() for k,v in heads.items()},gate=gate.coefficients()))
    print("SUPPLEMENT FROZEN",h["proposed"],route,flush=True)
    for k,plan in (("held",held),("external",[("external",p,s) for p,s in bench.POLICY["external"]])):
        r,src=bench.assemble(plan,cache,prepare);scores,g=score(r);scores["selected"]=scores[route]
        result=dict(cohort=bench.fingerprint(r),route=route,comparison={i:ce.compare(r,scores["retain"],z) for i,z in scores.items()},source=src)
        lock(out/f"supplement-{k}.json",result)
        np.savez_compressed(out/f"supplement-{k}-scores.npz",record=r["record"],trial=r["trial"],phase=r["phase"],y=r["y"],valid=r["valid"],gate=g,**{f"score_{i}":z for i,z in scores.items()})
        print("SUPPLEMENT HELD",k,route,result["comparison"]["selected"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.5.0"));p.add_argument("--cache",type=Path,default=Path("data/cognitive_v65/features"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.cache,a.prepare)
