"""Frozen independent-quality/few-shot offline study, no hardware outputs."""
import argparse,json
from pathlib import Path
import numpy as np
from . import cognitive_evidence as ce, cognitive_evidence_data as src, module_transfer as mt, module_transfer_data as md
from .delayed_intent_benchmark import lock

FIT=[("mi",p,d) for p in src.FIT_MI for d in (1,2)]+[(t,p,0) for t in src.SOURCES for p in src.FIT_COG]
TUNE=[("mi",7,1),("ssvep",7,0),("p300",7,0)]
CHECK=[("mi",8,1),("ssvep",8,0),("p300",8,0)]
HELD_PEOPLE=(94,95,96,97,98,99)
CAL_RUNS=(4,8);TEST_RUNS=(10,12,14)
POLICY=dict(version="6.6.0",release=False,fit=FIT,tune=TUNE,check=CHECK,tune_external=103,check_external=104,
    held_external=HELD_PEOPLE,external_cal=CAL_RUNS,external_test=TEST_RUNS,held_native_cal=("mi",25,1),held_native_test=("mi",25,2),
    partitions="Fit all heads on historical native MI and SSVEP/P300. Previously studied EEGMMIDB 103/104 are tune/check only, not fresh held. New EEGMMIDB 94–99 reserved until freeze; disjoint later runs, same dates when recorded in one session. Native 25 earlier day calibration and later day test. No target test labels or normalization statistics in adaptation.",
    quality="Independent measured-channel masks: C3/Cz/C4 primary motion, C3/C4 alternate motion and separate lateral direction, frontal/posterior/occipital primary cognitive, frontal/posterior alternate cognition. Missing channels are never reconstructed; quality screen is not evidence of physiological truth.",
    calibration="0/5/10/20 labeled whole hand trials, nested class quotas in acquisition order; no replacement for bad-quality samples. At least two usable per class else zero-shot fallback. Balanced trial-average center and discriminant shrinkage n/(n+20); only direction changes.",
    low_band="Separate retained and stable reweighted source heads; 6–8 Hz direct standardized weights >= .25, derived only from fit MI record sign agreement. Relative power includes 6–8.",
    policy="Strict source common complete mask at confidence .60, cognitive motion support >= .5. Module routing alternatives use separately fit pair/lite fallback, never missing cognitive pass; 0/5/10/20 direct analyses and rescue-only thresholds .60/.70/.80/.90. Historical tune demands zero new wrong/false windows/trials, zero lost correct windows/trials and strict gain; check must pass same proposal. No held retuning.",
    denominators="All recorded nonoverlapping one-second windows, even invalid. Trial denominator all complete four-window hand trials; three concordant commands and no opposing command needed. No data from calibration runs in test statistics.",
    limits="Instructed labels, finite retrospective cohorts, no prospective/asynchronous device safety certification. SSVEP/P300 fit/tune/check are not new held negative cognition.")

def assemble(plan,cache,prepare):
    r=[];m={}
    for key in plan:
        a,b=md.load(*key,cache,prepare);r.append(a);m["-".join(map(str,key))]=b
    return ce.combine(r),m

def get_external(p,cache,prepare):
    cal,cm=assemble([("external",p,k) for k in CAL_RUNS],cache,prepare)
    test,tm=assemble([("external",p,k) for k in TEST_RUNS],cache,prepare)
    return test,cal,{**cm,**tm}

def evaluate(st,groups):
    rows=[];allp={};audits={};qual={};raw_scores={}
    for r,cal in groups:
        rows.append(r);key=str(r["record"][0]);qual[key]=mt.quality(r);z,au=st.scores(r)
        baseline=mt.command(z);pred={"strict":baseline,"retain_strict":mt.command(st.scores(r,retain=True)[0]),
            "retain_modular":mt.command(st.scores(r,retain=True)[0],True)}
        audits[key]={}
        for n in mt.BUDGETS:
            scores,audit=st.scores(r,cal,n) if cal is not None or n==0 else (z,dict(requested=n,selected=0,usable=[0,0],fallback="no calibration allowed"))
            audits[key][str(n)]=audit
            pred[f"direct_{n}"]=mt.command(scores,True)
            pred[f"strict_{n}"]=mt.command(scores)
            for t in mt.THRESHOLDS:
                pred[f"rescue_{n}:{t:.2f}"]=mt.rescue(baseline,mt.command(scores,True,t))
            for k,v in scores.items():raw_scores.setdefault(f"score_{n}_{k}",[]).append(v)
        for k,v in pred.items():allp.setdefault(k,[]).append(v)
    return ce.combine(rows),{k:np.concatenate(v) for k,v in allp.items()},audits,qual,{k:np.concatenate(v) for k,v in raw_scores.items()}

def comparisons(r,p):
    return {k:mt.compare(r,p["strict"],v) for k,v in p.items()}

def historical(st,plan,p,cache,prepare):
    r,m=assemble(plan,cache,prepare);a,b,n=get_external(p,cache,prepare)
    rr,pp,au,quality,_=evaluate(st,[(r,None),(a,b)])
    return rr,pp,dict(sources={**m,**n},calibration=au,quality=quality,comparisons=comparisons(rr,pp))

def freeze(t,c):
    allowed=[(k,v) for k,v in t.items() if k.startswith("rescue_") and v["pass_risk"]]
    proposal=max(allowed,key=lambda kv:(kv[1]["gained_correct"],float(kv[0].split(":")[1]),-int(kv[0].split("_")[1].split(":")[0])))[0] if allowed else None
    selected=proposal if proposal and c[proposal]["pass_risk"] else "strict"
    return dict(proposed=proposal,selected=selected,check_pass=bool(proposal and c[proposal]["pass_risk"]),eligible_tune=len(allowed))

def run(out,cache,prepare):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    f,fm=assemble(FIT,cache,prepare);st=mt.Study().fit(f)
    tr,tp,t=historical(st,TUNE,103,cache,prepare);cr,cp,c=historical(st,CHECK,104,cache,prepare)
    route=freeze(t["comparisons"],c["comparisons"])
    lock(out/"freeze.json",dict(fit_sources=fm,fit_quality=mt.quality(f),models={k:v.metadata() for k,v in st.heads.items()},
        retained={k:v.metadata() for k,v in st.retained.items()},tune=t,check=c,route=route))
    print("FROZEN",route,flush=True)
    cohorts={}
    for key,people in (("external",HELD_PEOPLE),("native",(25,))):
        groups=[];sources={}
        for p in people:
            if key=="external":a,b,m=get_external(p,cache,prepare)
            else:
                a,am=assemble([("mi",p,2)],cache,prepare);b,bm=assemble([("mi",p,1)],cache,prepare);m={**am,**bm}
            groups.append((a,b));sources.update(m)
        r,ps,au,q,s=evaluate(st,groups);ps["selected"]=ps[route["selected"]].copy()
        result=dict(sources=sources,quality=mt.quality(r),individual_quality=q,calibration=au,
            comparisons=comparisons(r,ps),per_person={})
        for p in people:
            mask=r["person"]==p
            result["per_person"][str(p)]=comparisons(ce.subset(r,mask),{k:v[mask] for k,v in ps.items()})
        lock(out/f"{key}.json",result);np.savez_compressed(out/f"{key}-checkpoint.npz",**r,**s,**{f"cmd_{k}":v for k,v in ps.items()})
        print("HELD",key,mt.quality(r),"baseline",mt.metrics(r,ps["strict"]),"selected",mt.metrics(r,ps["selected"]),flush=True)
        cohorts[key]=result
    lock(out/"aggregate.json",dict(route=route,cohorts={k:{z:v[z] for z in ("quality","calibration","comparisons")} for k,v in cohorts.items()}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.6.0"));p.add_argument("--cache",type=Path,default=Path("data/module_v66/features"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.cache,a.prepare)
