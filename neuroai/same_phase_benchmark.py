"""v6.9 predeclared source fit, historical tuning/check, independent held evaluation."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from . import same_phase as sp,same_phase_data as sd,baseline_reliability as br
from . import baseline_reliability_benchmark as v68,rhythm_alignment_benchmark as prev
from . import rhythm_alignment as ra,cognitive_evidence as ce,module_transfer as old
from .delayed_intent_benchmark import lock

# New native dataset: one fit subject, one tune, one confirm, three never used
# in fitting or threshold selection. Only earlier date may fit personal profile.
FIT_NATIVE=(1,0)
TUNE_NATIVE=(2,);CHECK_NATIVE=(3,);HELD_NATIVE=(4,5,6)
TUNE_EXTERNAL=(84,85);CHECK_EXTERNAL=(86,87);HELD_EXTERNAL=(88,89,90,91)
EXT_EARLY=(4,6);EXT_VALID=(8,10);EXT_TEST=(12,14)
# Both target and non-target active runs are present in each split.
GRID=tuple(itertools.product((.50,.55,.60,.65),(.52,.55,.60,.65),(.50,.55,.60,.65)))
POLICY=dict(version="6.9.0",operational_promotion=False,source_baseline=prev.FIT,
            phase_source_fit=[("external",p,r) for p in (94,95,96,97) for r in (4,6,8,10,12,14)]+[("scherer",*FIT_NATIVE)],
            native_tune=TUNE_NATIVE,native_check=CHECK_NATIVE,native_held=HELD_NATIVE,
            external_tune=TUNE_EXTERNAL,external_check=CHECK_EXTERNAL,external_held=HELD_EXTERNAL,
            external_splits=[EXT_EARLY,EXT_VALID,EXT_TEST],personal_budget=sp.BUDGET,
            phase_coverage_min=sp.MIN_COVERAGE,phase_coverage_gap_max=sp.MAX_GAP,minimum_groups=sp.MIN_GROUPS,minimum_gain=sp.MIN_GAIN,
            native="Original Scherer2015 MAT, exact source class dictionary, two dates. First date earlier 60% whole trial groups fit, later 40% validation; second date held. +3 to +7s native marker-relative windows; identical timing across tasks. Reference is measured preceding 2s, not assumed clean rest. Right hand target; feet competing MI; word/subtraction/navigation actual nonmotor. Distinct cue content is a remaining confound.",
            external="EEGMMIDB same-phase active unilateral vs bilateral/feet MI, separate task runs; competing MI is NOT ordinary cognition. All rest windows retained in risk. Runs not proven different dates.",
            quality="Independent mean plausibility and measured ref-pair difference upper-tail robust bounds from earlier active task history; no future data. Relative scores only on joint support, no switching per window. Phase and class used for training weight, validation coverage and held diagnostic only, never neural score inputs.",
            selection="Per-person earlier validation common-support within-person within-phase AUROC, paired coverage by class/phase >=75%, gap <=.15; relative requires >=.025 gain vs source and personal abs and stable central Mu/Beta sign. Cognitive absolute/focal two-class shrinkage profile; validation no new non-target support or lost hand support at .5. Missing evidence abstains.",
            risk="Matched v6.7 source strict comparator. Predeclared paired rescue threshold grid on tune, independent confirmation, zero added false/wrong window and trials, zero lost correct window and trials, positive gain. Selected fallback if not qualified. No hardware output. Held all windows scored after freeze.",
            exclusions="Source integrity or missing recordings only; no score-based exclusion/substitution. If native fit unavailable do not silently replace with held subject.",
            grid=GRID)

def common(rows):
    keys=set.intersection(*(set(r) for r in rows));return {k:np.concatenate([a[k] for a in rows]) for k in sorted(keys)}

class SourceIntegrityError(Exception):
    pass

def assemble(task,p,runs,cache,prepare=False,native=False):
    rows=[];meta={}
    for s in runs:
        try:r,m=sd.load(task,p,s,cache,prepare)
        except (FileNotFoundError,ValueError,OSError,KeyError) as ex:raise SourceIntegrityError(f"{task}-{p}-{s}: {type(ex).__name__}: {ex}") from ex
        rows.append(r);meta[f"{task}-{p}-{s}"]=m
    return common(rows),meta

def get(st,models,task,p,cache,prepare=False):
    if task=="scherer":
        a,am=assemble(task,p,(0,),cache,prepare);e,v=sp.prior_split(a)
        r,rm=assemble(task,p,(1,),cache,prepare)
        meta={**am,**rm}
    else:
        e,em=assemble(task,p,EXT_EARLY,cache,prepare);v,vm=assemble(task,p,EXT_VALID,cache,prepare)
        r,rm=assemble(task,p,EXT_TEST,cache,prepare);meta={**em,**vm,**rm}
    s,a=sp.predict(st,models,e,v,r)
    return r,s,a,meta

def command(s,route=None):
    base=ra.strict(dict(motor=s["motor_source"],direction=s["direction"],cognitive=s["cognitive_source"]))
    if route is None:return base,base.copy()
    cand=ra.candidate(dict(motor=s["motor_selected"],direction=s["direction"],cognitive=s["cognitive_selected"]),*route)
    return base,old.rescue(base,cand)

def cognitive_counts(r,s):
    out={}
    for m,v in s.items():
        if not m.startswith("cognitive_") or m in ("cognitive_source","cognitive_same_head"):continue
        base=s["cognitive_same_head"] if m in ("cognitive_negative_only","cognitive_clamp") else s["cognitive_source"]
        q=np.isfinite(base)&np.isfinite(v);by={}
        for k in np.unique(r["kind"]):
            z=q&(r["kind"]==k)
            by[str(k)]=dict(common=int(z.sum()),source=int((z&(base>=.5)).sum()),candidate=int((z&(v>=.5)).sum()),
               added=int((z&(v>=.5)&(base<.5)).sum()),lost=int((z&(v<.5)&(base>=.5)).sum()))
        out[m]=by
    return out

def summary(r,s,route=None):
    b,c=command(s,route)
    motor={k:sp.matched_phase(r,s["motor_source"],a) for k,a in s.items() if k.startswith("motor_") and k!="motor_source"}
    cognitive={k:sp.matched_phase(r,s["cognitive_same_head" if k in ("cognitive_negative_only","cognitive_clamp") else "cognitive_source"],a) for k,a in s.items() if k.startswith("cognitive_") and k not in ("cognitive_source","cognitive_same_head")}
    return dict(windows=len(r["y"]),active_windows=int(sp.active(r).sum()),kinds={str(k):int((r["kind"]==k).sum()) for k in np.unique(r["kind"])},
                motor=motor,cognitive=cognitive,cognitive_support=cognitive_counts(r,s),
                risk=ra.compare(r,b,c),illustrative_risk=ra.compare(r,b,command(s,(.55,.55,.50))[1]))

def reduced(r):
    return {k:r[k] for k in ("y","kind","record","trial","person","domain","session","start","phase")}

def cohort(st,models,entries,newcache,historycache,prepare=False,allow_exclusions=False):
    rows=[];scores=[];per={};sources={};excluded={}
    for task,p,new in entries:
        key=f"{task}-{p}"
        try:
            r,s,a,m=get(st,models,task,p,newcache if new else historycache,prepare and new)
        except SourceIntegrityError as ex:
            if not allow_exclusions:raise
            excluded[key]=f"{type(ex).__name__}: {ex}";print("EXCLUSION",key,excluded[key],flush=True);continue
        rows.append(reduced(r));scores.append(s);per[key]=dict(selection=a,metrics=summary(r,s));sources.update(m)
        print("PERSON",key,len(r["y"]),a["motor"]["choice"],a["cognitive"]["choice"],per[key]["metrics"]["motor"]["motor_selected"]["auc"],flush=True)
    if not rows:return None,None,dict(excluded=excluded)
    r=common(rows);s={k:np.concatenate([a[k] for a in scores]) for k in scores[0]}
    return r,s,dict(per_person=per,sources=sources,excluded=excluded)

def route(r,s):
    results=[]
    for t in GRID:
        a,b=command(s,t);y=r["y"];new=int(((b>0)&(b!=y)&(b!=a)).sum());gain=int(((b==y)&(y>0)&(b!=a)).sum())
        ok=new==0 and gain>0 and ra.compare(r,a,b)["pass_risk"]
        results.append(dict(thresholds=list(t),new_errors=new,gained_correct=gain,pass_risk=bool(ok)))
    passed=[z for z in results if z["pass_risk"]]
    return max(passed,key=lambda z:(z["gained_correct"],sum(z["thresholds"]))) if passed else None,results

def leeuwis_audit(cache):
    rows=[]
    for p in range(1,7):
        r,_=assemble("leeuwis",p,(2,3),cache);rows.append(r)
    r=common(rows);y=r["y"]>0
    q=np.isfinite(r["event_motor"]).all(1)
    return dict(windows=len(y),phase_only_auc=ra.auc(y,(r["phase"]>=0).astype(float)),
                availability_only_auc=ra.auc(y,q.astype(float)),available_by_class=[int((q&~y).sum()),int((q&y).sum())],
                class_n=[int((~y).sum()),int(y.sum())],same_phase_metric=sp.matched_phase(r,q.astype(float),q.astype(float)),
                note="Retrospective v6.8 held-now-history; no phase with target and negative. Not a valid motor-vs-nonmotor same-phase experiment.")

def run(out,oldcache,historycache,newcache,prepare=False,history_only=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    base,meta=prev.assemble(prev.FIT,oldcache,False);st=ra.Study().fit(base)
    phasefit=ce.subset(base,(base["domain"]=="external")&sp.active(base))
    native,nm=assemble("scherer",1,(0,),newcache,prepare)
    fit=common([phasefit,native]);models=sp.fit(fit);print("FIT",len(base["y"]),len(fit["y"]),flush=True)
    lee=leeuwis_audit(historycache);lock(out/"leeuwis-shortcut.json",lee)
    t,ts,ta=cohort(st,models,[("scherer",p,True) for p in TUNE_NATIVE]+[("external",p,False) for p in TUNE_EXTERNAL],newcache,historycache,prepare)
    c,cs,ca=cohort(st,models,[("scherer",p,True) for p in CHECK_NATIVE]+[("external",p,False) for p in CHECK_EXTERNAL],newcache,historycache,prepare)
    proposal,grid=route(t,ts);chk=summary(c,cs,proposal["thresholds"] if proposal else None)
    selected=proposal["thresholds"] if proposal and chk["risk"]["pass_risk"] else None
    freeze=dict(source_fit_windows=len(base["y"]),phase_fit_windows=len(fit["y"]),baseline_sources=meta,native_fit=nm,
                models={f"{m}:{k}":v.metadata() for (m,k),v in models.items()},
                tune=dict(ta,metrics=summary(t,ts,proposal["thresholds"] if proposal else None)),
                check=dict(ca,metrics=chk),grid=grid,proposal=proposal,selected_route=selected)
    lock(out/"freeze.json",freeze);print("FROZEN",selected,flush=True)
    if history_only:return
    results={}
    for name,entries in [("scherer",[("scherer",p,True) for p in HELD_NATIVE]),("external",[("external",p,True) for p in HELD_EXTERNAL])]:
        r,s,a=cohort(st,models,entries,newcache,historycache,prepare,allow_exclusions=True)
        if r is None:results[name]=a;continue
        m=summary(r,s,selected);m.update(a);lock(out/f"{name}.json",m)
        b,cmd=command(s,selected);np.savez_compressed(out/f"{name}-scores.npz",**r,**s,baseline_command=b,selected_command=cmd)
        results[name]={k:v for k,v in m.items() if k not in ("sources","per_person")}
        print("HELD",name,m["windows"],m["motor"]["motor_selected"]["auc"],flush=True)
    lock(out/"aggregate.json",dict(route=selected,held=results,leeuwis=lee))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.9.0"));p.add_argument("--old-cache",type=Path,default=Path("data/rhythm_v67/features"));p.add_argument("--history-cache",type=Path,default=Path("data/baseline_v68/features"));p.add_argument("--cache",type=Path,default=Path("data/phase_v69/features"));p.add_argument("--prepare",action="store_true");p.add_argument("--history-only",action="store_true")
    a=p.parse_args();run(a.report,a.old_cache,a.history_cache,a.cache,a.prepare,a.history_only)
