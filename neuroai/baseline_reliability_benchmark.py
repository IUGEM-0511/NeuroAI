"""v6.8 chronological personal selection; independently frozen risk audit."""
import argparse,json,itertools,time
from pathlib import Path
import numpy as np
from . import baseline_reliability as br, baseline_reliability_data as bd
from . import rhythm_alignment as ra, rhythm_alignment_benchmark as previous, cognitive_evidence as ce
from . import module_transfer as old
from .delayed_intent_benchmark import lock

TUNE=[("dreyer",p,(1,),(2,),(3,4)) for p in (1,2)]+[("external",p,(4,6),(8,),(10,12,14)) for p in (80,81)]
CHECK=[("dreyer",p,(1,),(2,),(3,4)) for p in (3,4)]+[("external",p,(4,6),(8,),(10,12,14)) for p in (82,83)]
TUNE_COG=[(t,3) for t in ("ssvep","p300")]
CHECK_COG=[(t,9) for t in ("ssvep","p300")]
HELD={"dreyer":[("dreyer",p,(1,),(2,),(3,4)) for p in range(5,13)],
      "external":[("external",p,(4,6),(8,),(10,12,14)) for p in range(84,88)],
      "leeuwis":[("leeuwis",p,(0,),(1,),(2,3)) for p in range(1,7)]}
HELD_COG=[("p300",p) for p in (12,13)]
GRID=tuple(itertools.product((.50,.55,.60,.65),(.52,.55,.60,.65),(.50,.55,.60)))
POLICY=dict(version="6.8.0",release=False,fit=previous.FIT,tune=TUNE,check=CHECK,tune_cognitive=TUNE_COG,
 check_cognitive=CHECK_COG,held=HELD,held_cog=HELD_COG,
 personal_budget=br.BUDGET,minimum_groups=br.MIN_GROUPS,minimum_gain=br.MIN_GAIN,minimum_coverage=br.MIN_COVERAGE,reference_max_robust_distance=br.MAX_DISTANCE,minimum_effect=br.MIN_EFFECT,
 reference="Reconstruct true preceding log-power mean from absolute minus relative feature; compare to earlier whole nonmotor groups median and 1.4826*MAD floor .30 in central 8–12 and 14–28 Hz. Both means must be plausible and agree for hybrid. Not a clean-rest guarantee. Direct reference-pair difference audited on fresh sources only.",
 personal_selection="Fit earlier whole runs only, validation on subsequent run; choose source or abs/rolling/event/hybrid 10-group profile via trial/condition mean paired AUC gain >=.03 on same support, >=75% usable windows; relative modes also require >=.03 gain vs personal absolute on common raw support and stable signed Mu or Beta effect. No subsequent refit. Window fallback to source absolute. No held labels in routing.",
 cognitive="Native negative-only logit shift fixed within a head. One-sided clamp diagnostic; source command gate retained; missing physical montage stays unavailable.",
 risk="Grid tuned on earlier held-now-historical people, confirmed on second historical block before held scoring. Paired rescue-only, no new wrong/false windows or complete trials, no lost correct, strict gain both. Freeze fallback otherwise. No operational promotion. All recorded decision windows retained.",
 leeuwis="NEMAR nm000327/v1.0.0 250 Hz g.Nautilus. Concatenated epochs, EDGE boundaries respected; two precue proxy windows and four later MI windows. Missing P3/P4/O1/O2 means no cognitive head; motor scores only, commands abstain.",
 grid=GRID,exclusions="Source integrity/clock/label failures only, logged without replacement; no scores used to exclude participants.")

def assemble(task,p,runs,cache,new=False,prepare=False):
    rows=[];sources={}
    for run in runs:
        if new:r,m=bd.load(task,p,run,cache,prepare)
        else:r,m=previous.rd.load(task,p,run,cache,False)
        rows.append(r);sources[f"{task}-{p}-{run}"]=m
    return ce.combine(rows),sources

def score_motion(st,entry,cache,new=False,prepare=False):
    task,p,early,validation,test=entry
    a,am=assemble(task,p,early,cache,new,prepare)
    v,vm=assemble(task,p,validation,cache,new,prepare)
    r,rm=assemble(task,p,test,cache,new,prepare)
    s,audit=br.predict(st,a,v,r)
    return r,s,audit,{**am,**vm,**rm}

def score_cog(st,entry,cache,new=False,prepare=False):
    t,p=entry
    a,am=assemble(t,p,(0,),cache,new,prepare);r,rm=assemble(t,p,(1,),cache,new,prepare)
    br.chronological(a,r)
    source,adapt,clamp,cog=br.cognitive(st,r,a)
    base=br.source_stage(st,r,"motor")
    s=dict(motor_source=base,motor_selected=base,**{"motor_"+m:base.copy() for m in br.MODES},
           **{"valid_"+m:np.zeros(len(base),bool) for m in br.MODES},
           direction=br.source_stage(st,r,"direction"),cognitive_source=br.source_stage(st,r,"cognitive"),
           cog_source=source,cog_personal=adapt,cog_clamped=clamp)
    return r,s,dict(choice="source",cognitive=cog),{**am,**rm}

def command(r,s,thresholds=None):
    a=dict(motor=s["motor_source"],direction=s["direction"],cognitive=s["cognitive_source"])
    base=ra.strict(a)
    if thresholds is None:return base,base.copy()
    # Cognitive change is an ablation only; no missing module is imputed.
    candidate=ra.candidate(dict(a,motor=s["motor_selected"]),*thresholds)
    return base,old.rescue(base,candidate)

def evaluate(r,s,route=None):
    a,b=command(r,s,route)
    _,illustrative=command(r,s,(.55,.55,.50))
    out=dict(windows=len(r["y"]),hand=int((r["y"]>0).sum()),negatives=int((r["y"]==0).sum()),
       group_auc={m:br.paired_auc(r,s["motor_source"],s["motor_"+m]) for m in (*br.MODES,"selected")},
       quality={m:int(s["valid_"+m].sum()) for m in br.MODES},cognitive=br.cognitive_metrics(r,s),
       risk=ra.compare(r,a,b),illustrative_risk=ra.compare(r,a,illustrative))
    return out

def availability_audit(r,s):
    """Descriptive held-label availability screen, never a routing input.
    A mode available only during target tasks can create a phase shortcut.
    """
    out={}
    for m in br.MODES:
        q=np.asarray(s["valid_"+m],bool)
        out[m]={str(k):dict(n=int((r["kind"]==k).sum()),available=int((q&(r["kind"]==k)).sum())) for k in np.unique(r["kind"])}
    return out

def reduced(r):return {k:r[k] for k in ("y","kind","record","trial","person","domain","session","start")}

def cohort(st,plan,cog,cache,new=False,prepare=False):
    rows=[];scores=[];audit={};src={};excluded={};per={}
    for fn,entries in ((score_motion,plan),(score_cog,cog)):
        for entry in entries:
            name=f"{entry[0]}-{entry[1]}"
            try:r,s,a,m=fn(st,entry,cache,new,prepare)
            except (ValueError,FileNotFoundError,OSError,KeyError) as e:
                if not new:raise
                excluded[name]=f"{type(e).__name__}: {e}";print("EXCLUSION",name,excluded[name],flush=True);continue
            rows.append(reduced(r));scores.append(s);audit[name]=a;src.update(m);per[name]=evaluate(r,s)
            print("PERSON",name,len(r["y"]),a["choice"],per[name]["group_auc"]["selected"],flush=True)
    if not rows:return None,None,dict(excluded=excluded)
    rr=ce.combine(rows);ss={k:np.concatenate([s[k] for s in scores]) for k in scores[0]}
    return rr,ss,dict(audit=audit,sources=src,excluded=excluded,per_person=per)

def select(r,s):
    grid=[]
    for t in GRID:
        a,b=command(r,s,t);y=r["y"]
        new=int(((b>0)&(b!=y)&(b!=a)).sum());gain=int(((b==y)&(y>0)&(a!=y)).sum())
        passed=ra.compare(r,a,b)["pass_risk"] if new==0 and gain else False
        grid.append(dict(thresholds=list(t),new_errors=new,gained_correct=gain,pass_risk=bool(passed)))
    allowed=[v for v in grid if v["pass_risk"]]
    return max(allowed,key=lambda v:(v["gained_correct"],sum(v["thresholds"]))) if allowed else None,grid

def run(out,oldcache,newcache,prepare=False,history_only=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    fit,fm=previous.assemble(previous.FIT,oldcache,False);st=ra.Study().fit(fit)
    print("FIT",len(fit["y"]),flush=True)
    t,ts,ta=cohort(st,TUNE,TUNE_COG,oldcache)
    c,cs,ca=cohort(st,CHECK,CHECK_COG,oldcache)
    p,grid=select(t,ts);chk=evaluate(c,cs,p["thresholds"] if p else None)
    route=p["thresholds"] if p and chk["risk"]["pass_risk"] else None
    freeze=dict(fit_windows=len(fit["y"]),fit_sources=fm,models={f"{m}:{k}":h.metadata() for (m,k),h in st.heads.items()},
          tune=dict(ta,metrics=evaluate(t,ts,p["thresholds"] if p else None)),tune_grid=grid,
          check=dict(ca,metrics=chk),proposal=p,selected_route=route)
    lock(out/"freeze.json",freeze);print("FROZEN",route,flush=True)
    if history_only:return
    results={};availability={}
    for name,plan,cp in [(n,p,[]) for n,p in HELD.items()]+[("cognitive",[],HELD_COG)]:
        r,s,a=cohort(st,plan,cp,newcache,True,prepare)
        if r is None:results[name]=a;continue
        m=evaluate(r,s,route);m.update(a)
        availability[name]=availability_audit(r,s)
        lock(out/f"{name}.json",m)
        b,cmd=command(r,s,route)
        np.savez_compressed(out/f"{name}-scores.npz",**r,**s,baseline_command=b,selected_command=cmd)
        results[name]={k:v for k,v in m.items() if k not in ("sources","audit","per_person")}
        print("HELD",name,m["windows"],m["group_auc"]["selected"],m["risk"]["gained_correct"],flush=True)
    lock(out/"aggregate.json",dict(route=route,held=results))
    lock(out/"availability.json",availability)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.8.0"));p.add_argument("--old-cache",type=Path,default=Path("data/rhythm_v67/features"));p.add_argument("--cache",type=Path,default=Path("data/baseline_v68/features"));p.add_argument("--prepare",action="store_true");p.add_argument("--history-only",action="store_true")
    a=p.parse_args();run(a.report,a.old_cache,a.cache,a.prepare,a.history_only)
