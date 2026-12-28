"""v7.1 chronological, source-locked matched-batch benchmark. Research only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import spatial_contrast as sc, spatial_contrast_data as data
from . import physio_trajectory as pt, physio_trajectory_data as td, physio_trajectory_benchmark as prior
from . import rhythm_alignment as ra, rhythm_alignment_benchmark as oldbench
from .cognitive_evidence import subset
from .delayed_intent_benchmark import lock

FIT={"scherer":(1,2,4,5,7,8),"bnci":(2,3,5,6)}
TUNE={"scherer":(3,),"bnci":(7,)}
CHECK={"scherer":(6,),"bnci":(8,)}
HISTORICAL_REPLAY={"scherer":(9,)}
HELD={"zhou":(1,2,3,4)}
RISK_CONTROLS=("pre","metadata",*(f"perm_{s}" for s in sc.SEEDS))
POLICY=dict(version="7.1.0",fit=FIT,tune=TUNE,check=CHECK,historical_replay=HISTORICAL_REPLAY,held=HELD,
    partitions="Scherer six historical fit people (including old v7.0 held 7/8, now historical), true run-based early first-date calibration and validation, date two for historical tune/check/replay. BNCI same-run historical fit/tune/check (both dates for fit, first three/last three runs on date one for personal calibration/validation). New Zhou all four people: first recorded session run0 calibration, run1 validation, later sessions 1 and 2 locked test. No held result selects or trains shared parameters.",
    source_clock="Scherer [5,9)s trial-relative after different symbols vanish; reference [1,3)s pre-symbol fixation. BNCI v7.0 [0,4)s relative to arrow cue. Zhou [1,5)s cue-relative; arrow remains visible and individual pre-cue reference includes prior rest/preparation. Physical 9 sensorimotor and O1/O2. Run gaps and source annotations verified; actual partial Zhou blocks retained. No invented trials.",
    source_exclusion="EEGMMIDB active tasks assigned by run cannot identify within-run hand-vs-feet; excluded from v7.1 fitting and inference. Zhou three classes only; no ordinary cognition claim for Zhou. No cross-dataset pooling of cognitive labels.",
    controls="Whole trial permutation inside verified batch, three fixed seeds. For personal candidate also permute labeled calibration trial identities; same feature family nulls. Pre-only matched spatial features, metadata-only phase/slot/reference availability and quality proxy. Occipital O1/O2 separate visual-area negative control, not required common support for primary controls. No event code/cue IDs in neural or metadata model. Matched group/phase macro AUROC; exact shared finite support and at least 3 trials per class/stratum. No significance or causal claim.",
    personalization="At most first 10 positive and 10 negative whole trials per head, balanced task round robin before quality; OAS covariance of trial-level residual with ridge; shrink toward fixed source. Choose among spatial contrast/local/relative shared or personal only using earlier validation >=.025 gain vs shared contrast, adequate common coverage. Absolute comparator not a selectable route.",
    gate="Each supported person-date on both historical tune and confirmation: same common support as all pre/metadata/permuted controls, >=.55 AUROC and >=.025 above every control, >=75% per-class coverage and gap <=15pp, >=4 eligible strata. Missing valid dates fail. Before risk evaluation also require an independently verified same-stimulus motor/nonmotor interventional design: none of these sources provides it. Post-symbol fixation is partial control only. No risk grid if prerequisite fails. No operating defaults changed.",
    cue_identification={"scherer":"same post-symbol fixation display, previous task-specific symbols; not same randomized cue identity",
    "bnci":"same timing, task-specific arrows/tongue cue", "zhou":"same timing, direction-specific arrows remain visible"},
    same_stimulus_randomized_motor_vs_cognitive=False, permutation_seeds=sc.SEEDS, budget=sc.BUDGET)

def assemble(plan,cache,oldcache,zhou_root,prepare):
    rows=[];meta={}
    for domain,people in plan.items():
        for p in people:
            for day in (0,1):
                r,m=data.cached(domain,p,day,cache=cache,oldcache=oldcache,zhou_root=zhou_root,prepare=prepare)
                rows.append(r);meta[f"{domain}-{p}-{day}"]=m
    return td.concat(rows),meta

def rows_for(d,p,day,cache,oldcache,zhou_root,prepare):
    runs=(0,1) if d=="zhou" else (None,)
    a=[];meta={}
    for run in runs:
        r,m=data.cached(d,p,day,run,cache,oldcache,zhou_root,prepare)
        a.append(r);meta[f"{d}-{p}-{day}-{run}"]=m
    return td.concat(a),meta

def split(d,p,cache,oldcache,zhou_root,prepare):
    first,m=rows_for(d,p,0,cache,oldcache,zhou_root,prepare)
    if d=="scherer":q=first["trial"]<100  # exactly four of source-verified 25-trial runs
    elif d=="bnci":q=first["trial"]<600
    elif d=="zhou":q=np.char.endswith(first["record"],"-0")
    else:raise ValueError(d)
    a=subset(first,q);v=subset(first,~q)
    if not len(a["y"]) or not len(v["y"]) or set(a["record"])&set(v["record"]):raise ValueError("non-disjoint early run split")
    rows=[]
    for day in ((1,2) if d=="zhou" else (1,)):
        r,mm=rows_for(d,p,day,cache,oldcache,zhou_root,prepare);rows.append(r);m.update(mm)
    t=td.concat(rows)
    if set(first["record"])&set(t["record"]):raise ValueError("date leak")
    return a,v,t,m

def fit_models(r):
    models={}
    for h in sc.HEADS:
        for m in (*sc.MODES,*sc.CONTROLS):
            if m=="posterior":
                q,y=sc.eligibility(r,h);q &= np.isfinite(sc.features(r,m)).all(1)
                if len(np.unique(y[sc.balanced(r,q,y)>0]))!=2:continue
            models[(h,m)]=sc.Head(h,m).fit(r)
    nulls={}
    for seed in sc.SEEDS:
        pr=sc.permute(r,seed)
        nulls[seed]={(h,m):sc.Head(h,m).fit(pr) for h in sc.HEADS for m in sc.MODES}
    return models,nulls

def pack(models):return {f"{h}:{m}":v.dump() for (h,m),v in models.items()}
def unpack(d):
    return {tuple(k.split(":")):sc.Head.restore(*k.split(":"),v) for k,v in d.items()}

def cohort(plan,models,nulls,cache,oldcache,zhou_root,prepare,st,legacy_v70):
    rows=[];scores=[];sources={};choices={}
    for d,people in plan.items():
        for p in people:
            a,v,t,m=split(d,p,cache,oldcache,zhou_root,prepare)
            scs,decision=sc.scores(models,nulls,a,v,t)
            scs["base_command"],scs["legacy_motor"],scs["legacy_direction"]=prior.base(st,t)
            for h in sc.HEADS:scs[f"{h}_v70_shared"]=legacy_v70[h].predict(t)
            rows.append(t);scores.append(scs);sources.update(m);choices[f"{d}-{p}"]=decision
            print("COHORT",d,p,len(t["y"]),{h:v["choice"] for h,v in decision.items()},flush=True)
    r=td.concat(rows);s={k:np.concatenate([v[k] for v in scores]) for k in scores[0]}
    return r,s,dict(sources=sources,choices=choices)

def main_scores(s,h):
    return {k:s[f"{h}_{k}"] for k in ("selected","absolute_shared","contrast_shared","pre","metadata",*(f"perm_{seed}" for seed in sc.SEEDS),"v70_shared")}

def diagnostics(r,s):
    result=dict(windows=len(r["y"]),tasks={str(x):int((r["task"]==x).sum()) for x in np.unique(r["task"])},heads={},pairs={},
        baseline=ra.stats(r,s["base_command"]),people=len(set(zip(r["domain"],r["person"]))),
        subject_dates=len(set(zip(r["domain"],r["person"],r["session"]))),
        recordings=len(np.unique(r["record"])),batches=len(np.unique(r["batch"])))
    for h in sc.HEADS:
        main=sc.audit(r,main_scores(s,h),h)
        comparison=sc.audit(r,{"absolute":s[f"{h}_absolute_shared"],"contrast":s[f"{h}_contrast_shared"],"local":s[f"{h}_local_shared"],
            "personal_contrast":s[f"{h}_contrast_personal"],"personal_local":s[f"{h}_local_personal"]},h)
        relative=sc.audit(r,{"absolute":s[f"{h}_absolute_shared"],"relative":s[f"{h}_relative_shared"],"personal_relative":s[f"{h}_relative_personal"]},h)
        posterior=sc.audit(r,{"selected":s[f"{h}_selected"],"posterior":s[f"{h}_posterior"]},h)
        result["heads"][h]=dict(primary=main,passes_controls=sc.gate(main),same_support_spatial=comparison,relative=relative,visual_control=posterior,
            full_support_selected=sc.audit(r,{"selected":s[f"{h}_selected"]},h))
    pairs=(("right","left"),("right","feet"),("left","feet"),("right","word"),("right","subtraction"),("right","navigation"))
    for h,k in pairs:
        result["pairs"][f"{h}_vs_{k}"]=sc.audit(r,main_scores(s,h),h,(h,k))
    for task in pt.COG:
        result["pairs"][f"motor_vs_{task}"]=sc.audit(r,main_scores(s,"motor"),"motor",("left","right","feet",task))
    # Actual label mixing versus each fixed permutation; single-class blocks may not change.
    result["null_change_fraction"]={str(seed):float((sc.permute(r,seed)["task"]!=r["task"]).mean()) for seed in sc.SEEDS}
    # Macro by participant/date of paired spatial log-power changes, not a source-localization claim.
    delta=r["current"]-r["reference"];phys={}
    for task in ("left","right","feet",*pt.COG):
        q=(r["task"]==task)&np.isfinite(delta[:,3:6]).all((1,2))
        if not q.any():continue
        sign=sc.central_contrasts(delta);values=[]
        for d,p,day in sorted(set(zip(r["domain"][q],r["person"][q],r["session"][q]))):
            z=q&(r["domain"]==d)&(r["person"]==p)&(r["session"]==day)
            values.append(sign[z].mean(0))
        phys[task]=dict(n=int(q.sum()),subject_dates=len(values),mu_lateral=float(np.mean(values,0)[1]),mu_midline=float(np.mean(values,0)[6]),
            beta_lateral=float(np.mean(values,0)[3:5].mean()),beta_midline=float(np.mean(values,0)[8:10].mean()))
    result["physiology"]=phys
    return result

def summaries_by_domain(r,s):
    return {str(d):diagnostics(subset(r,r["domain"]==d),{k:v[r["domain"]==d] for k,v in s.items()}) for d in np.unique(r["domain"])}

def historical_gate(tune,check):
    by={}
    for h in sc.HEADS:
        # Cognition only native Scherer. Left not present in Scherer; other heads must pass both relevant sources.
        domains=("scherer",) if h=="motor" else ("bnci",) if h=="left" else ("scherer","bnci")
        by[h]={d:{stage:bool(reports[d]["heads"][h]["passes_controls"]) for stage,reports in (("tune",tune),("check",check))} for d in domains}
    evidence=all(v for h in by.values() for d in h.values() for v in d.values())
    return dict(by_head=by,evidence_pass=evidence,same_stimulus_verified=POLICY["same_stimulus_randomized_motor_vs_cognitive"],
        risk_allowed=bool(evidence and POLICY["same_stimulus_randomized_motor_vs_cognitive"]))

def public(obj):
    if isinstance(obj,dict):return {k:public(v) for k,v in obj.items() if k not in ("date_details","choices","sources")}
    if isinstance(obj,list):return [public(v) for v in obj]
    return obj

def old_baselines(oldcache,prev):
    old,meta=oldbench.assemble(oldbench.FIT,oldcache,False)
    st=ra.Study().fit(old)
    prior_freeze=json.loads(Path(prev).read_text())
    v70={h:pt.Head.restore(h,"absolute",prior_freeze["models"][f"{h}:absolute"]) for h in sc.HEADS}
    return st,meta,v70,hashlib.sha256(Path(prev).read_bytes()).hexdigest()

def write_scores(out,name,r,s,summary,meta):
    lock(out/f"{name}.json",dict(summary=summary,**meta))
    np.savez_compressed(out/f"{name}-scores.npz",**{k:r[k] for k in ("y","task","kind","record","batch","trial","person","domain","session","phase")},**s)

def run_history(out,cache,oldcache,zhou_root,legacycache,prev,prepare):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    r,source=assemble(FIT,cache,oldcache,zhou_root,prepare)
    models,nulls=fit_models(r)
    st,legacy_source,v70,v70_sha=old_baselines(legacycache,prev)
    ar,as_,am=cohort(TUNE,models,nulls,cache,oldcache,zhou_root,prepare,st,v70)
    br,bs,bm=cohort(CHECK,models,nulls,cache,oldcache,zhou_root,prepare,st,v70)
    tune=summaries_by_domain(ar,as_);check=summaries_by_domain(br,bs)
    evidence=historical_gate(tune,check)
    route=None;grid=None;confirmation=None
    if evidence["risk_allowed"]:
        proposal,grid=prior.choose_route(ar,as_)
        if proposal:
            confirmation=ra.compare(br,bs["base_command"],prior.candidate(bs,proposal["route"]))
            if confirmation["pass_risk"]:route=proposal["route"]
    write_scores(out,"tune",ar,as_,tune,am);write_scores(out,"check",br,bs,check,bm)
    freeze=dict(models=pack(models),nulls={str(s):pack(m) for s,m in nulls.items()},sources=source,legacy_sources=legacy_source,
        v70_sha=v70_sha,fit_windows=len(r["y"]),fit_tasks={str(x):int((r["task"]==x).sum()) for x in np.unique(r["task"])},
        fit_support={f"{h}:{m}":v.n for (h,m),v in models.items()},gate=evidence,route=route,grid=grid,confirmation=confirmation)
    lock(out/"freeze.json",freeze)
    print("FROZEN",freeze["fit_windows"],evidence,"route",route,flush=True)

def run_held(out,cache,oldcache,zhou_root,legacycache,prev,prepare):
    if json.loads((out/"protocol.json").read_text())!=json.loads(json.dumps(POLICY)):raise ValueError("protocol mismatch")
    f=out/"freeze.json";before=hashlib.sha256(f.read_bytes()).hexdigest();d=json.loads(f.read_text())
    models=unpack(d["models"]);nulls={int(k):unpack(v) for k,v in d["nulls"].items()}
    st,legacy_source,v70,sha=old_baselines(legacycache,prev)
    if json.loads(json.dumps(legacy_source))!=d["legacy_sources"] or sha!=d["v70_sha"]:raise ValueError("legacy comparator changed")
    results={}
    for name,plan in (("historical_replay",HISTORICAL_REPLAY),("zhou_held",HELD)):
        r,s,m=cohort(plan,models,nulls,cache,oldcache,zhou_root,prepare,st,v70)
        a=diagnostics(r,s)
        relevant=("hand","left","right","feet") if name=="zhou_held" else ("hand","right","feet","motor")
        held_pass=all(a["heads"][h]["passes_controls"] for h in relevant)
        a["risk_evaluation"]=dict(evaluated=False,reason="Historical discrimination/cue prerequisites failed; no candidate risk comparison.")
        if d["route"] is not None and held_pass and d["gate"]["risk_allowed"]:
            a["risk_evaluation"]=dict(evaluated=True,comparison=ra.compare(r,s["base_command"],prior.candidate(s,d["route"])))
        elif d["gate"]["risk_allowed"]:
            a["risk_evaluation"]["reason"]="No history-confirmed route or held discrimination prerequisite failed."
        a["selection_counts"]={h:{c:sum(v[h]["choice"]==c for v in m["choices"].values()) for c in sorted({v[h]["choice"] for v in m["choices"].values()})} for h in sc.HEADS}
        write_scores(out,name,r,s,a,m);results[name]=a
        print("HELD",name,a["windows"],{h:a["heads"][h]["primary"]["auc"] for h in sc.HEADS},flush=True)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=before:raise ValueError("freeze changed during held evaluation")
    historical={s:json.loads((out/f"{s}.json").read_text())["summary"] for s in ("tune","check")}
    lock(out/"aggregate.json",public(dict(version="7.1.0",fit_windows=d["fit_windows"],fit_tasks=d["fit_tasks"],fit_support=d["fit_support"],gate=d["gate"],route=d["route"],historical=historical,held=results)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--report",type=Path,default=Path("reports/v7.1.0"))
    p.add_argument("--cache",type=Path,default=data.CACHE)
    p.add_argument("--old-cache",type=Path,default=td.CACHE)
    p.add_argument("--zhou-root",type=Path,default=data.ZHOU_ROOT)
    p.add_argument("--legacy-cache",type=Path,default=Path("data/rhythm_v67/features"))
    p.add_argument("--v70-freeze",type=Path,default=Path("reports/v7.0.0/freeze.json"))
    p.add_argument("--prepare",action="store_true")
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--history-only",action="store_true");g.add_argument("--held-only",action="store_true")
    a=p.parse_args();fn=run_history if a.history_only else run_held
    fn(a.report,a.cache,a.old_cache,a.zhou_root,a.legacy_cache,a.v70_freeze,a.prepare)
