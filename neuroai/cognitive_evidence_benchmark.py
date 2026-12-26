"""v6.5 frozen cross-task study. No raw waveforms or patient outputs in Git."""
import argparse,json
from pathlib import Path
import numpy as np
from . import cognitive_evidence as ce, cognitive_evidence_data as data
from .delayed_intent_benchmark import lock

POLICY=dict(version="6.5.0",release=False,
    fit_mi=tuple((p,d) for p in data.FIT_MI for d in (1,2)),fit_cognitive=tuple((t,p,0) for t in data.SOURCES for p in data.FIT_COG),
    tune=tuple([("mi",p,1) for p in data.TUNE]+[(t,p,0) for t in data.SOURCES for p in data.TUNE]),
    check=tuple([("mi",p,1) for p in data.CHECK]+[(t,p,0) for t in data.SOURCES for p in data.CHECK]),
    held_mi=data.HELD_MI,held_cognitive=tuple((t,p,0) for t in data.HELD_COG for p in data.HELD_COG[t]),
    external=tuple((p,r) for p in data.EXT_PEOPLE for r in data.EXT_RUNS),
    partitions="Disjoint numerical source subject blocks across fit/tune/check/held, no assumption of authenticated identity linkage across native and converted exports. Fit only previous MI dates and new SSVEP/P300 non-target data; tune/check whole other subject blocks. External EEGMMIDB only after freeze.",
    feature="Existing matched 6–30 Hz 2-Hz absolute/relative motor power, coarse local Mu/Beta Laplacian and frontal/central/posterior/occipital contrasts. No EOG or identity/task context input. Common finite row mask.",
    low="Retain, 25% direct standardized weighting, zero-weight direct ablation, zero-weight plus recomputed relative denominator excluding 6–8, fit-only learned weights. Cognitive-trained matched arms and stable motor model. No EEG subtraction. Relative normalization can carry low-band information.",
    weights="Equal classes, negative kind, then participant and record mass. Stable motor contrasts estimated separately across disjoint fit MI date records; nuisance contrast from fit cognitive task records. No held fitting.",
    route="Direct classifier arms and fixed raw-veto, consensus-rescue and hybrid at thresholds .25/.40/.55/.70/.85; tune selects once via paired no-new-risk and per-class window/trial recall nondecrease, per-record trial recall nondecrease and strict gain; same proposal must pass check. Retain fallback is not certified safe.",
    attribution="Exact raw classifier signed feature log-odds contribution vs negative, direct 6–8 standardized mean ablation counterfactual on predicted commands, EOG association only when physically measured. No biological causal source inference.",
    windows="One-second nonoverlapping within MI/SSVEP task intervals; P300 one-second flash-containing windows in event clusters, no overlapping event epochs. External held rest and task-assigned imagery. Serial windows not independent trials.")

def load(task,p,s,cache,prepare=False):
    stem=f"{task}-{p}-{s}";f=cache/f"{stem}.npz";m=cache/f"{stem}.json"
    if f.exists() and m.exists():
        with np.load(f,allow_pickle=False) as a:r={k:a[k] for k in a.files}
        meta=json.loads(m.read_text());return r,meta
    if task=="mi":r,meta=data.motor(p,s,prepare)
    elif task=="external":r,meta=data.external(p,s,prepare=prepare)
    else:r,meta=data.cognitive(task,p,s,prepare=prepare)
    cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,**r);lock(m,meta)
    print("SOURCE",stem,"windows",len(r["y"]),"valid",int(r["valid"].sum()),"events",meta["events"],flush=True)
    return r,meta

def assemble(plan,cache,prepare):
    rows=[];sources={}
    for t,p,s in plan:
        r,m=load(t,p,s,cache,prepare);rows.append(r);sources[f"{t}-{p}-{s}"]=m
    return ce.combine(rows),sources

def partitions():
    fit=[("mi",p,d) for p,d in POLICY["fit_mi"]]+list(POLICY["fit_cognitive"])
    tune=list(POLICY["tune"]);check=list(POLICY["check"]);held=[("mi",p,d) for p,d in POLICY["held_mi"]]+list(POLICY["held_cognitive"])
    ids=[{p for t,p,s in a} for a in (fit,tune,check,held)]
    if any(a&b for i,a in enumerate(ids) for b in ids[i+1:]):raise ValueError("partition participant overlap")
    return fit,tune,check,held

def fingerprint(r):
    out={}
    for d in np.unique(r["domain"]):
        q=r["domain"]==d
        out[str(d)]=dict(records=len(np.unique(r["record"][q])),source_people=len(np.unique(r["person"][q])),windows=int(q.sum()),valid=int((q&r["valid"]).sum()),
            y=[int((q&r["valid"]&(r["y"]==i)).sum()) for i in range(3)])
    return out

def evaluate(st,r,route):
    s,g=st.score(r);z=ce.all_policies(s,g);z["selected"]=z[route].copy()
    out=dict(cohort=fingerprint(r),route=route,comparison={k:ce.compare(r,z["retain"],v) for k,v in z.items()},
        attribution=ce.attribution(r,st.heads["retain"],z["retain"]),per_record={})
    for rec in np.unique(r["record"]):
        q=r["record"]==rec;a=ce.subset(r,q)
        out["per_record"][str(rec)]={k:ce.compare(a,z["retain"][q],v[q]) for k,v in z.items()}
    return out,z,g

def run(out,cache,prepare):
    out.mkdir(parents=True,exist_ok=True);lock(out/"protocol.json",POLICY)
    fit,tune,check,held=partitions()
    # All fitted parameters and routing decisions frozen before held source
    # features are evaluated. Raw source bytes may have been prefetched.
    f,fm=assemble(fit,cache,prepare);st=ce.Study().fit(f)
    t,tm=assemble(tune,cache,prepare);c,cm=assemble(check,cache,prepare)
    ts,tg=st.score(t);cs,cg=st.score(c)
    route,hist=ce.freeze(t,ce.all_policies(ts,tg),c,ce.all_policies(cs,cg))
    lock(out/"freeze.json",dict(fit=fingerprint(f),tune=fingerprint(t),check=fingerprint(c),
        fit_source=fm,tune_source=tm,check_source=cm,model=st.metadata(),route=hist))
    print("FROZEN",hist["proposed"],route,"fit",fingerprint(f),"tune",fingerprint(t),"check",fingerprint(c),flush=True)
    for key,plan in (("held",held),("external",[("external",p,s) for p,s in POLICY["external"]])):
        r,src=assemble(plan,cache,prepare)
        result,z,g=evaluate(st,r,route);result["source"]=src
        lock(out/f"{key}.json",result)
        # Raw-derived numerical features and scores only, no waveform.
        np.savez_compressed(out/f"{key}-checkpoint.npz",**r,gate=g,**{f"score_{k}":v for k,v in z.items()})
        print("HELD",key,result["cohort"],"raw",result["comparison"]["retain"]["metrics"],"selected",result["comparison"]["selected"]["metrics"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.5.0"));p.add_argument("--cache",type=Path,default=Path("data/cognitive_v65/features"));p.add_argument("--prepare",action="store_true")
    a=p.parse_args();run(a.report,a.cache,a.prepare)
