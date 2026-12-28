"""Independent, chronological temporal evidence comparison. No held-data tuning."""
import argparse,json
from pathlib import Path
import numpy as np
from . import (temporal_deconfound as td,temporal_data as data,stability_data as sd,
    personal_reliability_data as pd, personal_reliability_benchmark as prev,
    stability as st,stability_benchmark as sb,independent_intent as ii,
    evidence_reliability as er,personal_reliability as pr)
from .independent_intent_benchmark import write
POLICY=dict(version="8.1.0",train="v7.9 historical participants only",development="v8.0 cohort final dates; all selection frozen before new scoring",
    new={"forenzo2d":[21,22,23],"stieger":[60,39]},historical_replication={"netbci":[1,2,3]},
    dates="first date training, two distinct dates monitoring, fourth date test; three-date participants cannot admit adaptive route",
    arm="predeclared invariant conditional residual, autonomous calibration nondefault",threshold="historical zero added negatives, >=12 nonmotor windows from >=2 participants; diagnostic only",
    strict_gate="requires randomized identical cues/conditions and independent negative controls; sources here not eligible",
    negative_controls="pre-only, nuisance increment, participant-level permuted whole-trial targets; paired pre-to-pre sham where physically available; not causal evidence")

def all_parts(r,model,legacy,heads,adaptive=True):
    return [one(p,model,legacy,heads,adaptive) for p in td.persons(r)]
def one(r,model,legacy,heads,adaptive):
    sessions=np.unique(r["session"]);early=ii.subset(r,r["session"]==sessions[0]);held=ii.subset(r,r["session"]==sessions[-1])
    monitors=[ii.subset(r,r["session"]==s) for s in sessions[1:-1]]
    for a in [early,*monitors]:pr.check_partitions(a,held)
    h=model.heads["invariant"]
    profile,info,first=td.date_selection(early,monitors,h) if adaptive else td.date_selection(early,[],h)
    scores=model.scores(held);scores["two_date"]=profile.score(h.vectors(held));scores["one_date"]=first.score(h.vectors(held))
    # Keep v8 autonomous selection as comparator, not default. Three-date
    # v8 algorithm has one date monitoring; four-date uses first monitor.
    if monitors:
        p,m=st.selection(early,monitors[0],legacy[3]);scores["v80_autonomous"]=p.score(legacy[3].vectors(held),m["calibrated"])
    # Reproduce earlier personalized pre/metadata controls on the
    # identical first-date budget and untouched last-date support.
    ctrl=pr.fit_person(early,held,legacy,heads,10)
    scores.update({"v80_pre_personal":ctrl["controls"]["pre"],"v80_metadata_personal":ctrl["controls"]["metadata"],"v80_shuffle_personal":ctrl["controls"]["shuffle"],"v79_spatial10":ctrl["personal"]})
    old=legacy[0].route(held)[0]==1
    # Descriptive date agreement after decisions are frozen, never used to fit
    # or stop calibration. Estimate class effects for each arm separately.
    effects={}
    for name in ("pre","delta","invariant"):
        h0=model.heads[name];v=[]
        for x in [early,*monitors,held]:
            v.append(st.effect(x,h0.vectors(x),np.ones(len(x["y"]),bool)))
        effects[name]={}
        for j in range(1,len(v)):
            g=st.agreement(v[0],v[j]);effects[name][f"{sessions[0]}->{sessions[j]}"]=None if g is None else float(g.mean())
    return dict(r=held,scores=scores,legacy=old,info=info,dates=sessions.tolist(),effects=effects)

def summarize(parts,choice):
    metrics={};per={};tot={};matched={};paired={};selection={};coexist={}
    for a in parts:
        r=a["r"];y=r["y"];old=a["legacy"];s=a["scores"];key=str(er.keys(r)[0])
        # Use identical complete paired trials for primary arms.
        common=np.logical_and.reduce([np.isfinite(s[k]) for k in td.ARMS])
        m={k:st.metrics(r,np.where(common,v,np.nan)) for k,v in s.items()}
        pair={}
        for k in ("sham","late"):
            if k not in s:continue
            q=common&np.isfinite(s[k]);pair[k]={j:st.metrics(r,np.where(q,s[j],np.nan)) for j in ("invariant",k)}
            for j,e in pair[k].items():
                if e["auc"] is not None:paired.setdefault(k,{}).setdefault(j,[]).append(e["auc"])
        cond=sb.matched_targets(r,s)
        for c,arms in cond.items():
            for k,v in arms.items():
                if v["auc"] is not None:matched.setdefault(c,{}).setdefault(k,[]).append(v["auc"])
        add=np.zeros(len(y),bool) if choice is None else (~old)&common&(s["invariant"]>=choice["cut"])
        routes={k:sb.label_counts(y,v,old) for k,v in dict(legacy=old,increment_direct=common&(s["invariant"]>=.5),exploratory_additive=old|add).items()}
        for k,v in routes.items():
            d=tot.setdefault(k,{n:0 for n in v})
            for n,x in v.items():d[n]+=x
        for k,v in m.items():
            if v["auc"] is not None:metrics.setdefault(k,[]).append(v)
        for task in np.unique(r["task"]):
            q=(r["task"]==task)&common
            if q.any():
                d=coexist.setdefault(str(task),{"eligible":0,"accepted":0})
                d["eligible"]+=int(q.sum());d["accepted"]+=int((q&(s["invariant"]>=.5)).sum())
        info=a["info"];selection[info["reason"]]=selection.get(info["reason"],0)+1
        per[key]=dict(metrics=m,paired=pair,matched=cond,routes=routes,selection=info,dates=a["dates"],date_effect_agreement=a["effects"],windows=len(y),valid=int(common.sum()))
    return dict(people=len(parts),metrics={k:{**{n:float(np.mean([v[n] for v in z])) for n in ("auc","brier","false_positive","recall")},"people":len(z)} for k,z in metrics.items()},
        paired={k:{j:dict(auc=float(np.mean(z)),people=len(z)) for j,z in v.items()} for k,v in paired.items()},matched={c:{k:dict(auc=float(np.mean(z)),people=len(z)) for k,z in v.items()} for c,v in matched.items()},
        selection=selection,routes=tot,task_acceptance=coexist,per_person=per)

def main(out,root,sources):
    models,heads,fit,prior=prev.frozen()
    if prior!=json.loads(Path("reports/v8.0.0/freeze.json").read_text())["prior"]:raise ValueError("prior changed")
    train=[pd.load(pd.ROOT,d)[0] for d in ("sit","forenzo","cmx")]
    model=td.Evidence().fit(train)
    dev=[sd.load(d)[0] for d in sd.PEOPLE];development=[a for r in dev for a in all_parts(r,model,models,heads,False)]
    threshold,grid=sb.choose_additive([dict(a,scores={"adaptive":a["scores"]["invariant"]}) for a in development])
    freeze=dict(policy=POLICY,prior=prior,training_counts=model.training_counts,context_counts=model.context_counts,stability_weights=model.weight.tolist(),threshold=threshold,grid=grid)
    write(out/"freeze.json",freeze)
    # Fail if same source family person occurs in shared fitting/development.
    def family(x):return {str(k).replace("forenzo2d:","forenzo:") for k in x}
    used=family(fit)|set().union(*(family(er.keys(r)) for r in [*train,*dev]))
    new={};historical={};records={}
    for source in sources:
        r,meta=data.load(source,root)
        if source!="netbci" and family(er.keys(r))&used:raise ValueError("held subject overlap")
        parts=all_parts(r,model,models,heads)
        (historical if source=="netbci" else new)[source]=parts;records[source]=meta
    report=dict(policy=POLICY,freeze=freeze,development=summarize(development,threshold),
          held={d:summarize(p,threshold) for d,p in new.items()},historical={d:summarize(p,threshold) for d,p in historical.items()},
          combined=summarize([a for p in new.values() for a in p],threshold),records=records,source_exclusions=data.SOURCE_EXCLUSIONS,
          gate=dict(qualified=False,reason="No randomized identical-cue motor/nonmotor source; pre-to-pre control not necessarily pre-cue. No risk admission.",new_commands=0))
    write(out/"report.json",report)
    print("cutoff",threshold,"train",model.training_counts,"contexts",model.context_counts,flush=True)
    for k,v in {**report["held"],**report["historical"],"development":report["development"]}.items():
        print(k,{n:(round(m["auc"],3),m["people"]) for n,m in v["metrics"].items()},v["selection"],v["routes"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=data.ROOT);p.add_argument("--out",type=Path,default=Path("reports/v8.1.0"));p.add_argument("--sources",nargs="+",choices=tuple(data.PEOPLE),default=list(data.PEOPLE));a=p.parse_args();main(a.out,a.root,a.sources)
