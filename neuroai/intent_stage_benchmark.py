"""Offline predeclared independent-subject and four-date stage experiments."""
import argparse,json
from pathlib import Path
import numpy as np
from . import (intent_stage as s,intent_stage_data as d, temporal_data as t, temporal_deconfound as td,
    temporal_deconfound_benchmark as tb,personal_reliability_data as pd,personal_reliability_benchmark as prev,
    independent_intent as ii,stability as st)
from .independent_intent_benchmark import write
POLICY=dict(version="8.2.0",fit=d.FIT,held=d.HELD,stieger_new=[5,62,48],stieger_policy="smallest four-session native BDF manifest byte totals after excluding v8.1 participants; no performance-based selection",
    temporal="event-defined states, not subjective desire; no task, time or person identifier inference; precursor phase negative controls",
    stage_arms="regularized spatial logistic; paired conditional residual fit using historical nonmotor/rest; no target test tuning",
    forenzo="historical leave-one-person-out days 1-2 fit / date 3 test, target matched, task-block confounded",
    gate="no deployment; same conditioning cue before variable-delay target, different target tones after; instructed or performed action cannot certify deliberate command authorization")

def forenzo_audit(r):
    """Historical sham decomposition; test people already evaluated in v8.1."""
    a,b=r["pre_early"],r["pre_late"];p=r["power"]
    x={"pre_early":td.spatial(a),"pre_late":td.spatial(b),
       "central_sham":td.spatial(b)-td.spatial(a),"nuisance_sham":(b[:,3:]-a[:,3:]).reshape(len(a),20),
       "post_increment":td.spatial(p)-td.spatial(r["reference"]),
       "metadata":np.c_[r["slot"],np.eye(4)[r["target"]-1],r["run"]]}
    valid=np.isfinite(np.c_[*x.values()]).all(1)
    scores={k:np.full(len(a),np.nan) for k in x}
    for person in np.unique(r["person"]):
        tr=(r["person"]!=person)&(r["session"]<3)&valid;te=(r["person"]==person)&(r["session"]==3)&valid
        for k,v in x.items():scores[k][te]=s.Probe().fit(v[tr],r["y"][tr],r["person"][tr]).score(v[te],1)
    out={}
    for cond in ("MI","MIOSA"):
        z=(r["session"]==3)&valid&np.isin(r["task"],[cond,"OSA"])
        entry={}
        for k,v in scores.items():
            pooled=s.binary(r["y"][z],v[z],r["person"][z]);cells=[]
            for person in np.unique(r["person"]):
                vals=[]
                for target in (1,2,3,4):
                    q=z&(r["person"]==person)&(r["target"]==target)
                    metric=s.binary(r["y"][q],v[q],r["person"][q])
                    if metric["auc"] is not None:vals.append(metric["auc"])
                if vals:cells.append(float(np.mean(vals)))
            entry[k]=dict(pooled=pooled,matched_target_auc=float(np.mean(cells)) if cells else None,matched_people=len(cells))
        out[cond]=entry
    # Post-hoc exploratory three-way cognitive/motor/coexistence probe.
    # Already studied people; do not use this for threshold or model selection.
    multi={}
    from sklearn.metrics import balanced_accuracy_score,confusion_matrix
    for arm,v in (("pre_late",x["pre_late"]),("post",td.spatial(r["power"])),("post_increment",x["post_increment"])):
        classes=np.array(["MI","MIOSA","OSA"]);pred=[];actual=[];acc=[]
        for person in np.unique(r["person"]):
            tr=(r["person"]!=person)&(r["session"]<3)&valid;te=(r["person"]==person)&(r["session"]==3)&valid
            h=s.Probe().fit(v[tr],r["task"][tr],r["person"][tr]);score=h.prob(v[te]);y=r["task"][te];z=h.classes[score.argmax(1)]
            pred.extend(z);actual.extend(y);acc.append(float(balanced_accuracy_score(y,z)))
        multi[arm]=dict(classes=classes.tolist(),balanced_accuracy=float(np.mean(acc)),confusion=confusion_matrix(actual,pred,labels=classes).tolist())
    return dict(people=len(set(r["person"])),run_task_oracle="each native run contains a single task; perfect confound, not a held classifier",contrasts=out,
                exploratory_three_way=multi)

def main(out,root,sources,stieger_people):
    # Verify shared v8.1 freeze before new four-date cohort.
    models,heads,fit,prior=prev.frozen()
    last=json.loads(Path("reports/v8.1.0/freeze.json").read_text())
    if prior!=last["prior"]:raise ValueError("legacy prior changed")
    model=td.Evidence().fit([pd.load(pd.ROOT,k)[0] for k in ("sit","forenzo","cmx")])
    if not np.allclose(model.weight,last["stability_weights"],rtol=0,atol=1e-10) or model.training_counts!=last["training_counts"]:raise ValueError("v8.1 weight/training changed")
    freeze=dict(policy=POLICY,prior=prior,weights=model.weight.tolist(),threshold=last["threshold"],training_counts=model.training_counts,requested_sources=sources,stieger_people=stieger_people)
    write(out/"freeze.json",freeze)
    results={};records={}
    for source in sources:
        r,meta=d.load(source,root);a,b=s.split_people(r,d.FIT[source],d.HELD[source])
        z={"gonogo":s.go_analysis,"wairagkar":s.wair_analysis,"moving":s.moving_analysis}[source](a,b)
        results[source]=dict(fit_people=len(d.FIT[source]),held_people=len(d.HELD[source]),fit_trials=len(a["person"]),held_trials=len(b["person"]),
            valid_fit=int(s.complete(a).sum()),valid_held=int(s.complete(b).sum()),metrics=z)
        if source=="gonogo":
            q=b["delay"]>=0;results[source]["held_target_delay_seconds"]=[float(b["delay"][q].min()),float(b["delay"][q].max())]
        records[source]=meta
    r,meta=t.load("forenzo2d");audit=forenzo_audit(r)
    stieger=None
    if stieger_people:
        if not set(stieger_people)<=set(POLICY["stieger_new"]) or set(stieger_people)&{60,39}:raise ValueError("not independent")
        # All included participants must have all four source records; missing
        # acquisition cannot be replaced on performance grounds.
        saved=t.PEOPLE["stieger"]
        try:
            t.PEOPLE["stieger"]=tuple(stieger_people);r,meta=t.load("stieger",root)
        finally:t.PEOPLE["stieger"]=saved
        parts=tb.all_parts(r,model,models,heads)
        stieger=tb.summarize(parts,last["threshold"]);records["stieger"]=meta
    report=dict(freeze=freeze,results=results,forenzo_historical=audit,stieger=stieger,records=records,
        new_source_exclusions=d.SOURCE_EXCLUSIONS,gate=dict(qualified=False,new_commands=0,reason=POLICY["gate"]))
    write(out/"report.json",report)
    for k,v in results.items():
        print(k,v["fit_trials"],v["held_trials"],v["valid_held"],{j:round(x["auc"],3) if x.get("auc") is not None else x.get("balanced_accuracy",None) for j,x in v["metrics"].items()},flush=True)
    if stieger:print("stieger",stieger["people"],{k:round(v["auc"],3) for k,v in stieger["metrics"].items()},stieger["selection"],stieger["routes"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=d.ROOT);p.add_argument("--out",type=Path,default=Path("reports/v8.2.0"));p.add_argument("--sources",nargs="*",choices=tuple(d.VERSIONS),default=list(d.VERSIONS));p.add_argument("--stieger",nargs="*",type=int,default=POLICY["stieger_new"]);a=p.parse_args();main(a.out,a.root,a.sources,a.stieger)
