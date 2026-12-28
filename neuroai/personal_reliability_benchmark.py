"""Frozen v7.8 comparator and participant-specific v7.9 profiles.

New held outcomes never select parameters, thresholds, or calibration budgets.
All counts are descriptive proposed motor labels, not commands.
"""
import argparse
from pathlib import Path
import numpy as np
from . import (personal_reliability as pr,personal_reliability_data as data,
    evidence_reliability as er,evidence_reliability_benchmark as eb,evidence_reliability_data as ed,
    coexistence as co,coexistence_data as cd,coexistence_benchmark as cb,
    independent_intent as ii,independent_intent_data as dd,independent_intent_benchmark as old,
    orthogonal_intent as oi,support_alignment as sa,physio_trajectory_data as td)

POLICY=dict(version="7.9.0",base_fit=eb.POLICY["base_fit"],base_cal=eb.POLICY["base_cal"],
    witness_fit=eb.FIT,threshold_development=dict(historical=eb.CAL,v78_held=eb.POLICY["new_hold"]),
    new_hold=dict(sit=data.NEW_SIT,forenzo=data.NEW_FORENZO,cmx=data.NEW_CMX),budgets=pr.BUDGETS,arms=pr.ARMS,
    personal="whole earlier trials per class, task-stratified round robin, fixed anchored logistic; 2-fold out-of-trial spatial predictions on early fit; no later labels",
    candidate="unchanged legacy nonmotor/unknown and frozen relative motor route; never revoke previous labels",
    selection="predeclared grid, independent historical people; 12 valid negative candidate windows from >=2 people, zero new negative, >0 recovery; no netting",
    strict="no verified identical-stimulus randomized independent mixed-task protocol or continuous nonmotor safety evidence; offline only",
    risk="no operational risk evaluation or command promotion")

def frozen():
    f,_=cd.load(cd.FIT);fc,_=cd.load(cd.CAL)
    h=[old.load(k,v,dd.CACHE) for k,v in dd.FIT.items()];hc=[old.load(k,v,dd.CACHE) for k,v in dd.TUNE.items()]
    relative=sa.RelativeSupport("shape","motor",1.).fit(f,h);absolute=sa.RelativeSupport("absolute","motor",1.).fit(f,h)
    for v in (relative,absolute):
        if not v.calibrate([(fc,fc["y"]),*[(t,t["y"]) for t in hc]]):raise ValueError("base calibration")
    legacy=co.StateSupport().fit(f)
    if not legacy.calibrate(fc):raise ValueError("state calibration")
    base=oi.Detector("specific").fit(td.concat(h));models=(legacy,relative,absolute,base)
    fit=[eb.scores(eb.cohorts(d,p,ed.ROOT),*models) for d,p in eb.FIT.items()]
    b=eb.combine(fit);r=b["r"]
    heads={ "rank":er.Witness("rank").fit(r,b["X"],b["candidate"]),
        "counter":er.Witness("counter").fit(r,b["counter"],b["candidate"]),
        "metadata":er.Witness("control").fit(r,b["metadata"],b["candidate"]),
        "pre":er.Witness("control").fit(r,b["pre"],b["candidate"]),
        "shuffle":er.Witness("control").fit(r,b["X"],b["candidate"],b["shuffle"])}
    ids=set().union(*(set(er.keys(x)) for x in [f,fc,*h,*hc,r]))
    dump=dict(legacy=legacy.dump(),relative=relative.dump(),absolute=absolute.dump(),base=base.dump(),heads={k:v.dump() for k,v in heads.items()})
    return models,heads,ids,dump

def partition(r):
    d=r["domain"][0]
    if d=="sit":return ii.subset(r,r["run"]<3),ii.subset(r,r["run"]>=3)
    if d=="forenzo":return ii.subset(r,r["session"]==1),ii.subset(r,r["session"]==2)
    if d=="cmx":
        last=np.max(r["session"]);return ii.subset(r,r["session"]<last),ii.subset(r,r["session"]==last)
    return old.split(r)

def legacy_v78(early,held,models,heads):
    """Original 10-per-class shared witness comparator on the same later data."""
    legacy,relative,absolute,base=models;d=early["domain"][0]
    if d=="sit":early=ii.subset(early,early["run"]<2)
    elif d=="forenzo":early=ii.subset(early,early["run"]==0)
    elif d=="cmx":early=ii.subset(early,early["session"]==1)
    b,_=base.adapt(early,10);shared=base.score(held);personal=base.score(held,b)
    x=er.rank_features(held,relative,absolute,shared,personal);n=er.counter_features(held)
    rank=heads["rank"].score(x);counter=heads["counter"].score(n)
    return rank,counter,personal

def compute(r,models,heads):
    a,t=partition(r);legacy=models[0].route(t)[0];relative=models[1].route(t)[0]
    result=dict(r=t,candidate=er.candidates(legacy,relative),legacy=legacy,budgets={})
    for b in pr.BUDGETS:
        rows=[]
        for p in np.unique(t["person"]):
            c=ii.subset(a,a["person"]==p);h=ii.subset(t,t["person"]==p)
            v=pr.fit_person(c,h,models,heads,b);rows.append((p,v))
        # t was loaded by participant; enforce assembly index order explicitly.
        z={k:np.full(len(t["y"]),np.nan) for k in ("shared","personal","shared_rank","shared_counter","rank","local_counter","conditional_counter")}
        z["controls"]={k:np.full(len(t["y"]),np.nan) for k in ("metadata","pre","shuffle")};z["profiles"]={}
        for p,v in rows:
            q=t["person"]==p
            assert np.array_equal(result["candidate"][q],v["candidate"])
            for k in list(z)[:7]:z[k][q]=v[k]
            for k in z["controls"]:z["controls"][k][q]=v["controls"][k]
            z["profiles"][f"{t['domain'][q][0]}:{p}"]=v["profile"]
        result["budgets"][str(b)]=z
    result["v78_rank"]=np.full(len(t["y"]),np.nan);result["v78_counter"]=result["v78_rank"].copy();result["v78_personal"]=result["v78_rank"].copy()
    for p in np.unique(t["person"]):
        q=t["person"]==p;u,v,w=legacy_v78(ii.subset(a,a["person"]==p),ii.subset(t,q),models,heads)
        result["v78_rank"][q]=u;result["v78_counter"][q]=v;result["v78_personal"][q]=w
    return result

def combine(rows):
    r=td.concat([{k:v for k,v in a["r"].items() if k!="target"} for a in rows])
    result=dict(r=r,budgets={})
    for k in ("candidate","legacy","v78_rank","v78_counter","v78_personal"):result[k]=np.concatenate([a[k] for a in rows])
    for b in pr.BUDGETS:
        bb=[a["budgets"][str(b)] for a in rows];z={k:np.concatenate([a[k] for a in bb]) for k in ("shared","personal","shared_rank","shared_counter","rank","local_counter","conditional_counter")}
        z["controls"]={k:np.concatenate([a["controls"][k] for a in bb]) for k in ("metadata","pre","shuffle")}
        z["profiles"]={k:v for a in bb for k,v in a["profiles"].items()};result["budgets"][str(b)]=z
    return result

def controls(r,scores):
    if "target" in r:return cb.metrics(r,scores)
    if r["domain"][0]=="cmx":return eb.profile_auc(r,scores)
    return ii.comparable(r,scores)

def suppression(r,c,z):
    """Counter-only comparison on the exact same true/false candidates at .5.
    Does not presume cognitive activity itself is a nonmotor signal."""
    out={};y=r["y"];a=z["shared_counter"];b=z["local_counter"];d=z["conditional_counter"]
    for k in np.unique(r["task"]):
        q=c&(r["task"]==k)&np.isfinite(a)&np.isfinite(b)&np.isfinite(d)
        out[str(k)]=dict(available=int(q.sum()),positive=int((q&(y==1)).sum()),negative=int((q&(y==0)).sum()),
            shared_veto=int((q&(a>.5)).sum()),local_veto=int((q&(b>.5)).sum()),conditional_veto=int((q&(d>.5)).sum()),
            shared_to_cond_pass=int((q&(a>.5)&(d<=.5)).sum()),shared_to_cond_veto=int((q&(a<=.5)&(d>.5)).sum()),
            median_shared=float(np.median(a[q])) if q.any() else None,median_local=float(np.median(b[q])) if q.any() else None,median_conditional=float(np.median(d[q])) if q.any() else None)
    return out

def summary(a,choices):
    r=a["r"];y=r["y"];c=a["candidate"];legacy=a["legacy"]
    v78=er.select_additions(c,a["v78_rank"],a["v78_counter"],.7,.5)
    out=dict(candidate=er.transition(y,c,c,legacy),v78=er.transition(y,c,v78,legacy),budgets={})
    # Same held identities across budgets, with explicit full-budget coverage.
    for b in pr.BUDGETS:
        z=a["budgets"][str(b)];q=np.isfinite(z["rank"])&np.isfinite(z["local_counter"])&np.isfinite(z["conditional_counter"])
        rank_scores=dict(shared=z["shared"],personal=z["personal"],shared_rank=z["shared_rank"],
            rank=z["rank"],counter=1-z["local_counter"],conditional=1-z["conditional_counter"],
            fusion=z["rank"]*(1-z["conditional_counter"]))
        metrics=er.candidate_auc(r,c,rank_scores)
        control=er.candidate_auc(r,c,{**rank_scores,**z["controls"]})
        # Whole-window lightweight score comparison includes shared fallback
        # for unavailable profiles; separate matched available-only analysis.
        all_scores=dict(shared=z["shared"],personal=z["personal"],v78_personal=a["v78_personal"])
        full=controls(r,all_scores)
        local=controls(r,{**all_scores,"local_rank":z["rank"],"conditional_fusion":z["rank"]*(1-z["conditional_counter"]),**z["controls"]})
        row=dict(profile_count=len(z["profiles"]),profiles=z["profiles"],complete_profiles=sum(v["rank"] and v["counter"] and v["conditional"] for v in z["profiles"].values()),
            available_windows=int(q.sum()),ranking=metrics,controls=control,spatial_all_window_auc=full,local_all_window_auc=local,
            suppression=suppression(r,c,z),arms={})
        for arm in pr.ARMS:
            s,t=pr.arm_scores(z,arm);choice=choices[str(b)][arm];accepted=pr.apply(c,s,t,choice)
            fixed=er.select_additions(c,s,t,.7,.5);explore=er.select_additions(c,s,t,.5,.5)
            row["arms"][arm]=dict(frozen=er.transition(y,c,accepted,legacy),fixed_v78_cut=er.transition(y,c,fixed,legacy),
              exploratory=er.transition(y,c,explore,legacy),trials=er.trial_audit(r,c,accepted),people=er.person_audit(r,c,accepted,legacy))
        out["budgets"][str(b)]=row
    return out

def run(out,root):
    models,heads,fit_ids,prior=frozen()
    dev=[compute(eb.cohorts(d,p,ed.ROOT),models,heads) for d,p in eb.CAL.items()]
    for d in ("sit","forenzo","cmx"):
        x,_=ed.load(ed.ROOT,d);dev.append(compute(x,models,heads))
    merged=combine(dev);dev_ids=set(er.keys(merged["r"]))
    if fit_ids&dev_ids:raise ValueError("witness fit overlaps threshold people")
    choices={};grids={}
    for b in pr.BUDGETS:
        choices[str(b)]={};grids[str(b)]={};z=merged["budgets"][str(b)]
        for arm in pr.ARMS:
            rank,counter=pr.arm_scores(z,arm);choice,grid=pr.choose(merged["r"],merged["candidate"],rank,counter,fit_ids)
            choices[str(b)][arm]=choice;grids[str(b)][arm]=grid
    # Freeze before loading any final held features.
    old.write(out/"freeze.json",dict(policy=POLICY,prior=prior,choices=choices,grids=grids))
    results={};records={};new=[]
    for d in ("sit","forenzo","cmx"):
        x,m=data.load(root,d)
        if (fit_ids|dev_ids)&set(er.keys(x)):raise ValueError("held identity overlap")
        a=compute(x,models,heads);new.append(a);results[d]=summary(a,choices);records[d]=m
    all_held=summary(combine(new),choices)
    passes={str(b):{k:all_held["budgets"][str(b)]["arms"][k]["frozen"]["newly_motor_negative"]==0 and all_held["budgets"][str(b)]["arms"][k]["frozen"]["recovered_positive"]>0 for k in pr.ARMS} for b in pr.BUDGETS}
    report=dict(policy=POLICY,choices=choices,development=summary(merged,choices),held=results,combined=all_held,records=records,
        gate=dict(qualified=False,strict_protocol=False,reason="No randomized identically rendered MI/cognition trials; no operational long nonmotor evidence."),
        risk=dict(evaluated=False,new_commands=0,offline_observed_constraint=passes))
    old.write(out/"report.json",report)
    print("FROZEN CUTS",choices,flush=True)
    for name,z in [("all",all_held),*results.items()]:
        print(name,"v78",z["v78"],flush=True)
        for b,v in z["budgets"].items():
            print(name,b,"profiles",v["complete_profiles"],v["profile_count"],"accepted",{
              a:(m["frozen"]["recovered_positive"],m["frozen"]["newly_motor_negative"],m["fixed_v78_cut"]["recovered_positive"],m["fixed_v78_cut"]["newly_motor_negative"]) for a,m in v["arms"].items()},flush=True)
            print("candidate_AUC",{k:x["auc"] for k,x in v["ranking"]["metrics"].items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v7.9.0"));p.add_argument("--root",type=Path,default=data.ROOT);a=p.parse_args();run(a.out,a.root)
