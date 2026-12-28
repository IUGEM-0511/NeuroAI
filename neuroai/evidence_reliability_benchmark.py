"""v7.8 conditional reliability, held source and negative-control audit.

Fit, threshold-selection and new held people disjoint (domain-qualified).
All decisions below are descriptive proposed *labels*, not device commands.
"""
import argparse
from pathlib import Path
import numpy as np
from . import (evidence_reliability as er,evidence_reliability_data as ed,
    support_alignment as sa,support_alignment_data as sd,
    coexistence as co,coexistence_data as cd,coexistence_benchmark as cb,
    independent_intent as ii,independent_intent_data as dd,
    independent_intent_benchmark as old,orthogonal_intent as oi,physio_trajectory_data as td)

FIT=dict(forenzo=cd.HELD,sit=(21,22,23,24),scherer=(6,))
CAL=dict(forenzo=sd.NEW_FORENZO,sit=(13,14,15,25,26,27,28),scherer=(9,),lowcost=old.POLICY["lowcost"])
POLICY=dict(version="7.8.0",base_fit=dict(forenzo=cd.FIT,**dd.FIT),base_cal=dict(forenzo=cd.CAL,**dd.TUNE),
    witness_fit=FIT,threshold_cal=CAL,new_hold=dict(sit=ed.NEW_SIT,forenzo=ed.NEW_FORENZO,cmx=ed.NEW_CMX),
    base="reproduce v7.7 shape-1 and matched absolute-1, legacy frozen state route and original specific lightweight spatial baseline",
    candidate="legacy<=0 and frozen relative binary=1; never remove previous labels",
    personal="earlier record(s), 10 labeled whole trials/class, retain original spatial shrinkage; no held labels",
    rank="EEG score/distance agreement; counter independent frontal/parietal absolute differences and spectral shape; same witness fit identities, not statistical independence",
    thresholds="predeclared grid, zero newly motor-negative on independent calibration, positive recovery required; equal-person recovery/tie-break",
    controls="metadata/pre-reference/shuffled complete labels. Candidate-conditioned AUC not population accuracy.",
    strict="Forenzo blocked tasks, Triana cue content differs, CMx7 differently rendered auditory cues and blocked tasks; no strict randomized identical-stimulus evidence",
    risk="no operational risk evaluation, no command promotion")

def cohorts(d,people,root):
    if d=="forenzo":
        root=sd.ROOT/"forenzo" if set(people)==set(sd.NEW_FORENZO) else cd.CACHE
        return cd.load(people,root,cd.HISTORICAL)[0]
    if d=="sit":
        a=[p for p in people if p in sd.NEW_SIT];b=[p for p in people if p not in sd.NEW_SIT];rows=[]
        if a:
            r,_=sd.load_s();rows.append(ii.subset(r,np.isin(r["person"],a)))
        if b:rows.append(old.load(d,b,dd.CACHE))
        return td.concat(rows)
    return old.load(d,people,dd.CACHE)

def partition(r):
    if r["domain"][0] in ("forenzo","cmx"):
        return ii.subset(r,r["session"]==1),ii.subset(r,r["session"]==2)
    return old.split(r)

def scores(r,legacy,relative,absolute,base):
    early,held=partition(r);personal=np.full(len(held["y"]),np.nan)
    shared=base.score(held);personal_meta={}
    for p in np.unique(held["person"]):
        c=ii.subset(early,early["person"]==p);q=held["person"]==p
        profile,counts=base.adapt(c,10)
        personal[q]=base.score(ii.subset(held,q),profile)
        personal_meta[str(p)]=dict(accepted=profile is not None,counts=counts)
    a=legacy.route(held)[0];b=relative.route(held)[0]
    rp,rd=relative.raw(held);ap,ad=absolute.raw(held)
    c=er.candidates(a,b)
    X=er.rank_features(held,relative,absolute,shared,personal)
    counter=er.counter_features(held)
    # Never use these controls as evidence or in deployment.
    meta=ii.features(held,"metadata")
    pre=ii.features(held,"pre")
    if np.isin(held["domain"],["forenzo"]).all():
        shuffle=cb.permute_runs(held,7801)["y"]
    elif np.isin(held["domain"],["cmx"]).all():
        shuffle=held["y"].copy() # explicitly not used for fit (blocked)
    else:shuffle=ii.permute_trials(held,7801)
    return dict(r=held,legacy=a,relative=b,candidate=c,X=X,counter=counter,metadata=meta,pre=pre,shuffle=shuffle,
       rel_score=rp[:,1],abs_score=ap[:,1],shared=shared,personal=personal,info=personal_meta,
       unsupported=sa.discordance(ad,absolute.cut,rd,relative.cut))

def combine(parts):
    # Forenzo contains target metadata, which is not a model feature.
    r=td.concat([{k:v for k,v in a["r"].items() if k!="target"} for a in parts])
    result={"r":r,"info":{f"{a['r']['domain'][0]}:{p}":v for a in parts for p,v in a["info"].items()}}
    for k in ("legacy","relative","candidate","X","counter","metadata","pre","shuffle","rel_score","abs_score","shared","personal","unsupported"):
        result[k]=np.concatenate([a[k] for a in parts])
    return result

def score_heads(a,heads):
    r=heads["rank"].score(a["X"]);c=heads["counter"].score(a["counter"])
    return dict(rank=r,counter=c,combined=r*(1-c),metadata=heads["metadata"].score(a["metadata"]),
        pre=heads["pre"].score(a["pre"]),shuffle=heads["shuffle"].score(a["X"]))

def profile_auc(r,scores):
    """CMx7 across separate task runs within participant/date, not mixed-run."""
    from sklearn.metrics import roc_auc_score
    p=er.keys(r);y=r["y"];common=np.logical_and.reduce([np.isfinite(x) for x in scores.values()])
    result={}
    for n,x in scores.items():
        per={}
        for k in np.unique(p):
            q=(p==k)&common
            if min((q&(y==0)).sum(),(q&(y==1)).sum())>=3:per[k]=float(roc_auc_score(y[q],x[q]))
        result[n]=dict(auc=float(np.mean(list(per.values()))) if per else None,people=len(per),person_auc=per,paired=int(common.sum()),total=len(y))
    return result

def summarize(a,heads,chosen,rank_choice):
    r=a["r"];s=score_heads(a,heads);c=a["candidate"]
    rank=s["rank"];veto=s["counter"];y=r["y"]
    def apply(choice,only=False):
        return er.select_additions(c,rank,np.zeros_like(veto) if only else veto,
            None if choice is None else choice["rank"],None if choice is None else choice["veto"])
    conservative=apply(chosen);rank_only=apply(rank_choice,True)
    fixed=er.select_additions(c,rank,veto,.5,.5)
    rank_fixed=er.select_additions(c,rank,np.zeros_like(veto),.5,1.)
    audit=dict(all_candidates=er.transition(y,c,c,a["legacy"]),rank_only=er.transition(y,c,rank_only,a["legacy"]),
      constrained=er.transition(y,c,conservative,a["legacy"]),fixed_exploratory=er.transition(y,c,fixed,a["legacy"]),
      fixed_rank_only=er.transition(y,c,rank_fixed,a["legacy"]),
      trials=er.trial_audit(r,c,conservative),person=er.person_audit(r,c,conservative,a["legacy"]),task=er.false_audit(r,c,rank,veto,a["rel_score"]))
    rank_scores=dict(relative=a["rel_score"],absolute=a["abs_score"],original=a["shared"],personal=a["personal"],
        rank=rank,counter=1-veto,combined=s["combined"],metadata=s["metadata"],pre=s["pre"],shuffle=s["shuffle"])
    # Main ranking evaluation excludes missing controls only in the control comparison.
    ranking=er.candidate_auc(r,c,{k:v for k,v in rank_scores.items() if k not in ("metadata","pre","shuffle")})
    controls=er.candidate_auc(r,c,rank_scores)
    # Original and relative evidence for both complete and conflicting conditions.
    compare={k:rank_scores[k] for k in ("relative","absolute","original","personal","rank","combined","metadata","pre","shuffle")}
    primary=cb.metrics(r,compare) if "target" in r else (profile_auc(r,compare) if r["domain"][0]=="cmx" else ii.comparable(r,compare))
    # Distinct false additions from aligned support; distances do not prove causal device offset.
    q=c&(y==0);offset={str(k):int((q&(a["unsupported"]==k)).sum()) for k in np.unique(a["unsupported"])}
    return dict(audit=audit,candidate_ranking=ranking,negative_controls=controls,all_window_auc=primary,offset_diagnostic_false_candidates=offset,personal_profiles=a["info"],
        risk=dict(evaluated=False,new_commands=0),strict_gate=False)

def run(out,root):
    f,_=cd.load(cd.FIT);fcal,_=cd.load(cd.CAL)
    h=[old.load(k,v,dd.CACHE) for k,v in dd.FIT.items()];hc=[old.load(k,v,dd.CACHE) for k,v in dd.TUNE.items()]
    # Exact prior selected arm frozen by v7.7; do not re-select after new data.
    relative=sa.RelativeSupport("shape","motor",1.).fit(f,h)
    absolute=sa.RelativeSupport("absolute","motor",1.).fit(f,h)
    for t in (relative,absolute):
        if not t.calibrate([(fcal,fcal["y"]),*[(x,x["y"]) for x in hc]]):raise ValueError("base calibration failed")
    legacy=co.StateSupport().fit(f)
    if not legacy.calibrate(fcal):raise ValueError("legacy calibration")
    base=oi.Detector("specific").fit(td.concat(h))
    models=(legacy,relative,absolute,base)
    # Preceding partitions only adapt personal lightweight spatial head; witness
    # training is on previous *later* partition and separate identities.
    fit=[scores(cohorts(d,p,root),*models) for d,p in FIT.items()]
    cal=[scores(cohorts(d,p,root),*models) for d,p in CAL.items()]
    b=combine(fit);k=combine(cal);r=b["r"]
    base_ids={(d,int(p)) for data in [f,fcal,*h,*hc] for d,p in zip(data["domain"],data["person"])}
    ids=lambda z:{(d,int(p)) for d,p in zip(z["domain"],z["person"])}
    if base_ids&ids(r) or base_ids&ids(k["r"]) or ids(r)&ids(k["r"]):raise ValueError("split overlap")
    heads={
        "rank":er.Witness("rank").fit(r,b["X"],b["candidate"]),
        "counter":er.Witness("counter").fit(r,b["counter"],b["candidate"]),
        "metadata":er.Witness("control").fit(r,b["metadata"],b["candidate"]),
        "pre":er.Witness("control").fit(r,b["pre"],b["candidate"]),
        "shuffle":er.Witness("control").fit(r,b["X"],b["candidate"],b["shuffle"])}
    q=score_heads(k,heads);chosen,grid=er.choose_cutoffs(k["r"],k["candidate"],q["rank"],q["counter"],heads["rank"].fit_people)
    rank_choice,rank_grid=er.choose_cutoffs(k["r"],k["candidate"],q["rank"],np.zeros_like(q["counter"]),heads["rank"].fit_people,True)
    old.write(out/"freeze.json",dict(policy=POLICY,base=base.dump(),legacy=legacy.dump(),relative=relative.dump(),absolute=absolute.dump(),
        heads={n:v.dump() for n,v in heads.items()},chosen=chosen,rank_only_choice=rank_choice,grid=grid,rank_grid=rank_grid))
    # No new held labels read before model and cutoff freeze.
    train_ids=base_ids|ids(r)|ids(k["r"]);results={};meta={}
    for source in ("sit","forenzo","cmx"):
        new,m=ed.load(root,source)
        if train_ids&ids(new):raise ValueError("new held overlap")
        meta[source]=m;results[source]=summarize(scores(new,*models),heads,chosen,rank_choice)
    report=dict(policy=POLICY,witness_fit=summarize(b,heads,chosen,rank_choice),threshold_cal=summarize(k,heads,chosen,rank_choice),
        held=results,records=meta,chosen=chosen,rank_choice=rank_choice,gate=dict(qualified=False,
        reason="No verified randomized identically rendered MI/nonmotor stimulus protocol; CMx task sidecar also conflicts. No continuous nonmotor safety evidence."),
        risk=dict(evaluated=False,new_commands=0,
            offline_observed_constraint_pass=all(v["audit"]["constrained"]["newly_motor_negative"]==0 for v in results.values()),
            strict_protocol_pass=False))
    old.write(out/"report.json",report)
    print("FROZEN",chosen,rank_choice,flush=True)
    for n,v in [("fit",report["witness_fit"]),("cal",report["threshold_cal"]),*results.items()]:
        print(n,v["audit"]["all_candidates"],v["audit"]["constrained"],v["audit"]["fixed_exploratory"],flush=True)
        print("RANKING",n,{k:t["auc"] for k,t in v["candidate_ranking"]["metrics"].items()},flush=True)
        print("CONTROLS",n,{k:t["auc"] for k,t in v["negative_controls"]["metrics"].items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v7.8.0"));p.add_argument("--root",type=Path,default=ed.ROOT);a=p.parse_args();run(a.out,a.root)
