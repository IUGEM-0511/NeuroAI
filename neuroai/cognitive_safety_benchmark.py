"""Frozen v5.3 factorial ablation and conservative risk-veto replay."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import cognitive_safety as s,cognitive_safety_data as data
from . import state_trajectory as t,state_trajectory_benchmark as v52,state_trajectory_data as cd
from . import paired_onset_data as pd,paired_onset as o,paired_onset_benchmark as v51
from . import effector_rhythm as m,effector_rhythm_data as d,delayed_intent as old
from . import synchrony_rest_data as iowa
from .delayed_intent_benchmark import lock

ARMS=("shared_pooled","shared_state","personal_pooled","personal_state","personal_independent")
POLICY=dict(version="5.3.0",release=False,compensation=False,
    method="Posterior-only 8 features on O1/Oz/O2/PO3/POz/PO4, separate CAR from sensorimotor motor features. Per-person class-balanced logistic context classifier, nonoverlapping fit samples, >=12/class and >=50% quality. At least two classes. Fixed .80 score, .25 margin and per-class 95th fit robust standardized-distance radius clipped [1,4]. Not probability calibrated. Two previous nonoverlapping 1s windows agree and contiguous good history; no test labels, future samples or motor classifier features in routing.",
    fallback="Unknown state, missing posterior, out-of-class, low confidence or invalid history -> exact matched personal pooled score; pooled variance includes between-state uncertainty. New command veto can only preserve a prefix of a frozen v5.2 directional episode when pooled and independently routed witnesses both agree and state known; no restart, flip, new command or temporal rescue. No target device policy promotion.",
    ablation="Same data, training rows, regularization, trial/person weights, feature dimension, fixed 50/50 shared-local and decision threshold .60. Compare shared/personal pooled and legacy routed; independent posterior hard route compared against personal pooled fixed fallback. Trial mean AUC with common eligibility. All command numbers offline diagnostics.",
    paired="Exact v5.2 EEGMMIDB 6 fit, 12 previously evaluated held subjects; same [0,20) historical EO/EC profile, train runs4/6 + rest [20,30), test runs12/14 + rest[45,60); true state classification on held rest only. Additional posterior re-extracted from pinned original EDF. No new same-day MI subjects.",
    zhou="Exact v5.2 cross-date replay; 4 donors, 13 prior subjects, historical first available and day3 run0, later date held runs1/2, posterior unavailable (no fabricated electrode), independent mode must equal personalized pooled.",
    external="Iowa 24 v5.2 replay unknown/unlabelled profile, no posterior classifier or validated MI; same 30–120s held. Cognitive 3 v5.2 replay, first two known EO/EC blocks and first 60s video calibration, rest subsequent blocks + last video held; source raw posterior, no MI training labels.",
    bnci="BNCI2014-001 NEMAR nm000139/v1.0.1: fixed persons 1–3, original source MAT T/E two dates. Published BCI IV 2a protocol first two calibration blocks EO/EC, third eye movement; order assumed preserved in source MAT (no original GDF event labels); verified 9 blocks, first 3 unlabeled and 6 balanced MI runs. Actual blocks guarded 1s. Day1 [1,31) each EO/EC reference + remaining labelled rest and six runs fit; day2 all blocks held, third eye movement OOD test. Reduced posterior P1/Pz/P2/POz (no O1/O2 recording); no cross-montage imputation/state-equivalence claim. Native 250Hz cue proxy complete windows, unknown gaps counted separately. Shared EEGMMIDB motor donors fixed. No validation tuning on final date.",
    sources=["https://www.bbci.de/competition/IV/desc_2a.pdf","https://www.nemar.org/dataset/nm000139?v=v1.0.1"],
    command_threshold=.60)

def setup(ref,train,test):
    return dict(profile=t.profile(ref),router=s.Router({k:v for k,v in ref.items() if k in ("eo","ec","video")}),train=train,test=test)

def fit(people,donors):
    profiles={k:v["profile"] for k,v in people.items()};routers={k:v["router"] for k,v in people.items()}
    rr=[r for k in donors for r in people[k]["train"]]
    shared=dict(pooled=t.Witness(rr,profiles,"pooled"),state=t.Witness(rr,profiles,"state"),independent=s.RoutedWitness(rr,profiles,routers))
    personal={}
    for k,p in people.items():
        if k in donors or not p["train"]:continue
        pr={k:p["profile"]};ro={k:p["router"]};r=p["train"]
        personal[k]=dict(pooled=t.Witness(r,pr,"pooled"),state=t.Witness(r,pr,"state"),independent=s.RoutedWitness(r,pr,ro))
    return shared,personal

def personal_models(people):
    result={}
    for k,p in people.items():
        if not p["train"]:continue
        rr=p["train"];pr={k:p["profile"]};ro={k:p["router"]}
        result[k]=dict(pooled=t.Witness(rr,pr,"pooled"),state=t.Witness(rr,pr,"state"),independent=s.RoutedWitness(rr,pr,ro))
    return result

def score(rows,people,shared,personal):
    out=defaultdict(list);route=[]
    for r in rows:
        k=r["person"];p=people[k]["profile"];router=people[k]["router"];local=personal.get(k,{})
        for mode in ("pooled","state"):
            a,_=shared[mode].score(r,p);b,_=t.combine(shared[mode],local.get(mode),r,p)
            out["shared_"+mode].append(a);out["personal_"+mode].append(b)
        a,state=s.combine(shared["independent"],local.get("independent"),r,p,router)
        # EXACT pooled score fallback, not merely the same features passed to independently trained weights.
        q=state==s.UNKNOWN;a[q]=out["personal_pooled"][-1][q]
        out["personal_independent"].append(a);route.append(state)
    return dict(out),route

def report(rows,z,routes):
    if not rows:raise ValueError("No held rows")
    mask=[np.logical_and.reduce([np.isfinite(z[k][i]).all(1) for k in ARMS]) for i in range(len(rows))]
    auc={}
    for k in ARMS:
        a=z[k];motion=[v.max(1) for v in a]
        auc[k]=dict(motion=v52.auc(rows,motion,mask),left=v52.auc(rows,[v[:,0] for v in a],mask,1),right=v52.auc(rows,[v[:,1] for v in a],mask,2),
                    early=v52.auc(rows,motion,mask,early=True))
    diagnostic={k:[t.commands(r,p) for r,p in zip(rows,z[k],strict=True)] for k in ARMS}
    base=diagnostic["personal_state"]
    gate=[s.veto_only(r,b,p,a,c) for r,b,p,a,c in zip(rows,base,z["personal_pooled"],z["personal_independent"],routes,strict=True)]
    diagnostic["prefix_veto"]=gate
    risk=old.RiskAudit(rows);metrics={k:risk.metric(v) for k,v in diagnostic.items()};counts={k:old.totals(v) for k,v in metrics.items()}
    relative=old.compare(metrics["personal_state"],metrics["prefix_veto"]);absolute=old.passes(metrics["prefix_veto"])
    veto_subset=all(bool(np.all((a==0)|(a==b))) for a,b in zip(gate,base,strict=True))
    fallback_equal=all(bool(np.array_equal(a[c==s.UNKNOWN],b[c==s.UNKNOWN],equal_nan=True)) for a,b,c in zip(z["personal_independent"],z["personal_pooled"],routes,strict=True))
    people={};person_risk={}
    for p in sorted({r["person"] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r["person"]==p];a=old.RiskAudit([rows[i] for i in idx])
        pm={k:a.metric([v[i] for i in idx]) for k,v in diagnostic.items()}
        people[p]={k:old.totals(v) for k,v in pm.items()}
        person_risk[p]=dict(relative=old.compare(pm["personal_state"],pm["prefix_veto"]),absolute=old.passes(pm["prefix_veto"]))
    print("AUC",{k:{h:round(v[h]["macro"],4) if v[h]["macro"] is not None else None for h in ("motion","left","right")} for k,v in auc.items()},flush=True)
    print("COUNTS",counts,flush=True)
    return dict(people=len(people),windows=sum(len(r["tick"]) for r in rows),routing_known=sum(int((c!=s.UNKNOWN).sum()) for c in routes),
                auc=auc,diagnostic=counts,individual_risk=people,relative_risk=relative,absolute_risk_pass=absolute,person_risk=person_risk,
                no_new_command=veto_subset,exact_unknown_fallback=fallback_equal,release=False)

def state_report(named,routers):
    out={}
    for truth,rows in named.items():
        frames=eligible=correct=accepted=accepted_correct=0;by=[]
        for r in rows:
            router=routers[r["person"]];raw,_,conf=router.classify(r);chosen=router.decisions(r)
            q=np.isfinite(conf);a=chosen!=s.UNKNOWN
            z=dict(person=r["person"],run=r["run"],frames=len(q),eligible=int(q.sum()),correct=int((q&(raw==truth)).sum()),accepted=int(a.sum()),accepted_correct=int((a&(chosen==truth)).sum()))
            by.append(z);frames+=z["frames"];eligible+=z["eligible"];correct+=z["correct"];accepted+=z["accepted"];accepted_correct+=z["accepted_correct"]
        out[truth]=dict(frames=frames,eligible=eligible,raw_accuracy=correct/eligible if eligible else None,accepted=accepted,coverage=accepted/frames if frames else None,
                        accepted_accuracy=accepted_correct/accepted if accepted else None,individual=by)
    print("STATES",{k:{h:v[h] for h in ("frames","raw_accuracy","coverage","accepted_accuracy")} for k,v in out.items()},flush=True)
    return out

def negative(rows,people,shared,personal=None):
    z,route=score(rows,people,shared,personal or {})
    base=[t.commands(r,a) for r,a in zip(rows,z["personal_state"],strict=True)]
    codes={k:[t.commands(r,a) for r,a in zip(rows,z[k],strict=True)] for k in ARMS}
    codes["prefix_veto"]=[s.veto_only(r,b,p,a,c) for r,b,p,a,c in zip(rows,base,z["personal_pooled"],z["personal_independent"],route,strict=True)]
    out={}
    for k,seq in codes.items():
        by=[]
        for r,a in zip(rows,seq,strict=True):
            ep=(a>0)&np.r_[True,(np.diff(r["tick"])!=1)|(a[1:]!=a[:-1])]
            by.append(dict(person=r["person"],run=r["run"],frames=len(a),episodes=int(ep.sum()),active=int((a>0).sum())))
        n=sum(v["frames"] for v in by);ep=sum(v["episodes"] for v in by)
        out[k]=dict(people=len({v["person"] for v in by}),frames=n,minutes=n*.25/60,episodes=ep,episodes_per_hour=ep/(n*.25/3600) if n else None,individual=by)
    print("NEGATIVE",{k:v["episodes"] for k,v in out.items()},flush=True)
    return out

def paired():
    man=pd.manifest();people={};donors=[];named=defaultdict(list)
    for p in pd.DEV+pd.TEST:
        rr={k:data.paired(p,k,man) for k in data.RUNS};name=rr[1]["person"]
        ref=dict(eo=[o.interval(rr[1],0,20)],ec=[o.interval(rr[2],0,20)],idle=[m.subset(rr[k],rr[k]["y"]==0) for k in (4,6)])
        train=[rr[k] for k in (4,6)]+[v51.rest_trials(o.interval(rr[k],20,30)) for k in (1,2)]
        test=[rr[k] for k in (12,14)]+[v51.rest_trials(o.interval(rr[k],45,60)) for k in (1,2)]
        people[name]=setup(ref,train,test)
        if p in pd.DEV:donors.append(name)
        else:
            named["eo"].append(test[-2]);named["ec"].append(test[-1])
    shared,personal=fit(people,donors)
    rows=[r for k,p in people.items() if k not in donors for r in p["test"]]
    z,route=score(rows,people,shared,personal)
    return dict(motor=report(rows,z,route),state=state_report(named,{k:v["router"] for k,v in people.items()})),shared

def zhou():
    man=d.manifest("zhou");people={};donors=[]
    for part in ("fit","replay"):
        for rec in d.records(part):
            _,_,p,j,k,_=rec
            if part=="fit":stage="train"
            elif j==d.first(p) or (j==3 and k==0):stage="train"
            elif j==d.last(p) and k in (1,2):stage="test"
            else:continue
            r=d.load(rec,man);name=r["person"]
            people.setdefault(name,dict(train=[],test=[]))[stage].append(r)
            if part=="fit" and name not in donors:donors.append(name)
    people={k:setup(dict(blank=[m.subset(r,r["y"]==0) for r in v["train"]],idle=[m.subset(r,r["y"]==5) for r in v["train"]]),v["train"],v["test"]) for k,v in people.items()}
    shared,personal=fit(people,donors);rows=[r for k,v in people.items() if k not in donors for r in v["test"]]
    return report(rows,*score(rows,people,shared,personal))

def external(shared):
    im=iowa.manifest();people={};rows=[]
    for p in cd.IOWA:
        r=iowa.load(p,im);people[r["person"]]=setup(dict(unknown=[o.interval(r,0,30)]),[],[])
        rows.append(o.interval(r,30,120))
    a=negative(rows,people,shared);cm=cd.manifest();people={};rows=[];named=defaultdict(list)
    for p in cd.PEOPLE:
        rest=data.cognitive(p,"rest",cm);video=data.cognitive(p,"video",cm)[0]
        ref={cd.STATES[int(r["state"][0])]:[r] for r in rest[:2]};boundary=video["tick"][0]+240
        ref["video"]=[m.subset(video,video["tick"]<=boundary-4)]
        people[rest[0]["person"]]=setup(ref,[],[])
        test=rest[2:]+[m.subset(video,video["tick"]>=boundary)]
        rows.extend(test)
        for r in test:named[cd.STATES[int(r["state"][0])]].append(r)
    b=negative(rows,people,shared);c=state_report(named,{k:v["router"] for k,v in people.items()})
    return dict(iowa=a,cognitive=b,state=c,release=False)

def bnci(shared):
    man=data.bnci_manifest();people={};named=defaultdict(list);neg=[];history={}
    for p in data.BNCI:
        day1=data.bnci(p,1,man);day2=data.bnci(p,2,man);name=day1[0]["person"]
        ref=dict(eo=[o.interval(day1[0],1,31)],ec=[o.interval(day1[1],1,31)],
                 idle=[m.subset(r,r["y"]==0) for r in day1[3:]])
        train=[o.interval(r,31,(r["tick"][-1]+4)*.25) for r in day1[:2]]+day1[3:]
        people[name]=setup(ref,train,day2)
        for k,r in zip(("eo","ec","eye_movement"),day2[:3],strict=True):named[k].append(r)
        neg.extend(day2[:3])
        history[name]=dict(train_date=1,test_date=2,train_windows=sum(len(r["tick"]) for r in train),test_windows=sum(len(r["tick"]) for r in day2),
                           state_fit={k:v[3] for k,v in people[name]["router"].stats.items()})
    personal=personal_models(people);rows=[r for p in people.values() for r in p["test"]]
    return dict(motor=report(rows,*score(rows,people,shared,personal)),
                state=state_report(named,{k:v["router"] for k,v in people.items()}),
                negative=negative(neg,people,shared,personal),history=history,release=False)

def run(out):
    out.mkdir(parents=True,exist_ok=True);lock(out/"frozen_protocol.json",POLICY)
    a,shared=paired();lock(out/"paired_metrics.json",a)
    lock(out/"zhou_metrics.json",zhou())
    lock(out/"external_metrics.json",external(shared))
    lock(out/"bnci_metrics.json",bnci(shared))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.3.0"));run(p.parse_args().report)
