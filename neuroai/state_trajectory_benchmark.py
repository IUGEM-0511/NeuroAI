"""Frozen v5.2 discrimination-first offline benchmark; no command promotion."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from . import state_trajectory as t,state_trajectory_data as data
from . import paired_onset_benchmark as v51,paired_onset_data as pd,paired_onset as o
from . import effector_rhythm as m,effector_rhythm_data as d,effector_rhythm_benchmark as v49
from . import module_synchrony_benchmark as v50,delayed_intent as old
from . import synchrony_rest_data as iowa
from .delayed_intent_benchmark import lock

MODES=("static","pooled","state","personal")
POLICY=dict(version="5.2.0",release=False,compensation=False,threshold=.60,
    features="14 recorded sites: drop FCz after prior 15-site CAR; new cognitive data use 14-site CAR. Not identical reference transforms. Fixed Mu 8–12 / Beta 16–24 Hz, individual trajectory weights. Current, 1s and 2s earlier non-overlapping spectra; contiguous quality required. State routing is from 1s earlier flank context, no event labels.",
    paired="EEGMMIDB v5.1 persons and partitions, runs 1/2 0–20s known EO/EC references, fit idle from runs 4/6; motion and direction fit only from v5.1 training runs and rest segments. Test unchanged (runs 12/14, EO/EC 45–60s). Previously evaluated cohort. All labels are cue proxies, not spontaneous volitional onset.",
    zhou="Historical dated sessions; shared fit persons 1–4, held/replay persons 8–20. Personal reference and model first available day plus day3 run0 only. Final date runs1/2 test; no final-date calibration, no held day3 run1 or day4 training. Blank and explicit instructed rest separately modeled. Segmented windows, not free continuous rest.",
    cognitive="NEMAR on008302 v1.0.0 fixed sub-002/003/005, complete known alternating EO/EC and passive movie protocol. First EO/EC block and first 60s movie reference; later nonoverlapping blocks only tested. No target MI labels; separate state classification and negative transfer audit; uncalibrated policy abstains.",
    iowa="NEMAR on004584 v1.0.0 frozen controls 126–149; first 30s reference, [30,120) test; physical montage, sampling and metadata checks. 63/64 channel source allowed, Resp not used. Single unlabelled rest profile; no target MI labels.",
    evaluation="Matched static/pooled/state/personal trial macro per-person AUC plus left/right one-vs-rest and paired previous witness. Fixed .60 two-consecutive-window diagnostic only; independent heads must agree on exactly one direction; neither asynchronous addition nor newly accepted command allowed. Coverage and negative exposure explicit. No safety certification.")

def flatten(rows):return [r for rr in rows.values() for r in rr]
def profiles_and_train(people):
    return {k:v["profile"] for k,v in people.items()},flatten({k:v["train"] for k,v in people.items()})
def fits(people,donors):
    pf,tr=profiles_and_train({k:people[k] for k in donors})
    shared={k:t.Witness(tr,pf,k) for k in MODES[:3]}
    personal={k:t.Witness(p["train"],{k:p["profile"]},"state") for k,p in people.items() if k not in donors}
    return shared,personal
def score(rows,people,shared,personal):
    z=defaultdict(list)
    for r in rows:
        p=people[r["person"]]["profile"]
        for k in MODES:
            a,_=t.combine(shared["state"],personal.get(r["person"]),r,p) if k=="personal" else shared[k].score(r,p)
            z[k].append(a)
    return dict(z)

def auc(rows,prob,mask=None,side=0,early=False):
    """Trial-mean score per person; same shared eligible set for ablations."""
    by=defaultdict(list);total=eligible=windows=0
    for i,(r,p) in enumerate(zip(rows,prob,strict=True)):
        q=np.isfinite(p)
        if mask is not None:q&=mask[i]
        for c,k in sorted(set(zip(r["y"],r["trial"]))):
            if c<0:continue
            x=(r["y"]==c)&(r["trial"]==k)
            if early and c in (1,2):x&=r["tick"]<r["tick"][x].min()+4
            total+=1;x&=q
            if x.any():
                eligible+=1;windows+=int(x.sum())
                by[r["person"]].append((int(c in (1,2) if side==0 else c==side),float(p[x].mean())))
    per={k:float(roc_auc_score(*map(list,zip(*a)))) for k,a in by.items() if len({b[0] for b in a})==2}
    return dict(macro=float(np.mean(list(per.values()))) if per else None,people=len(per),trial_groups=total,eligible_groups=eligible,windows=windows,individual=per)

def evaluate(rows,z,previous=None):
    mask=[np.logical_and.reduce([np.isfinite(z[k][i]).all(1) for k in MODES]) for i in range(len(rows))]
    out={}
    for k,a in z.items():
        q=[p.max(1) for p in a]
        out[k]=dict(motion=auc(rows,q,mask),left=auc(rows,[p[:,0] for p in a],mask,1),right=auc(rows,[p[:,1] for p in a],mask,2),
            early_cue_proxy=auc(rows,q,mask,early=True),available=auc(rows,q))
        print("AUC",k,{h:v["macro"] for h,v in out[k].items()},flush=True)
    if previous is not None:
        match=[a&np.isfinite(b) for a,b in zip(mask,previous,strict=True)]
        out["previous_witness"]=dict(native=auc(rows,previous),matched=auc(rows,previous,match))
        out["matched_previous"]={k:auc(rows,[a.max(1) for a in z[k]],match) for k in MODES}
        print("PREVIOUS",out["previous_witness"]["native"]["macro"],out["previous_witness"]["matched"]["macro"],flush=True)
    return out

def commands_report(rows,z,base=None):
    a=v49.Audit(rows);out={}
    if base is not None:out["frozen_v51"]=old.totals(a.metric(base))
    for k,p in z.items():
        q=[t.commands(r,x) for r,x in zip(rows,p,strict=True)]
        out[k]=old.totals(a.metric(q))
        if base is not None:
            v=[t.veto(r,x,b) for r,x,b in zip(rows,p,base,strict=True)]
            out[k+"_veto_only"]=old.totals(a.metric(v))
            out[k+"_no_new_commands"]=all(bool(np.all((x==0)|(x==b))) for x,b in zip(v,base,strict=True))
    return out

def paired(parent):
    man=pd.manifest();people={};legacy={}
    for p in pd.DEV+pd.TEST:
        info=v51.person_data(p,man);k=info["person"];legacy[k]=info
        pr=t.profile(dict(eo=[o.interval(pd.load(p,1,man),0,20)],ec=[o.interval(pd.load(p,2,man),0,20)],
            idle=[m.subset(r,r["y"]==0) for r in info["train"]]))
        people[k]=dict(profile=pr,train=info["train_joint"],test=info["test"])
    donors=list(people)[:len(pd.DEV)];shared,personal=fits(people,donors)
    test=[p for k,p in people.items() if k not in donors];rows=flatten({str(i):p["test"] for i,p in enumerate(test)})
    z=score(rows,people,shared,personal)
    w=o.Witness(flatten({k:legacy[k]["train_joint"] for k in donors}),{k:legacy[k]["base"] for k in donors})
    fitted,_=v50.models();pp=[v51.setup(legacy[k]) for k in people if k not in donors]
    raw=v51.raw(pp,"test",fitted,w)["joint"];cal=v51.calibrated(raw,parent["person_maps"])
    baseline=[v51.commands([r],v51.config(parent["person_policies"][r["person"]]))[0] for r in cal]
    previous=[r["witness"] for r in cal]
    result=dict(people=len(test),windows=sum(len(r["ok"]) for r in rows),state_counts={k:{s:p["count"] for s,p in v["profile"].items()} for k,v in people.items()},
        auc=evaluate(rows,z,previous),diagnostics=commands_report(rows,z,baseline))
    print("PAIRED",result["diagnostics"],flush=True)
    return result,shared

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
            if name not in people:people[name]=dict(train=[],test=[])
            people[name][stage].append(r)
            if part=="fit" and name not in donors:donors.append(name)
    for v in people.values():
        v["profile"]=t.profile(dict(blank=[m.subset(r,r["y"]==0) for r in v["train"]],idle=[m.subset(r,r["y"]==5) for r in v["train"]]))
    shared,personal=fits(people,donors)
    rows=flatten({k:v["test"] for k,v in people.items() if k not in donors})
    z=score(rows,people,shared,personal)
    result=dict(people=len({r["person"] for r in rows}),windows=sum(len(r["ok"]) for r in rows),
        dates={k:dict(train=sorted({r["date"] for r in p["train"]}),test=sorted({r["date"] for r in p["test"]}),
          profiles={s:v["count"] for s,v in p["profile"].items()}) for k,p in people.items()},auc=evaluate(rows,z),diagnostics=commands_report(rows,z))
    print("ZHOU",result["diagnostics"],flush=True);return result

def rest_report(rows,profiles,shared):
    out={}
    for mode in MODES[:3]:
        by=[]
        for r in rows:
            a,route=shared[mode].score(r,profiles[r["person"]]);z=t.commands(r,a)
            ix=(z>0)&np.r_[True,(np.diff(r["tick"])!=1)|(z[1:]!=z[:-1])]
            q=np.isfinite(a).all(1)
            row=dict(person=r["person"],run=r["run"],frames=len(z),eligible=int(q.sum()),episodes=int(ix.sum()),left=int((ix&(z==1)).sum()),right=int((ix&(z==2)).sum()))
            if "state" in r:
                truth=np.asarray([data.STATES[int(s)] for s in r["state"]]);row.update(state=truth[0],state_correct=int((q&(truth==route)).sum()),state_total=int(q.sum()))
            by.append(row)
        frames=sum(r["frames"] for r in by);eligible=sum(r["eligible"] for r in by);ep=sum(r["episodes"] for r in by)
        states={}
        for state in sorted({r["state"] for r in by if "state" in r}):
            q=[r for r in by if r["state"]==state];n=sum(r["state_total"] for r in q)
            states[state]=dict(frames=sum(r["frames"] for r in q),episodes=sum(r["episodes"] for r in q),routing_accuracy=sum(r["state_correct"] for r in q)/n if n else None)
        out[mode]=dict(people=len({r["person"] for r in by}),frames=frames,eligible=eligible,episodes=ep,minutes=frames*.25/60,
            episodes_per_hour=ep/(frames*.25/3600) if frames else None,states=states,individual=by)
        print("REST",mode,frames,eligible,ep,states,flush=True)
    return out

def external(shared):
    im=iowa.manifest();rows=[];profiles={};failed={}
    for p in data.IOWA:
        try:r=iowa.load(p,im)
        except (OSError,ValueError) as e:failed[str(p)]=str(e);continue
        profiles[r["person"]]=t.profile(dict(unknown=[o.interval(r,0,30)]))
        rows.append(o.interval(r,30,120))
    a=dict(planned=list(data.IOWA),failed=failed,results=rest_report(rows,profiles,shared))
    rows=[];profiles={};failed={};cm=data.manifest()
    for p in data.PEOPLE:
        try:rest=data.load(p,"rest",cm);video=data.load(p,"video",cm)
        except (OSError,ValueError) as e:failed[p]=str(e);continue
        # Known labels used only in disjoint reference partitions.
        ref={data.STATES[int(r["state"][0])]:[r] for r in rest[:2]}
        rv=video[0];boundary=rv["tick"][0]+240
        ref["video"]=[m.subset(rv,rv["tick"]<=boundary-4)]
        profiles[rest[0]["person"]]=t.profile(ref)
        rows.extend(rest[2:]);rows.append(m.subset(rv,rv["tick"]>=boundary))
    b=dict(planned=list(data.PEOPLE),failed=failed,results=rest_report(rows,profiles,shared))
    return a,b

def run(report,parent,external_only=False):
    report.mkdir(parents=True,exist_ok=True);lock(report/"frozen_protocol.json",POLICY)
    a,shared=paired(json.loads(parent.read_text()));lock(report/"paired_metrics.json",a)
    if not external_only:lock(report/"zhou_metrics.json",zhou())
    i,c=external(shared);lock(report/"external_metrics.json",dict(iowa=i,cognition=c,release=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.2.0"));p.add_argument("--parent",type=Path,default=Path("reports/v5.1.0/frozen_parameters.json"));p.add_argument("--external-only",action="store_true");a=p.parse_args();run(a.report,a.parent,a.external_only)
