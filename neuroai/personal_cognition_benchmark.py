"""Frozen within-person onboarding, held participant calibration and audit."""
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from . import personal_cognition as pc
from . import personal_cognition_data as data
from . import cognitive_intent as old

POLICY=dict(version="4.3.0",protocol="first chronological pair/session onboarding, later records scored; subject-separated group training/threshold calibration/final audit; personal fit is onboarding only",
            split={"shin_a":[15,7],"cmx":[10,6],"proteus":[5,2]},
            risk=dict(negative_trial=.05,negative_frame=.03,negative_episodes_per_hour=36.,wrong_direction_any=.05),
            motion_grid=[.4,.5,.6,.7,.8,.85,.9,.95,.98,1.01],direction_grid=[.5,.6,.7,.8,.9,.95,1.01],
            objective="direction-correct first if independently labeled, then motor trial recall; generic motion-only otherwise",
            cmx="annotated right-arm cue proxy only, no known duration of intention, pre-task quiet proxy, N-back target response margins excluded",
            proteus="historical people, not new independent participants; rest, arithmetic, word association and generic MI only",
            release=False)
def record_metrics(r,active,hand):
    y=r["y"];end=r["end"];trial=r["trial"];out={}
    for c in np.unique(y[y>=0]):
        q=y==c;n=int(q.sum());hit=q&active;h=q&(hand>0)
        tids=np.unique(trial[q]);a=np.unique(trial[hit]);ht,ix=np.unique(trial[h],return_index=True)
        hfirst=hand[h][ix]
        correct=int((hfirst==c).sum()) if c in (1,2) else 0
        wrong=len(np.unique(trial[h&(hand!=c)])) if c in (1,2) else 0
        out[str(c)]=dict(trials=len(tids),hit=len(a),frames=n,active=int(hit.sum()),episodes=old.episode_count(active,end,q),
                        hand_trials=len(ht),correct_first=correct,wrong_any=wrong,hand_frames=int(h.sum()),valid_frames=int((q&r["ok"]).sum()))
    return out
def sum_metrics(items):
    out={}
    for m in items:
        for c,v in m.items():
            d=out.setdefault(c,{k:0 for k in v})
            for k,n in v.items():d[k]+=n
    for c,d in out.items():d["seconds"]=d["frames"]*.5;d["episodes_per_hour"]=3600*d["episodes"]/d["seconds"] if d["seconds"] else None
    return out
def audit(rows,t,c,details=False):
    out=[]
    for r in rows:
        a,h=pc.decisions(r["motion"],r["direction"],r["ok"],r["end"],t,c);v=record_metrics(r,a,h)
        out.append(dict(person=r["person"],session=r["session"],task=r["task"],metrics=v,profile_ready=r["profile_ready"]))
    return sum_metrics([r["metrics"] for r in out]),out if details else None
def passes(m):
    risk=POLICY["risk"]
    for c,v in m.items():
        c=int(c)
        if c in pc.NEGATIVE:
            if v["hit"]>risk["negative_trial"]*v["trials"]+1e-8 or v["active"]>risk["negative_frame"]*v["frames"]+1e-8 or v["episodes_per_hour"]>risk["negative_episodes_per_hour"]+1e-8:return False
        elif c in (1,2) and v["wrong_any"]>risk["wrong_direction_any"]*v["trials"]+1e-8:return False
    return True
def totals(m):
    v=[d for c,d in m.items() if int(c) in pc.POSITIVE];n=sum(d["trials"] for d in v)
    return dict(motor_trials=n,motor_hits=sum(d["hit"] for d in v),correct_direction=sum(d["correct_first"] for d in v),wrong_direction=sum(d["wrong_any"] for d in v),
                false_trials=sum(d["hit"] for c,d in m.items() if int(c) in pc.NEGATIVE),false_hand_trials=sum(d["hand_trials"] for c,d in m.items() if int(c) in pc.NEGATIVE),
                false_episodes=sum(d["episodes"] for c,d in m.items() if int(c) in pc.NEGATIVE))
def calibrate(rows,has_direction):
    best=None
    for t in POLICY["motion_grid"]:
        for c in POLICY["direction_grid"] if has_direction else [1.01]:
            m,_=audit(rows,t,c)
            if not passes(m):continue
            v=totals(m);rank=(v["correct_direction"] if has_direction else v["motor_hits"],v["motor_hits"],-v["false_trials"],-v["false_episodes"],-v["wrong_direction"],t+c)
            if best is None or rank>best[0]:best=(rank,t,c,m,v)
    if best is None:raise ValueError("No abstaining option")
    _,t,c,m,v=best
    return dict(motion=t,direction=c,validation=m,totals=v)
def auc(rows):
    result={}
    for p in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==p];y=np.concatenate([r["y"] for r in rr]);s=np.concatenate([r["motion"] for r in rr]);good=np.isfinite(s);v={}
        for c in sorted(pc.NEGATIVE):
            q=good&(np.isin(y,list(pc.POSITIVE))|(y==c))
            if len(np.unique(np.isin(y[q],list(pc.POSITIVE))))==2:v[str(c)]=float(roc_auc_score(np.isin(y[q],list(pc.POSITIVE)),s[q]))
        if rr[0]["direction"] is not None:
            d=np.concatenate([r["direction"] for r in rr]);q=np.isfinite(d)&np.isin(y,[1,2])
            if len(np.unique(y[q]))==2:v["direction"]=float(roc_auc_score(y[q]==2,d[q]))
        result[p]=v
    return dict(per_person=result,macro={c:float(np.mean([v[c] for v in result.values() if c in v])) for c in sorted({c for v in result.values() for c in v})})
def comparison(base,new):
    # Strong final audit screen: no extra absolute negative events/frames or incorrect sides.
    dif={}
    for c,b in base.items():
        v=new[c]
        for k in (("hit","active","episodes","hand_trials","hand_frames") if int(c) in pc.NEGATIVE else ("wrong_any",) if int(c) in (1,2) else ()):
            dif[f"{c}:{k}"]=v[k]-b[k]
    return dict(no_increase=all(x<=0 for x in dif.values()),delta=dif)
def run(domain,report):
    report.mkdir(parents=True,exist_ok=True);lock=report/"frozen_protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=POLICY:raise ValueError("Protocol changed")
    lock.write_text(json.dumps(POLICY,indent=2)+"\n")
    rows=data.proteus_records() if domain=="proteus" else data.records(domain)
    people=pc.profiles(rows,domain);ids=list(people);n,m=POLICY["split"][domain];fit=ids[:n];val=ids[n:n+m];test=ids[n+m:]
    if not test or len(val)!=m:raise ValueError("Invalid split")
    print(domain,"split",len(fit),len(val),len(test),"profiles",sum(v[0] is not None for v in people.values()),flush=True)
    result={};frozen={};heads={}
    for method in pc.METHODS:
        # Personal strategy shares multi-ref global head; adapts only onboarding.
        shared="multi_ref" if method=="personal" else method
        if shared not in heads:heads[shared]=pc.train(people,domain,fit,shared)
        v=pc.predict(people,domain,val,method,heads[shared]);frozen[method]=calibrate(v,domain=="shin_a")
        print(domain,method,"validation",frozen[method]["motion"],frozen[method]["direction"],frozen[method]["totals"],flush=True)
    path=report/f"{domain}_thresholds.json"
    if path.exists() and json.loads(path.read_text())!=frozen:raise ValueError("Previously frozen thresholds changed")
    path.write_text(json.dumps(frozen,indent=2)+"\n")
    # Holdout scores only after all four methods are frozen.
    for method in pc.METHODS:
        shared="multi_ref" if method=="personal" else method
        r=pc.predict(people,domain,test,method,heads[shared]);t=frozen[method]
        metrics,details=audit(r,t["motion"],t["direction"],True)
        result[method]=dict(metrics=metrics,totals=totals(metrics),budget_pass=passes(metrics),auc=auc(r),records=details)
        print(domain,method,"audit",result[method]["totals"],"budget",result[method]["budget_pass"],flush=True)
    for method in pc.METHODS:result[method]["paired_risk"]=comparison(result["shared"]["metrics"],result[method]["metrics"])
    # No promotion unless all predeclared cohorts are independently successful; no hardware.
    calibration={p:{"profile_ready":v[0] is not None,"counts":dict(zip(map(str,v[0].states),v[0].counts)) if v[0] is not None else {}} for p,v in people.items()}
    out=dict(policy=POLICY,domain=domain,people=len(ids),split=dict(fit=fit,validation=val,audit=test),calibration=calibration,thresholds=frozen,methods=result,release=False)
    (report/f"{domain}_metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("domain",choices=["shin_a","cmx","proteus"]);p.add_argument("--report",type=Path,default=Path("reports/v4.3.0"));a=p.parse_args();run(a.domain,a.report)
