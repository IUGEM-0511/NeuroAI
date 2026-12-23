"""Post-primary diversity-training experiment with a newly disjoint holdout.

Primary audit has already been observed and is now development-only. All
new holdout records are forbidden in fit and threshold selection. The trained
heads are binary motion evidence, not instructions or a deployed model.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from . import cognitive_intent as ci
from . import cognitive_data as nd
from . import cognitive_benchmark as cb
from . import fewshot_benchmark as v39
from . import fewshot_personal as f

GRID=(.35,.45,.55,.65,.75,.85,.95,1.01)
POLICY=dict(version="4.2.0",phase="post-primary exploratory diversity fit",
    training="historical split from primary; first 24 arithmetic subjects, first 6 MOM, first 4 speech, first 8 Leeuwis",
    calibration="remaining primary cohorts plus historical calibration people; primary observed cohorts are development-only",
    new_holdout="Leeuwis numeric subjects 13-24; MOM 11-20; Dortmund numeric 31-40 post EO/EC first 180s; no fit from these people",
    objective="maximize mean motor trial recall on validation PROTEUS and Leeuwis, with class-specific risks and rest/attention exposure budgets",
    constraints="historical strict risks per negative category; primary fusion negative event and frame budgets halved on diverse validation data; speech short evidence <=5% of annotated trials",
    models=["logistic","hist_gradient"],grid=list(GRID),release=False)

def by_number(r):
    return int(''.join(x for x in r["person"] if x.isdigit()))
def dev_data():
    dev=[];speech=[]
    for name in nd.RELEASES:
        for z in nd.records(name):
            n=by_number(z)
            training=n<24 if name=="arithmetic" else n<=6 if name=="attention" else n<=4 if name=="speech" else n<=8
            if name=="speech":
                speech.append(dict(z,train=training))
            elif name=="leeuwis":
                dev.append(dict(z,train=training))
            else:
                kind=name+("_rest" if name=="arithmetic" and "_task-rest" in z["kind"] else "_math" if name=="arithmetic" else "")
                y=np.where(z["mask"],0,-1)
                dev.append(dict(z,domain=kind,y=y,yl=y,train=training))
    return dev,speech
class Boost:
    def __init__(self,x,y,groups):
        groups=np.asarray(groups);y=np.asarray(y);w=np.zeros(len(y))
        for k in (0,1):
            cohort=np.unique(groups[y==k])
            for g in cohort:
                q=(groups==g)&(y==k);w[q]=.5/(len(cohort)*q.sum())
        self.model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.065,max_leaf_nodes=15,max_depth=4,
                    min_samples_leaf=40,l2_regularization=2.,early_stopping=False,random_state=42).fit(x,y,sample_weight=w*len(y))
    def score(self,x):return self.model.predict_proba(x)[:,1] if len(x) else np.empty(0)
def training_arrays(tasks,rest,groups,dev,speech):
    p=cb.participants(groups["proteus"]);pan=cb.participants(groups["pan"]);dor=cb.participants(groups["dortmund"])
    records=[r for r in tasks if (r["domain"].startswith("proteus") and r["person"] in p[:6]) or (r["domain"]=="pan" and r["person"] in pan[:8])]
    records +=[r for r in rest if r["domain"]=="dortmund" and r["person"] in dor[:10]]
    xs=[[],[]];ys=[[],[]];gs=[[],[]]
    def add(j,x,y,g):
        q=y>=0
        if q.any():xs[j].append(x[q]);ys[j].append(y[q]);gs[j].extend([g]*int(q.sum()))
    for r in records:
        z=r["z"];q=z["ok"];feats=ci.window_features(ci.central(z["c"][q]));group=r["domain"].replace("proteus_bh","proteus")+":"+r["person"]
        for j in range(2):add(j,feats[j],cb.stage((r["y"] if j==0 else r.get("yl",r["y"]))[q]),group)
    for r in dev:
        if not r["train"]:continue
        q=r["ok"];feats=ci.window_features(r["c"][q]);group=r["domain"].replace("arithmetic_rest","arithmetic").replace("arithmetic_math","arithmetic")+":"+r["person"]
        for j in range(2):add(j,feats[j],cb.stage((r["y"] if j==0 else r["yl"])[q]),group)
    for r in speech:
        if r["train"]:
            q=r["ok"];add(0,ci.short_features(r["short"][q]),np.zeros(q.sum(),int),"speech:"+r["person"])
    return [(np.concatenate(x),np.concatenate(y),g) for x,y,g in zip(xs,ys,gs)]
def score_new(heads,r):
    a,l=ci.heads_score(heads,r["c"],r["ok"]);return dict(r,short=a,long=l)
def score_speech(head,r):
    q=r["ok"];s=np.full(len(q),np.nan);s[q]=head.score(ci.short_features(r["short"][q]));return s
def predictions(r,t):return ci.fuse(r["short"],r["long"],r["ok"],r["end"],t)[0]
def stats(rows,selector,speech=(),st=None):
    # Cohort-specific trial/episode/frame budgets. Avoid merging across
    # records or masked intervals. Actual hand candidates only evaluated
    # when the old model has real nine-channel directional evidence.
    risk={};pos={}
    def inc(k,v):risk[k]=risk.get(k,0)+int(v)
    for r in rows:
        a,h=selector(r);end=r["end"];y=r["y"];domain=r["domain"]
        if "trial" not in r:
            q=y==0
            k=domain+":"+r["kind"] if domain=="dortmund" else domain
            inc(k+":episodes",ci.episode_count(a,end,q));inc(k+":frames",(a&q).sum())
            if h is not None:
                inc(k+":hand_episodes",ci.episode_count(h>0,end,q));inc(k+":hand_frames",(q&(h>0)).sum())
            continue
        for c in np.unique(y[y>=0]):
            q=y==c;trial=r["trial"]
            total=len(np.unique(trial[q]));hit=len(np.unique(trial[q&a]));k="proteus" if domain.startswith("proteus") else domain
            if c in (1,2,3):
                v=pos.setdefault(k,[0,0]);v[0]+=hit;v[1]+=total
            else:
                k+=f":{c}"
                inc(k+":hits",hit);inc(k+":frames",(q&a).sum());inc(k+":episodes",ci.episode_count(a,end,q))
                if h is not None:inc(k+":hand_trials",len(np.unique(trial[q&(h>0)])))
    if st is not None:
        inc("speech:short",sum(int((s>=st).sum()) for s in speech))
    recall=float(np.mean([h/n for h,n in pos.values()])) if pos else 0.
    return recall,pos,risk
def select(rows,budget,speech):
    best=None
    for st in GRID:
        for lt in GRID:
            t=ci.Threshold(st,lt,min(1.01,st+.1))
            def selector(r):
                a=predictions(r,t);h=np.where(a,r["shared_hand"],-1) if "shared_hand" in r else None;return a,h
            recall,pos,risk=stats(rows,selector,speech,st)
            if any(v>budget.get(k,0) for k,v in risk.items()):continue
            rank=(recall,-sum(risk.values()),st+lt)
            if best is None or rank>best[0]:best=(rank,t,pos,risk)
    if best is None:raise ValueError("No abstain candidate")
    rank,t,pos,risk=best
    return dict(threshold=vars(t),score=rank[0],positives=pos,risk=risk,rank=list(rank))
def run(report,primary_report):
    report.mkdir(parents=True,exist_ok=True);lock=report/"frozen_protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=POLICY:raise ValueError("Changed protocol")
    lock.write_text(json.dumps(POLICY,indent=2)+"\n")
    groups,tasks,rest=cb.legacy();p=cb.participants(groups["proteus"]);dor=cb.participants(groups["dortmund"]);pan=cb.participants(groups["pan"])
    dev,speech=dev_data();arrays=training_arrays(tasks,rest,groups,dev,speech)
    info=[dict(frames=len(y),positive=int(y.sum()),groups=len(set(g))) for x,y,g in arrays]
    source=f.Shared(v39.sources());profiles={}
    val=[r for r in tasks if r["domain"].startswith("proteus") and r["person"] in p[6:8]]+[r for r in rest if r["domain"]=="dortmund" and r["person"] in dor[10:]]
    val=[cb.prior(source,r,groups,profiles) for r in val]
    # Prior primary model refit exclusively on its original training data.
    original,_=cb.fit(tasks,rest,p[:6],pan[:8],dor[:10])
    old_t=ci.Threshold(**json.loads((primary_report/"frozen_thresholds.json").read_text())["selected"]["fusion"]["threshold"])
    # Historical strict budget unchanged; new dev budget = half primary risk.
    _,_,budget=stats([dict(r,end=r["z"]["end"]) for r in val],lambda r:(r["strict"],r["strict_hand"]))
    newval=[r for r in dev if not r["train"]]
    _,_,oldrisk=stats([score_new(original,r) for r in newval],lambda r:(predictions(r,old_t),None))
    budget.update({k:v//2 for k,v in oldrisk.items()});spval=[r for r in speech if not r["train"]];budget["speech:short"]=int(.05*sum(len(r["ok"]) for r in spval))
    selected={};models={}
    for name,klass in (("logistic",ci.Head),("hist_gradient",Boost)):
        heads=[klass(x,y,g) for x,y,g in arrays];models[name]=heads
        rows=[cb.score(heads,r) for r in val]+[score_new(heads,r) for r in newval]
        selected[name]=select(rows,budget,[score_speech(heads[0],r) for r in spval]);print("Validated",name,selected[name],flush=True)
    best=max(selected,key=lambda k:tuple(selected[k]["rank"]));heads=models[best];t=ci.Threshold(**selected[best]["threshold"])
    frozen=dict(policy=POLICY,fit=info,budget=budget,models=selected,chosen=best)
    fl=report/"frozen_thresholds.json"
    if fl.exists() and json.loads(fl.read_text())!=frozen:raise ValueError("Previously frozen threshold changed")
    fl.write_text(json.dumps(frozen,indent=2)+"\n")
    # Only now load new holdout data. Old model uses the unchanged primary thresholds.
    rows=[]
    for n in nd.FOLLOWUP:
        for z in nd.records(n):
            if n!="leeuwis_followup":z=dict(z,y=np.where(z["mask"],0,-1))
            one=score_new(original,z);two=score_new(heads,z)
            result={"primary_fusion":cb.summary(one,predictions(one,old_t)),"diverse_fusion":cb.summary(two,predictions(two,t))}
            rows.append(dict(domain=n,person=z["person"],kind=z["kind"],methods=result,valid=int(z["ok"].sum())))
        print("Independent followup",n,flush=True)
    restasks=[r for r in tasks if (r["domain"].startswith("proteus") and r["person"] in p[8:]) or (r["domain"]=="pan" and r["person"] in pan[8:])]+[r for r in rest if r["domain"]=="dortmund_holdout"]
    history=[]
    for r in restasks:
        a=cb.prior(source,cb.score(original,r),groups,profiles);b=cb.score(heads,r)
        result={}
        for tag,v in (("primary_fusion",predictions(a,old_t)),("diverse_fusion",predictions(b,t)),("strict",a["strict"]),("shared",a["shared"])):
            hand=a[tag+"_hand"] if tag in ("strict","shared") else np.where(v,a["shared_hand"],-1)
            result[tag]=cb.summary(a,v,hand)
        history.append(dict(domain=r["domain"],person=r["person"],kind=r["kind"],methods=result,valid=int(r["z"]["ok"].sum())))
    out=dict(frozen,independent={n:cb.agg([r for r in rows if r["domain"]==n]) for n in nd.FOLLOWUP},historical={n:cb.agg([r for r in history if r["domain"]==n]) for n in sorted({r["domain"] for r in history})},
             independent_records=rows,historical_records=history,release=False)
    (report/"metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");print("DONE",flush=True)
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=Path("reports/v4.2.0/diverse"));p.add_argument("--primary",type=Path,default=Path("reports/v4.2.0"));a=p.parse_args();run(a.report,a.primary)
if __name__=="__main__":main()
