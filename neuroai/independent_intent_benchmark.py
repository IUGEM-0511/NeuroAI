"""Predeclared historical model selection, independent new-participant replay.

Run `python -m neuroai.independent_intent_benchmark` after verified extraction.
Results are private; no hardware commands or risk-threshold tuning.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import independent_intent as ii, independent_intent_data as dd, physio_trajectory_data as td

POLICY=dict(version="7.2.0",fit=dd.FIT,tune=dd.TUNE,check=dd.CHECK,hold=dd.HOLD,
    lowcost=(2,3,4,5,6,7,8,9,10,12),kaya=dd.KAYA,calibration="10 earliest whole trials/class, first two runs or first native date; no held fitting",
    selection="minimum historical tune macro AUC across sit and Scherer; frozen feature mode before check and hold",
    controls=("metadata","pre","nuisance","cue (sit only)","three within-run full-trial shuffled heads"),
    primary="same protocol phase and within-run macro per person; paired finite windows",
    gate="strict controls AND independent identical-stimulus randomized motor vs cognition evidence; separate-session Kaya cannot qualify",
    risk="no risk evaluation or command promotion without qualification",
    direction="v7.1 direction implementation unchanged")

def write(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")

def load(domain,people,cache):
    rows=[]
    for p in people:
        if domain=="scherer":
            rows.append(td.concat([dd.scherer(Path("data/spatial_v71/features")/f"scherer-{p}-{d}.npz") for d in (0,1)]))
        else:
            f=Path(cache)/f"{domain}-{p}.npz"
            if not f.exists():raise FileNotFoundError(f)
            rows.append(dd.cache_one(domain,p,cache=cache))
    return td.concat(rows)

def split(r):
    """Calibration and held data separated by full native date or recorded runs."""
    if np.unique(r["domain"]).size!=1:raise ValueError("one domain")
    d=r["domain"][0]
    if d=="scherer":a=r["session"]==0;b=r["session"]==1
    elif d=="sit":a=r["run"]<2;b=r["run"]>=3
    elif d=="lowcost":a=r["run"]<2;b=r["run"]>=2
    else:raise ValueError(d)
    return ii.subset(r,a),ii.subset(r,b)

def evaluate(r,heads,chosen=None):
    """Scores personalized only using the earlier partition. Each control receives
    the same calibration opportunity, including trial-wise permutation."""
    cal,test=split(r);pred={k:np.full(len(test["y"]),np.nan) for k in heads}
    for p in np.unique(test["person"]):
        c=ii.subset(cal,cal["person"]==p);q=test["person"]==p;t=ii.subset(test,q)
        for k,h in heads.items():
            if k=="cue" and r["domain"][0]!="sit":continue
            seed=int(k.rsplit("_",1)[1]) if k.startswith("shuffle_") else None
            y=ii.permute_trials(c,seed) if seed else None
            profile=h.profile(c,y)
            pred[k][q]=h.score(t,profile)
    if r["domain"][0]!="sit":pred.pop("cue",None)
    metrics=ii.comparable(test,pred)
    standalone={k:ii.matched_auc(test,v) for k,v in pred.items()}
    out=dict(metrics=metrics,standalone=standalone,windows=len(test["y"]),calibration_windows=len(cal["y"]))
    if chosen:
        ctrl=[k for k in metrics if k in ii.CONTROLS or k.startswith("shuffle_")]
        out["controls_pass"]=ii.qualify(metrics,chosen,ctrl,2)
        out["by_task"]={}
        for task in np.unique(test["task"][test["y"]==0]):
            q=(test["y"]==1)|(test["task"]==task)
            out["by_task"][str(task)]=ii.matched_auc(ii.subset(test,q),pred[chosen][q])
        # Whole-subject bootstrap paired against strongest observed control.
        # Descriptive CI, no population safety inference.
        a=metrics[chosen]["person_auc"]
        diffs=[]
        for person,v in a.items():
            controls=[metrics[k]["person_auc"].get(person) for k in ctrl]
            if controls and all(c is not None for c in controls):diffs.append(v-max(max(c,1-c) for c in controls))
        if diffs:
            rng=np.random.default_rng(7204);z=np.asarray(diffs);boot=rng.choice(z,(4000,len(z)),replace=True).mean(1)
            out["paired_person_effect"]={"mean":float(z.mean()),"positive":int((z>0).sum()),"total":len(z),"ci95":np.quantile(boot,[.025,.975]).tolist()}
            out["controls_pass"] = bool(out["controls_pass"] and (z>0).mean()>=2/3 and np.quantile(boot,.025)>0)
    return out

def visual_witness(fit,held):
    """Independent visual-observation vs fixation witness, no MI labels.
    This tests task-phase discrimination, not causal isolation of visual attention."""
    def examples(r):
        q=r["phase"]==0;obs=r["cue"][q,3:].reshape(q.sum(),-1);pre=r["visual_ref"][q,3:].reshape(q.sum(),-1)
        keep=np.isfinite(obs).all(1)&np.isfinite(pre).all(1)
        return obs[keep],pre[keep]
    a,b=examples(fit);x=np.concatenate([a,b]);y=np.r_[np.ones(len(a)),np.zeros(len(b))]
    if not len(a):return dict(auc=None)
    scale=StandardScaler().fit(x)
    model=LogisticRegression(C=.025,max_iter=500,random_state=72).fit(scale.transform(x),y)
    _,test=split(held);a,b=examples(test)
    if not len(a):return dict(auc=None)
    obs_auc=roc_auc_score(np.r_[np.ones(len(a)),np.zeros(len(b))],model.predict_proba(scale.transform(np.concatenate([a,b])))[:,1])
    x=test["power"][:,3:].reshape(len(test["y"]),-1);score=np.full(len(x),np.nan);q=np.isfinite(x).all(1)
    score[q]=model.predict_proba(scale.transform(x[q]))[:,1]
    return dict(observation_fixation_auc=float(obs_auc),pairs=len(a),posttask_motor_auc=ii.matched_auc(test,score))

def cognition_witness(fit,hold,mode):
    """Independent Scherer right hand versus ordinary cognitive tasks model."""
    h=ii.Head(mode).fit(fit)
    return evaluate(hold,{"cognition":h},"cognition")

def kaya_audit(head,cache):
    """Same cue content, different session. Report matched cue discrimination but
    demonstrate that task-session identity alone classifies perfectly."""
    result={}
    for p in dd.KAYA:
        path=[Path(cache)/f"kaya-{p}-{t}.npz" for t in ("HaLT","NoMT")]
        if not all(f.exists() for f in path):continue
        r=td.concat([dd.cache_one("kaya",p,t,cache=cache) for t in ("HaLT","NoMT")])
        # Do not personalize or select based on this confounded historic audit.
        # Absolute central detector only: there is no valid pre-cue reference.
        s=head.score(r);a=[]
        for k in ("left_hand","right_hand"):
            q=(r["task"]==k)&np.isfinite(s)
            if len(np.unique(r["y"][q]))==2:a.append(float(roc_auc_score(r["y"][q],s[q])))
        if a:result[str(p)]={"auc":float(np.mean(a)),"windows":int(np.isfinite(s).sum())}
    return dict(people=len(result),auc=float(np.mean([v["auc"] for v in result.values()])) if result else None,
                session_identity_auc=1. if result else None,eligible_for_causal_gate=False,person=result)

def run(cache,out,allow_incomplete=False):
    fit={k:load(k,v,cache) for k,v in dd.FIT.items()}
    allfit=td.concat(list(fit.values()))
    heads={k:ii.Head(k).fit(allfit) for k in (*ii.MODES,"metadata","pre","nuisance")}
    heads["cue"]=ii.Head("cue").fit(fit["sit"])
    tune={k:evaluate(load(k,v,cache),heads) for k,v in dd.TUNE.items()}
    chosen=max(ii.MODES,key=lambda k:min(tune[d]["metrics"][k]["auc"] or 0 for d in tune))
    for seed in ii.SEEDS:heads[f"shuffle_{seed}"]=ii.Head(chosen).fit(allfit,ii.permute_trials(allfit,seed))
    # Selection freeze written before loading either check or unseen participants.
    write(out/"freeze.json",dict(policy=POLICY,chosen=chosen,tune=tune,heads={k:h.dump() for k,h in heads.items()}))
    check={k:evaluate(load(k,v,cache),heads,chosen) for k,v in dd.CHECK.items()}
    missing={}
    available={}
    for k,v in {**dd.HOLD,"lowcost":POLICY["lowcost"]}.items():
        have=v if k=="scherer" else tuple(p for p in v if (Path(cache)/f"{k}-{p}.npz").exists())
        missing[k]=sorted(set(v)-set(have))
        if missing[k] and not allow_incomplete:raise FileNotFoundError(f"missing predeclared {k} caches: {missing[k]}")
        if not have:raise ValueError(f"no {k} hold participants")
        available[k]=load(k,have,cache)
    held={k:evaluate(v,heads,chosen) for k,v in available.items()}
    visual=visual_witness(fit["sit"],available["sit"])
    cognition=cognition_witness(fit["scherer"],load("scherer",dd.HOLD["scherer"],cache),chosen)
    kaya=kaya_audit(heads["central"],cache)
    passed=not any(missing.values()) and all(v["controls_pass"] for v in [*check.values(),*held.values()])
    exact=False # No independently randomized identical rendered stimulus motor/cognition source.
    qualified=bool(passed and exact)
    report=dict(version="7.2.0",policy=POLICY,chosen=chosen,fit_windows={k:len(v["y"]) for k,v in fit.items()},
                tune=tune,check=check,held=held,missing_predeclared=missing,visual=visual,cognition=cognition,kaya=kaya,
                gates=dict(discrimination_pass=passed,identical_stimulus_independent=False,qualified=qualified),
                risk=dict(evaluated=False,reason="not qualified" if not qualified else "requires separate predeclared paired risk study",new_commands=0))
    write(out/"report.json",report)
    for key,v in held.items():print("held",key,"n",v["windows"],"chosen",chosen,"matched",{k:round(m["auc"],4) if m["auc"] is not None else None for k,m in v["metrics"].items()},flush=True)
    print("GATE",report["gates"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=dd.CACHE);p.add_argument("--out",type=Path,default=Path("reports/v7.2.0"));p.add_argument("--allow-incomplete",action="store_true",help="report only acquired predeclared records; qualification disabled");a=p.parse_args();run(a.cache,a.out,a.allow_incomplete)
