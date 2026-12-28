"""Predeclared v7.3 replay and held-target device comparison (private output).

No new risk or command policy. The v7.2 hold cohorts are historical replay now.
"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from . import independent_intent as ii, independent_intent_data as dd
from . import independent_intent_benchmark as old
from . import physio_trajectory_data as td, orthogonal_intent as oi, orthogonal_intent_data as od
import json

POLICY=dict(version="7.3.0",fit=dd.FIT,tune=dd.TUNE,check=dd.CHECK,replay=dd.HOLD,
    lowcost=old.POLICY["lowcost"],budget_per_class=oi.BUDGETS,primary_budget=10,
    selection="maximin historical tune AUC among orthogonal modes only, common mask and 10 whole trials/class",
    projection="negative-only within-record-phase ridge, training subjects only; no held-label projection",
    device="leave one low-cost participant entirely out of shared fitting; other nine EARLY calibration records only plus historical training",
    controls=["metadata","pre","nuisance","nuisance_shape","cue where available","three whole-trial within-run permutations"],
    independent="basketball MO/MI pure-state contiguous blocks diagnostic; cannot establish randomized same-cue causality",
    risk="no threshold or risk promotion absent independently verified exact-stimulus randomized mixed-task evidence and all strict controls")

CONTROL=("metadata","pre","nuisance","nuisance_shape")
BASE=("specific","central","relative",*oi.MODES)

def fit_heads(r,sit):
    heads={k:oi.Detector(k).fit(r) for k in (*BASE,*CONTROL)}
    heads["cue"]=oi.Detector("cue").fit(sit)
    return heads

def evaluate(r,heads,selected=None,all_budgets=False,device_fit=None):
    cal,test=old.split(r)
    # Same windows, true annotations, and calibration opportunity for every arm.
    def predict(k,h,c,t,budget,local=False):
        seed=int(k.rsplit("_",1)[1]) if k.startswith("shuffle_") else None
        label=ii.permute_trials(c,seed) if seed is not None else None
        profile,counts=h.adapt(c,budget,label,local=local)
        return h.score(t,profile),dict(used=counts,adapted=profile is not None,budget=budget)
    arms={k:(k,10,False) for k in heads if k!="cue" or r["domain"][0]=="sit"}
    if selected is not None and all_budgets:
        arms.update({f"{selected}_shared":(selected,0,False),f"{selected}_p5":(selected,5,False),
                     f"{selected}_p20":(selected,20,False),f"{selected}_local20":(selected,20,True),
                     "specific_shared":("specific",0,False),"specific_p20":("specific",20,False)})
    scores={k:np.full(len(test["y"]),np.nan) for k in arms}
    device_keys=[]
    if device_fit is not None:
        device_keys=["device_shared","device_p5","device_p10","device_p20","device_local20",
                     *["device_"+k for k in CONTROL],*["device_shuffle_"+str(s) for s in oi.SEEDS]]
        scores.update({k:np.full(len(test["y"]),np.nan) for k in device_keys})
    counts={}
    for p in np.unique(test["person"]):
        c=ii.subset(cal,cal["person"]==p);q=test["person"]==p;t=ii.subset(test,q)
        counts[str(p)]={}
        for name,(k,b,l) in arms.items():
            scores[name][q],counts[str(p)][name]=predict(k,heads[k],c,t,b,l)
        if device_fit is not None:
            other=ii.subset(cal,cal["person"]!=p)
            # No later record of ANY low-cost participant enters training.
            pool=td.concat([device_fit,other])
            for name in device_keys:
                k=name.removeprefix("device_")
                if k in ("shared","p5","p10","p20","local20"):
                    b={"shared":0,"p5":5,"p10":10,"p20":20,"local20":20}[k]
                    # Entirely exclude target participant from shared fitting.
                    if k=="shared":h=oi.Detector(selected).fit(pool)
                    scores[name][q],counts[str(p)][name]=predict(selected,h,c,t,b,k=="local20")
                else:
                    seed=int(k.rsplit("_",1)[1]) if k.startswith("shuffle_") else None
                    h2=oi.Detector(selected if seed else k).fit(pool,ii.permute_trials(pool,seed) if seed else None)
                    scores[name][q],counts[str(p)][name]=predict(k,h2,c,t,10)
    metrics=ii.comparable(test,scores)
    standalone={k:ii.matched_auc(test,v) for k,v in scores.items()}
    result=dict(windows=len(test["y"]),calibration_windows=len(cal["y"]),metrics=metrics,standalone=standalone,calibration=counts)
    if selected:
        ctrl=[k for k in arms if k in (*CONTROL,"cue") or k.startswith("shuffle_")]
        result["dependence"]=oi.nuisance_dependence(test,heads[selected].projector)
        result["erd_preservation"]=oi.erd_preservation(test,heads[selected].projector)
        result["gate"]=oi.gate(metrics,selected,ctrl,result["dependence"])
        result["vs_specific"]=oi.paired_effect(metrics,selected,"specific")
        result["vs_unprojected"]=oi.paired_effect(metrics,selected,"shape" if selected=="orth_shape" else "shape_erd")
        if device_fit is not None:
            # Target-device shared projections vary by fold. Discrimination
            # audited here, but cannot bypass the identical-stimulus requirement.
            device_controls=[k for k in device_keys if k.removeprefix("device_") in CONTROL or k.startswith("device_shuffle")]
            result["device_control_discrimination"]=ii.qualify(metrics,"device_p10",device_controls,2)
            result["device_vs_cross_device"]=oi.paired_effect(metrics,"device_p10",selected)
        result["by_task"]={}
        for task in np.unique(test["task"][test["y"]==0]):
            q=(test["y"]==1)|(test["task"]==task)
            result["by_task"][str(task)]=ii.matched_auc(ii.subset(test,q),scores[selected][q])
        # Band sign diagnostic: observed log-ratios, not inferred causal ERD.
        # First three central channels, Mu (8-12 Hz) and beta (12-30 Hz).
        p=test["power"][:,:3]-test["reference"][:,:3]
        common=p.mean(1);q=np.isfinite(common).all(1)
        effects=[]
        for g in ii.groups(test,q):
            a=g&(test["y"]==1);b=g&(test["y"]==0)
            if min(a.sum(),b.sum())<3:continue
            effects.append((common[a].mean(0)-common[b].mean(0)).tolist())
        result["raw_relative_motor_minus_nonmotor_log_band_mean"]=np.mean(effects,axis=0).tolist() if effects else None
    return result

def ball_diagnostic(heads,cache,expected=(1,2,3,4)):
    # Separate contiguous label blocks are not matched mixed-task trials.
    # All participants are independent of fitting and selecting; no personalization.
    result={};missing=[]
    for p in expected:
        f=Path(cache)/f"basket-{p}.npz"
        if not f.exists():missing.append(p);continue
        meta=json.loads(f.with_suffix(".json").read_text())
        if meta["schema"]!=od.SCHEMA or meta["person"]!=p or meta["randomized_identical_stimulus"] is not False:raise ValueError("basketball checkpoint provenance")
        with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
        # No reference available for this domain; evaluate shape models only.
        s={k:heads[k].score(r) for k in ("shape","orth_shape","nuisance_shape","nuisance")}
        s["time_position"]=r["slot"]
        q=np.logical_and.reduce([np.isfinite(v) for v in s.values()])
        a={}
        if min((q&(r["y"]==0)).sum(),(q&(r["y"]==1)).sum())>=3:
            a={k:float(roc_auc_score(r["y"][q],v[q])) for k,v in s.items()}
            a["time_position_reoriented"]=max(a["time_position"],1-a["time_position"])
        result[str(p)]=dict(auc=a,total=len(q),paired=int(q.sum()),class_switches=int(np.sum(np.diff(r["y"])!=0)),
                            block_identity_predicts=True)
    available=[v["auc"] for v in result.values() if v["auc"]]
    return dict(people=len(available),files=len(result),missing=missing,participants=result,
                auc={k:float(np.mean([a[k] for a in available])) for k in available[0]} if available else {},
                qualified=False,reason="pure-state blocks and different observation/imagery stimulus conditions; no eligible randomized within-run contrast")

def run(cache,out,ball_cache):
    fit={k:old.load(k,v,cache) for k,v in dd.FIT.items()};allfit=td.concat(list(fit.values()))
    heads=fit_heads(allfit,fit["sit"])
    tune={k:evaluate(old.load(k,v,cache),heads) for k,v in dd.TUNE.items()}
    selected=max(oi.ORTH,key=lambda k:min(tune[d]["metrics"][k]["auc"] or 0 for d in tune))
    for seed in oi.SEEDS:heads["shuffle_"+str(seed)]=oi.Detector(selected).fit(allfit,ii.permute_trials(allfit,seed))
    old.write(out/"freeze.json",dict(policy=POLICY,selected=selected,tune=tune,heads={k:h.dump() for k,h in heads.items()}))
    check={k:evaluate(old.load(k,v,cache),heads,selected,True) for k,v in dd.CHECK.items()}
    replay={k:evaluate(old.load(k,v,cache),heads,selected,True) for k,v in dd.HOLD.items()}
    lowcost=evaluate(old.load("lowcost",POLICY["lowcost"],cache),heads,selected,True,allfit)
    ball=ball_diagnostic(heads,ball_cache)
    report=dict(policy=POLICY,selected=selected,fit_windows={k:len(v["y"]) for k,v in fit.items()},tune=tune,check=check,
                replay=replay,lowcost=lowcost,basketball=ball,
                gate=dict(qualified=False,reason="no verified independent randomized identical-stimulus motor/nonmotor dataset; other strict checks remain mandatory"),
                risk=dict(evaluated=False,new_commands=0))
    old.write(out/"report.json",report)
    for k,v in {**replay,"lowcost":lowcost}.items():
        print(k,v["windows"],"mode",selected,"control metrics",{a:round(b["auc"],4) if b["auc"] is not None else None for a,b in v["metrics"].items()},"dependence",v["dependence"],flush=True)
    print("basket",ball["people"],ball["auc"],"missing",ball["missing"],flush=True)
    print("GATE",report["gate"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=dd.CACHE);p.add_argument("--out",type=Path,default=Path("reports/v7.3.0"));p.add_argument("--ball-cache",type=Path,default=Path("data/orthogonal_v73/features"));a=p.parse_args()
    run(a.cache,a.out,a.ball_cache)
