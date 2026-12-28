"""v7.5 locked retrospective benchmark and separately labeled new diagnostic."""
import argparse
from pathlib import Path
import numpy as np
from . import independent_intent as ii, independent_intent_data as dd, independent_intent_benchmark as old
from . import orthogonal_intent as oi, protected_intent as pi, physio_trajectory_data as td, conditional_intent as ci

CONTROL=("metadata","pre","nuisance","nuisance_shape")
SEEDS=(75001,75002,75003)
POLICY=dict(version="7.5.0",fit=dd.FIT,check=dd.CHECK,replay=dd.HOLD,lowcost=old.POLICY["lowcost"],
    budget_per_class=20,strengths=pi.STRENGTHS,primary="conditional protected residualization; compare conservative baseline selection",
    band_gate="10+10 earliest whole-trial halves; matched and trial AUC >= .60; contrast cosine >= .5; no test adaptation",
    new="Forenzo first two sessions LR first run MI/OSA/MIOSA participants 1-3; independent blocked cross-condition diagnostic only",
    risk="no new commands; independently verified identical-stimulus randomized mixed-task evidence and controls required")

def evaluate(r,heads,protected,grid,bands,shuffles,device_fit=None):
    cal,test=old.split(r)
    names=[*heads,"v74","conditional_zero","conditional_fixed","conditional_adaptive","selected","evidence_fusion",*[str(s) for s in SEEDS]]
    if r["domain"][0]!="sit":names.remove("cue")
    if device_fit is not None:names+=["device_specific","device_conditional","device_selected"]
    scores={k:np.full(len(test["y"]),np.nan) for k in names}
    bs={k:np.full(len(test["y"]),np.nan) for k in bands};bshared={k:np.full(len(test["y"]),np.nan) for k in bands}
    results={};projections={}
    for p in np.unique(test["person"]):
        q=test["person"]==p;t=ii.subset(test,q);c=ii.subset(cal,cal["person"]==p)
        def score(k,h,data=c):
            prof,counts=h.adapt(data,20)
            scores[k][q]=h.score(t,prof)
            return dict(used=counts,adapted=prof is not None)
        info={}
        for k,h in heads.items():
            if k in scores:info[k]=score(k,h)
        h74,s74=pi.choose(protected,c)
        info["v74"]=score("v74",h74);info["v74_strength"]=s74["strength"]
        h,selected,sel=ci.choose(grid,heads["specific"],c);info["selection"]=sel
        for k,d in [("conditional_zero",grid[0.]),("conditional_fixed",grid[1.]),("conditional_adaptive",h),("selected",selected)]:
            info[k]=score(k,d)
        projections[str(p)]=h.projector
        info["invariant"]=pi.invariant(t,h.projector)
        info["quality"]=ci.quality(t)
        info["shared_components"]=ci.shared_audit(t,h.projector)
        info["evidence_validation"]=ci.validate_bands(bands,c)
        for k,v in bands.items():
            profile,_=v.adapt(c,20)
            bs[k][q]=v.score(t,profile);bshared[k][q]=v.score(t)
        chosen=[bs[k][q] for k in info["evidence_validation"]["selected"].values() if k is not None]
        scores["evidence_fusion"][q]=ci.combine(scores["selected"][q],chosen)
        for s,(g,b) in shuffles.items():
            perm=ci.permute_annotations(c,s);_,sh,_=ci.choose(g,b,perm)
            info[str(s)]=score(str(s),sh,perm)
        if device_fit is not None:
            pool=td.concat([device_fit,ii.subset(cal,cal["person"]!=p)])
            dh=oi.Detector("specific").fit(pool);dg=ci.train_grid(pool)
            hc,ds,ddsel=ci.choose(dg,dh,c)
            info["device_specific"]=score("device_specific",dh)
            info["device_conditional"]=score("device_conditional",hc)
            info["device_selected"]=score("device_selected",ds)
            info["device_selection"]=ddsel
        results[str(p)]=info
    class Routing:
        mode="orth_erd"
        xscale=grid[0.].projector.xscale
        def raw(self,r):return grid[0.].projector.raw(r)
        def transform(self,r):
            x=self.raw(r)
            for p in np.unique(r["person"]):
                q=r["person"]==p;x[q]=projections[str(p)].transform(ii.subset(r,q))
            return x
    metrics=ii.comparable(test,scores);dep=oi.nuisance_dependence(test,Routing())
    controls=[k for k in metrics if k in (*CONTROL,"cue") or k in [str(s) for s in SEEDS]]
    pairs={k:oi.paired_effect(metrics,"conditional_adaptive",k) for k in ("v74","specific","conditional_zero","conditional_fixed")}
    by_task={}
    for task in np.unique(test["task"][test["y"]==0]):
        q=(test["y"]==1)|(test["task"]==task);r2=ii.subset(test,q)
        by_task[str(task)]=ii.comparable(r2,{k:v[q] for k,v in scores.items()})
    # Compare the band family on the same valid windows, independently of
    # command-head mask; show standalone coverage separately.
    witness=ii.comparable(test,dict(bs,**{k+"_shared":v for k,v in bshared.items()}))
    return dict(windows=len(test["y"]),calibration_windows=len(cal["y"]),metrics=metrics,
        band_metrics=witness,band_standalone={k:ii.matched_auc(test,v) for k,v in bs.items()},quality=ci.quality(test),
        people=results,dependence=dep,erd=oi.erd_preservation(test,Routing()),by_task=by_task,
        gate=oi.gate(metrics,"selected",controls,dep),pairs=pairs)

def run(cache,out,new_cache=None):
    fit={k:old.load(k,v,cache) for k,v in dd.FIT.items()};pool=td.concat(list(fit.values()))
    heads={k:oi.Detector(k).fit(pool) for k in ("specific","shape_erd","orth_erd",*CONTROL)}
    heads["cue"]=oi.Detector("cue").fit(fit["sit"])
    protected=pi.train_grid(pool);grid=ci.train_grid(pool);bands=ci.train_bands(pool)
    sh={}
    for s in SEEDS:
        perm=ci.permute_annotations(pool,s);sh[s]=(ci.train_grid(perm),oi.Detector("specific").fit(perm))
    old.write(out/"freeze.json",dict(policy=POLICY,heads={k:h.dump() for k,h in heads.items()},
        protected={str(s):h.dump() for s,h in protected.items()},conditional={str(s):h.dump() for s,h in grid.items()},
        bands={k:h.dump() for k,h in bands.items()},
        shuffles={str(s):dict(grid={str(k):h.dump() for k,h in g.items()},specific=b.dump()) for s,(g,b) in sh.items()}))
    replay={}
    for k,v in dd.CHECK.items():replay["check_"+k]=evaluate(old.load(k,v,cache),heads,protected,grid,bands,sh)
    for k,v in dd.HOLD.items():replay[k]=evaluate(old.load(k,v,cache),heads,protected,grid,bands,sh)
    replay["lowcost"]=evaluate(old.load("lowcost",POLICY["lowcost"],cache),heads,protected,grid,bands,sh,pool)
    new=None
    if new_cache is not None:
        from . import conditional_intent_data as fresh
        new=fresh.diagnostic(new_cache,heads,protected,grid,bands)
    report=dict(policy=POLICY,fit_windows=len(pool["y"]),replay=replay,new_diagnostic=new,
        gate=dict(qualified=False,reason="no verified independent randomized identical-stimulus motor/cognition comparison"),
        risk=dict(evaluated=False,new_commands=0))
    old.write(out/"report.json",report)
    for k,v in replay.items():
        print(k,v["windows"],{a:round(b["auc"],4) if b["auc"] is not None else None for a,b in v["metrics"].items()},flush=True)
        print("bands",{a:round(b["auc"],4) if b["auc"] is not None else None for a,b in v["band_metrics"].items()},flush=True)
    print("NEW",None if new is None else new["summary"],flush=True)
    print("GATE",report["gate"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=dd.CACHE);p.add_argument("--out",type=Path,default=Path("reports/v7.5.0"));p.add_argument("--new-cache",type=Path);a=p.parse_args();run(a.cache,a.out,a.new_cache)
