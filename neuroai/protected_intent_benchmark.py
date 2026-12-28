"""v7.4 predeclared retrospective and independent verification; private outputs."""
import argparse
from pathlib import Path
import numpy as np
from . import independent_intent as ii, independent_intent_data as dd, independent_intent_benchmark as old
from . import orthogonal_intent as oi, protected_intent as pi, physio_trajectory_data as td

CONTROL=("metadata","pre","nuisance","nuisance_shape")
SEEDS=(74001,74002,74003)
POLICY=dict(version="7.4.0",fit=dd.FIT,check=dd.CHECK,replay=dd.HOLD,lowcost=old.POLICY["lowcost"],
    budget=20,strengths=pi.STRENGTHS,primary="adaptive protected shared basis; 10+10 early whole trials/class",
    exploratory="extra personal band directions only with split-half agreement",
    gate="identical rendered stimuli, randomized motor and cognition, strict held controls, then separate risk study",
    risk="no new commands; unchanged existing direction and risk policy")

def evaluate(r,heads,grid,shuffles,device_fit=None):
    cal,test=old.split(r)
    names=[*heads,"protected_zero","protected_fixed","protected_adaptive","protected_personal",
           "mu_raw","mu_protected","beta_raw","beta_protected",*[str(s) for s in SEEDS]]
    if r["domain"][0]!="sit":names.remove("cue")
    if device_fit is not None:names+=["device_specific","device_protected"]
    scores={k:np.full(len(test["y"]),np.nan) for k in names}
    results={};projections={}
    for p in np.unique(test["person"]):
        q=test["person"]==p;t=ii.subset(test,q);c=ii.subset(cal,cal["person"]==p);y=c["y"]
        def score(k,h,labels=None):
            prof,counts=h.adapt(c,20,labels)
            scores[k][q]=h.score(t,prof)
            return dict(used=counts,adapted=prof is not None)
        info={}
        for k,h in heads.items():
            if k in scores:info[k]=score(k,h)
        h,sel=pi.choose(grid,c);info["selection"]=sel
        for k,d in [("protected_zero",grid[0.]),("protected_fixed",grid[1.]),("protected_adaptive",h)]:
            info[k]=score(k,d)
        hp,accept=h.personal(c,y);info["personal_directions"]=accept
        info["protected_personal"]=score("protected_personal",hp)
        projections[str(p)]=h.projector
        info["invariant"]=pi.invariant(t,hp.projector)
        info["dependence"]=oi.nuisance_dependence(t,h.projector)
        info["erd"]=oi.erd_preservation(t,h.projector)
        x=h.projector.raw(t);z=h.projector.transform(t)
        for k,wh in h.projector.witnesses.items():
            scores[k+"_raw"][q]=wh.score(x);scores[k+"_protected"][q]=wh.score(z)
        for seed,g in shuffles.items():
            sy=ii.permute_trials(c,seed);sh,_=pi.choose(g,c,sy)
            info[str(seed)]=score(str(seed),sh,sy)
        if device_fit is not None:
            pool=td.concat([device_fit,ii.subset(cal,cal["person"]!=p)])
            info["device_specific"]=score("device_specific",oi.Detector("specific").fit(pool))
            dh,ds=pi.choose(pi.train_grid(pool),c)
            info["device_protected"]=score("device_protected",dh);info["device_selection"]=ds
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
    # Witness AUC is separate from detector comparison (witnesses receive no
    # personalization and must not gate/mask competing detector scores).
    witness={k:v for k,v in scores.items() if k.startswith(("mu_","beta_"))}
    metrics=ii.comparable(test,{k:v for k,v in scores.items() if k not in witness})
    dep=oi.nuisance_dependence(test,Routing());erd=oi.erd_preservation(test,Routing())
    full=oi.erd_preservation(test,heads["orth_erd"].projector)
    if full["available"]:
        full["removed_effect"]=(np.array(full["before"])-np.array(full["after"])).tolist()
    ctrl=[k for k in metrics if k in (*CONTROL,"cue") or k in [str(s) for s in SEEDS]]
    return dict(metrics=metrics,witness=ii.comparable(test,witness),windows=len(test["y"]),
        calibration_windows=len(cal["y"]),people=results,dependence=dep,erd=erd,unprotected_erd=full,
        gate=oi.gate(metrics,"protected_adaptive",ctrl,dep),
        vs_specific=oi.paired_effect(metrics,"protected_adaptive","specific"),
        vs_full=oi.paired_effect(metrics,"protected_adaptive","orth_erd"))

def run(cache,out):
    fit={k:old.load(k,v,cache) for k,v in dd.FIT.items()};pool=td.concat(list(fit.values()))
    heads={k:oi.Detector(k).fit(pool) for k in ("specific","shape_erd","orth_erd",*CONTROL)}
    heads["cue"]=oi.Detector("cue").fit(fit["sit"])
    grid=pi.train_grid(pool);sh={s:pi.train_grid(pool,ii.permute_trials(pool,s)) for s in SEEDS}
    old.write(out/"freeze.json",dict(policy=POLICY,heads={k:h.dump() for k,h in heads.items()},
        grid={str(s):h.dump() for s,h in grid.items()},shuffles={str(s):{str(k):h.dump() for k,h in g.items()} for s,g in sh.items()}))
    replay={}
    for k,v in dd.CHECK.items():
        replay["check_"+k]=evaluate(old.load(k,v,cache),heads,grid,sh)
    for k,v in dd.HOLD.items():replay[k]=evaluate(old.load(k,v,cache),heads,grid,sh)
    replay["lowcost"]=evaluate(old.load("lowcost",POLICY["lowcost"],cache),heads,grid,sh,pool)
    report=dict(policy=POLICY,fit_windows=len(pool["y"]),replay=replay,
        gate=dict(qualified=False,reason="no verified independent randomized identical-stimulus motor/cognition comparison"),
        risk=dict(evaluated=False,new_commands=0))
    old.write(out/"report.json",report)
    for k,v in replay.items():
        print(k,v["windows"],{a:round(b["auc"],4) if b["auc"] is not None else None for a,b in v["metrics"].items()},v["dependence"],flush=True)
    print("GATE",report["gate"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=dd.CACHE);p.add_argument("--out",type=Path,default=Path("reports/v7.4.0"));a=p.parse_args();run(a.cache,a.out)
