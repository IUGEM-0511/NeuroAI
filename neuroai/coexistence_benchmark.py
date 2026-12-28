"""Predeclared participant-disjoint blocked coexistence diagnostic.
No risk net-gain testing until truly randomized identical-stimulus evidence.
"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import coexistence as co,coexistence_data as cd,independent_intent as ii,independent_intent_data as dd,independent_intent_benchmark as old,orthogonal_intent as oi,physio_trajectory_data as td,protected_intent as pi,conditional_intent as ci

POLICY=dict(version="7.6.0",fit=cd.FIT,calibration=cd.CAL,held=cd.HELD,
            modes=co.MODES,strengths=co.STRENGTHS,budget=co.BUDGET,
            choice="maximize worst paired MI/MIOSA versus OSA AUC on independent calibration people; require both >= old spatial plus .025 for promotion into conservative exploratory candidate",
            unknown="empirical per-state distance and confidence from calibration people only; unique state else unknown; offline fallback",
            held_person="date 1 calibration only for personal models; date 2 evaluation; all dates frozen shared evaluation",
            strict="blocked recordings: no qualified identical-stimulus randomized mixed-run evidence, run identity control AUC=1.0",
            risk="closed; no new commands")

class Control:
    def __init__(self,mode):self.mode=mode
    def raw(self,r):return oi.sensor_features(r,self.mode)
    def fit(self,r):
        x=self.raw(r);y,w,_=co.balanced(r,x);q=w>0
        w=w[q];w[y[q]==0]*=2
        self.scaler=StandardScaler().fit(x[q],sample_weight=w)
        self.clf=LogisticRegression(C=.025,max_iter=500,random_state=76).fit(self.scaler.transform(x[q]),y[q]!=0,sample_weight=w*q.sum()/w.sum())
        return self
    def score(self,r):
        x=self.raw(r);q=np.isfinite(x).all(1);out=np.full(len(x),np.nan)
        if q.any():out[q]=self.clf.predict_proba(self.scaler.transform(x[q]))[:,1]
        return out
    def dump(self):return dict(mode=self.mode,mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),coef=self.clf.coef_.tolist(),intercept=self.clf.intercept_.tolist())

def permute_runs(r,seed):
    """Block-preserving diagnostic, not a valid experimental randomization p-value."""
    out=dict(r);task=r["task"].copy();g=np.random.default_rng(seed)
    for p in np.unique(r["person"]):
        for s in np.unique(r["session"][r["person"]==p]):
            a=(r["person"]==p)&(r["session"]==s)
            for k,v in zip(co.STATES,g.permutation(co.STATES)):
                task[a&(r["task"]==k)]=v
    out["task"]=task;out["y"]=(task!="OSA").astype(int);return out

def metrics(r,scores):
    """Paired finite windows; within-person/date/target across different runs."""
    result={}
    for mode in ("MI","MIOSA"):
        pool=(r["task"]==mode)|(r["task"]=="OSA")
        q=pool&np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
        per={k:{} for k in scores};by_date={k:{} for k in scores};cells=0
        for p in np.unique(r["person"]):
            values={k:[] for k in scores}
            for d in np.unique(r["session"][r["person"]==p]):
                day={k:[] for k in scores}
                for t in (1,2):
                    a=q&(r["person"]==p)&(r["session"]==d)&(r["target"]==t)
                    if min((a&(r["y"]==0)).sum(),(a&(r["y"]==1)).sum())<3:continue
                    cells+=1
                    for k,v in scores.items():
                        auc=float(roc_auc_score(r["y"][a],v[a]));values[k].append(auc);day[k].append(auc)
                for k,v in day.items():
                    if v:by_date[k].setdefault(str(d),[]).append(float(np.mean(v)))
            for k,v in values.items():
                if v:per[k][str(p)]=float(np.mean(v))
        result[mode]=dict(windows=int(pool.sum()),paired=int(q.sum()),coverage=float(q.sum()/max(1,pool.sum())),cells=cells,
            auc={k:float(np.mean(list(v.values()))) if v else None for k,v in per.items()},people=per,
            by_date={k:{d:float(np.mean(v)) for d,v in ds.items()} for k,ds in by_date.items()},run_identity_auc=1.,qualified=False)
    return result

def state_audit(r,gate,unknown=False):
    state,prob,_=gate.route(r);result={}
    for task in np.unique(r["task"]):
        a=r["task"]==task;counts={k:int((a&(state==j)).sum()) for j,k in enumerate(co.STATES)}
        counts["UNKNOWN"]=int((a&(state==-1)).sum())
        result[str(task)]=dict(total=int(a.sum()),counts=counts,unknown_rate=float((state[a]==-1).mean()),
             motor_route_rate=float(np.isin(state[a],[1,2]).mean()),
             correct_rate=None if unknown else float((state[a]==co.STATES.index(task)).mean()))
    return result

def select(cal,arms,base):
    s={"original":base.score(cal),**{k:m.score(cal) for k,m in arms.items()}}
    m=metrics(cal,s);names=list(arms)
    def merit(k):
        v=[m[t]["auc"][k] for t in ("MI","MIOSA")]
        return min(v) if all(x is not None for x in v) else -1.
    key=max(names,key=merit); ok=all(m[t]["auc"][key] is not None and m[t]["auc"]["original"] is not None and m[t]["auc"][key]>=m[t]["auc"]["original"]+.025 and m[t]["coverage"]>=.75 and len(m[t]["people"][key])==len(cd.CAL) for t in ("MI","MIOSA"))
    return key,bool(ok),m

def physiological_audit(r,head):
    """Observed class contrasts, not proof of physiologically isolated source."""
    x=co.features(r,"mu_beta");q=np.isfinite(x).all(1);rows=[]
    score=head.score(r)
    for a in co.cells(r,q&np.isfinite(score)):
        def mean(k,v):return v[a&(r["task"]==k)].mean(axis=0)
        mu=mean("MI",x)-mean("OSA",x);combined=mean("MIOSA",x)-mean("OSA",x)
        n=np.linalg.norm(mu)*np.linalg.norm(combined);i=np.flatnonzero(a)[0]
        rows.append(dict(person=int(r["person"][i]),date=int(r["session"][i]),target=int(r["target"][i]),
            contrast_cosine=float(mu@combined/n) if n>1e-12 else None,
            motor_only_score_difference=float(mean("MI",score)-mean("OSA",score)),
            combined_score_difference=float(mean("MIOSA",score)-mean("OSA",score))))
    cos=[v["contrast_cosine"] for v in rows if v["contrast_cosine"] is not None]
    return dict(cells=len(rows),median_cosine=float(np.median(cos)) if cos else None,
        positive_both=int(sum(v["motor_only_score_difference"]>0 and v["combined_score_difference"]>0 for v in rows)),
        rows=rows)

def paired_person_effect(metrics,new,old):
    result={}
    for k,v in metrics.items():
        a=v["people"][new];b=v["people"][old]
        d=np.array([a[p]-b[p] for p in sorted(a) if p in b])
        rng=np.random.default_rng(7604)
        result[k]=dict(people=len(d),mean=float(d.mean()) if len(d) else None,
            ci95=np.quantile(rng.choice(d,(4000,len(d)),replace=True).mean(1),[.025,.975]).tolist() if len(d) else None,
            positive=int((d>0).sum()))
    return result

def run(out,cache,historical,distraction_cache=None):
    fit,fit_meta=cd.load(cd.FIT,cache,historical)
    cal,cal_meta=cd.load(cd.CAL,cache,historical)
    hist=td.concat([old.load(k,v,dd.CACHE) for k,v in dd.FIT.items()])
    base=oi.Detector("specific").fit(hist)
    prior=ci.train_grid(hist)[1.]
    arms={f"{mode}-{strength:g}":co.Motor(mode,strength).fit(fit) for mode in co.MODES for strength in co.STRENGTHS}
    control={k:Control(k).fit(fit) for k in ("pre","nuisance_shape","metadata")}
    shuffle={f"block_shuffle_{s}":co.Motor("specific",1.).fit(permute_runs(fit,s)) for s in (76001,76002,76003)}
    key,eligible,selection=select(cal,arms,base)
    winner=arms[key];gate=co.StateSupport().fit(fit);cal_ok=gate.calibrate(cal)
    old.write(out/"freeze.json",dict(policy=POLICY,arms={k:v.dump() for k,v in arms.items()},controls={k:v.dump() for k,v in control.items()},
        shuffle={k:v.dump() for k,v in shuffle.items()},base=base.dump(),prior=prior.dump(),state=gate.dump(),winner=key,exploratory_eligible=eligible,state_calibrated=cal_ok))
    # The untouched participant cohort is loaded only after frozen choice/gate.
    held,held_meta=cd.load(cd.HELD,cache,historical)
    def evaluate(r):
        s={"original":base.score(r),"v75_conditional":prior.score(r),**{k:h.score(r) for k,h in arms.items()},**{k:h.score(r) for k,h in control.items()},**{k:h.score(r) for k,h in shuffle.items()}}
        state,_,_=gate.route(r)
        s["exploratory_fusion"]=co.fallback(s[key],state,s["original"])
        s["preserved"]=s["exploratory_fusion"] if eligible and cal_ok else s["original"].copy()
        return metrics(r,s)
    shared=evaluate(held)
    early=ii.subset(held,held["session"]==1);later=ii.subset(held,held["session"]==2)
    scores={k:np.full(len(later["y"]),np.nan) for k in ("original_shared","original_personal","coexist_shared","coexist_personal","exploratory_fusion","preserved")}
    profiles={}
    for p in cd.HELD:
        c=ii.subset(early,early["person"]==p);q=later["person"]==p;r=ii.subset(later,q)
        # 10 trials per state for new model vs <=20 per binary class for
        # original comparator; report actual budgets, do not imply equal labels.
        a,ac=base.adapt(c,20);b,bc=winner.adapt(c);state,_,_=gate.route(r)
        for k,h,prof in (("original_shared",base,None),("original_personal",base,a),("coexist_shared",winner,None),("coexist_personal",winner,b)):
            scores[k][q]=h.score(r,prof)
        scores["exploratory_fusion"][q]=co.fallback(scores["coexist_personal"][q],state,scores["original_personal"][q])
        scores["preserved"][q]=scores["exploratory_fusion"][q] if eligible and cal_ok else scores["original_personal"][q]
        profiles[str(p)]=dict(base_counts=ac,coexist_counts=bc,base_adapted=a is not None,coexist_adapted=b is not None)
    personal=metrics(later,scores)
    unknown={}
    for domain,people in (("scherer",dd.HOLD["scherer"]),("lowcost",old.POLICY["lowcost"])):
        r=old.load(domain,people,dd.CACHE);_,r=old.split(r);r=ii.subset(r,r["y"]==0)
        unknown[domain]=state_audit(r,gate,unknown=True)
    report=dict(policy=POLICY,fit_windows=len(fit["y"]),calibration_windows=len(cal["y"]),held_windows=len(held["y"]),
        records=fit_meta+cal_meta+held_meta,choice=key,exploratory_eligible=eligible,state_calibrated=cal_ok,selection=selection,
        shared=shared,personal=personal,profiles=profiles,state_calibration=state_audit(cal,gate),state_held=state_audit(held,gate),
        unknown_replay=unknown,physiological_audit=physiological_audit(held,winner),paired_shared=paired_person_effect(shared,key,"original"),paired_personal=paired_person_effect(personal,"coexist_personal","original_personal"),gate=dict(qualified=False,reason="run identity perfectly predicts motor/cognition; no confirmed independent mixed randomized identical cue cohort"),risk=dict(evaluated=False,new_commands=0))
    if distraction_cache is not None:
        from . import coexistence_distraction as distraction
        report["distraction"]=distraction.audit(distraction_cache,base,winner,gate)
    old.write(out/"report.json",report)
    print("FIT/CAL/HELD",len(fit["y"]),len(cal["y"]),len(held["y"]), "choice",key,"eligible",eligible,"state cal",cal_ok,flush=True)
    for name,res in (("shared",shared),("personal",personal)):
        print(name,{k:{j:round(a,4) if a is not None else None for j,a in v["auc"].items()} for k,v in res.items()},flush=True)
    print("STATE",report["state_held"],"UNKNOWN",unknown,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v7.6.0"));p.add_argument("--cache",type=Path,default=cd.CACHE);p.add_argument("--historical",type=Path,default=cd.HISTORICAL);p.add_argument("--distraction-cache",type=Path);a=p.parse_args();run(a.out,a.cache,a.historical,a.distraction_cache)
