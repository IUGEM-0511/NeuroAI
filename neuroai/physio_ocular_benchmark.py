"""v5.7 real-waveform, historical-only adaptive ocular/expert ablation."""
import argparse,json
from pathlib import Path
import numpy as np
from . import physio_ocular as po, physio_ocular_data as data
from . import ocular_correction as oc, ocular_correction_data as olddata, ocular_correction_benchmark as v56
from . import relative_state as rel, relative_state_data as rd, relative_state_benchmark as v55
from . import state_drift_benchmark as v54, cognitive_safety_benchmark as v53
from . import paired_onset as onset, effector_rhythm as m, state_trajectory as t, state_trajectory_benchmark as v52
from . import delayed_intent as risk
from .delayed_intent_benchmark import lock

POLICY=dict(version="5.7.0",release=False,compensation=False,
    cohorts=dict(a2=v54.COHORT,b2=rd.B2_COHORT,b2_partial=(1,5)),
    split=v56.POLICY["split"],
    regression="Exact historical v5.6 EOG ridge. Dynamic gain from historical rest/ocular EOG log-RMS percentiles and current positive EEG/predicted waveform agreement; cap 25% removal energy. Independently attenuate predicted Mu and Beta; protect tapered per-channel waveform spectral L2 change <=10% Mu 8-13 Hz and <=7.5% Beta 13-30 Hz.",
    selector="Train absolute and relative EEG-only protected heads. Whole historical run (2a) / date (2b) held out for motor head cross-fitting, including task negatives. Gate chooses absolute weight from [0,.25,.5,.75,1] minimizing class-macro Brier loss with 0.02 shrinkage to historical global choice. Four bins from historical EOG load >=.5 and 80th percentile absolute log spectral scale deviation. Sparse bins fall back. Correction profile fits only independent historical instructed eye/rest blocks, not motor labels. No final-date adaptation.",
    difficult="Independent frozen v5.5 EyeArtifact >=.85 marks high EOG proxy; <.50 low. Cue-hand trial scores aggregated across qualifying 1s nonoverlapping windows. Not synchronized manual eye movement truth.",
    risk="Compare exact v5.6 selected fallback. New command candidate only prefix restoration within prior parent, raw fusion and protected dynamic expert agree, actual correction on both windows, strict gain with no class-level risk increase on selection and independent hold. No retry; incomplete negatives diagnostic-only. No deployment.",
    grid=oc.GRID)

HEADS=("raw_abs","raw_rel","fixed_abs","fixed_rel","dynamic_abs","dynamic_rel","protected_abs","protected_rel")
class Experts:
    def __init__(self,train,regime):
        self.heads={k:v55.Motor(train,k) for k in HEADS}
        examples=[]
        task=[r for r in train if r["state"]=="task"]
        group=lambda r:r["run"] if regime=="a2" else r["session"]
        for g in sorted({group(r) for r in task}):
            fit=[r for r in train if (r["state"]!="task" if regime=="a2" else False) or group(r)!=g]
            val=[r for r in task if group(r)==g]
            aa=v55.Motor(fit,"protected_abs");bb=v55.Motor(fit,"protected_rel")
            examples.extend((r,aa.score(r),bb.score(r)) for r in val)
        self.selector=po.RhythmSelector().fit(examples)
    def score(self,rows):
        a={k:[v.score(r) for r in rows] for k,v in self.heads.items()}
        for k in ("raw","fixed","dynamic","protected"):
            a[k+"_fusion"]=[.5*x+.5*y for x,y in zip(a[k+"_abs"],a[k+"_rel"],strict=True)]
        a["expert"]=[self.selector.score(r,x,y) for r,x,y in zip(rows,a["protected_abs"],a["protected_rel"],strict=True)]
        return a

def seqs(rows,parent,base,sc,th):
    return [oc.recover(r,p,b,x,y,r["adaptive_valid"]&(r["subtracted"]>1e-8)&r["ok"],th)
            for r,p,b,x,y in zip(rows,parent,base,sc["raw_fusion"],sc["expert"],strict=True)]

def difficult(rows,sc,eye):
    """Same eligible cue trials across arms; proxy strata, not eye-tracker labels."""
    out={}
    for name,fn in (("high",lambda x:x>=.85),("low",lambda x:x<.50)):
        cor={k:0 for k in sc};n=0;windows=0;side=[0,0]
        for j,r in enumerate(rows):
            p=eye.score(r);q=fn(p)&(r["tick"]%4==0)&np.isin(r["y"],[1,2])
            q&=np.logical_and.reduce([np.isfinite(a[j]).all(1) for a in sc.values()])
            for tr in np.unique(r["trial"][q]):
                u=q&(r["trial"]==tr);y=np.unique(r["y"][u])
                if len(y)!=1:continue
                label=int(y[0]);n+=1;windows+=int(u.sum());side[label-1]+=1
                for k,v in sc.items():cor[k]+=int(np.argmax(v[j][u].mean(0))+1==label)
        out[name]=dict(trials=n,windows=windows,side=side,correct=cor)
    return out

def physiology(rows,eye):
    out={}
    finite_n=0;max_mu=0.;max_beta=0.;bound_fail=0
    for r in rows:
        q=r["adaptive_valid"]
        if q.any():
            finite_n+=int(q.sum());max_mu=max(max_mu,float(np.max(r["mu_delta"][q])));max_beta=max(max_beta,float(np.max(r["beta_delta"][q])))
            bound_fail+=int(((r["mu_delta"]>po.MU_CAP+1e-9)|(r["beta_delta"]>po.BETA_CAP+1e-9))[q].sum())
        q=q&(r["tick"]%4==0);p=eye.score(r)
        for k,mask in (("ocular",q&(r["state"]=="unknown")),("mi_high",q&np.isin(r["y"],[1,2])&(p>=.85)),("mi_low",q&np.isin(r["y"],[1,2])&(p<.50)),("rest",q&np.isin(r["state"],["eo","ec"]))):
            if not mask.any():continue
            a=out.setdefault(k,{s:[] for s in ("load","gain","protected_gain","subtracted","dynamic_subtracted","mu_delta","beta_delta","raw_coupling","fixed_coupling","dynamic_coupling","protected_coupling","mu_ratio","beta_ratio")})
            for s in a:
                if s in ("mu_ratio","beta_ratio"):
                    lo,hi=(1,4) if s=="mu_ratio" else (4,12)
                    u=r["raw_power"][mask,lo:hi].sum((1,2));v=r["protected_power"][mask,lo:hi].sum((1,2))
                    a[s].extend((v/np.maximum(u,1e-12)).tolist())
                else:a[s].extend(r[s][mask].tolist())
    result={k:dict(n=len(a["load"]),**{s:float(np.nanmedian(v)) if np.isfinite(v).any() else None for s,v in a.items()}) for k,a in out.items()}
    return dict(strata=result,valid=finite_n,max_mu_delta=max_mu,max_beta_delta=max_beta,bound_fail=bound_fail)

def prepare_history(regime,p,prepare,shared):
    hs=(1,) if regime=="a2" else (1,2)
    src=[olddata.eeg_eog(regime,p,s,prepare) for s in hs]
    base_model=olddata.fit(regime,src);sha=[x[1] for x in src];model=data.refs(regime,src,base_model)
    days=[data.transform(regime,p,s,x,base_model,model,sha,prepare) for s,x in zip(hs,src,strict=True)]
    del src
    if regime=="a2":
        day=days[0];name=day[0]["person"]
        ref=[onset.interval(a,1,21) for a in day[:3]];cal=[onset.interval(a,21,41) for a in day[:3]]
        pr=dict(eo=[ref[0]],ec=[ref[1]],idle=[m.subset(a,a["y"]==0) for a in day[3:6]])
        people={name:v53.setup(pr,day[3:6]+ref[:2],[])};local=v53.personal_models(people)
        get_parent=lambda rows:v55.score_a2(rows,people,shared,local)
        train=day[3:6]+ref;selection=day[6:7]+v54.sections(day,41,61);hold=day[7:9]+v54.sections(day,61)
        eye=rel.EyeArtifact(ref,cal);final=2;dates=[day[0]["date"]]
    else:
        name=days[0][0]["person"];ref=[];cal=[];train=[]
        for day in days:
            a,b,_=v56.split(day);ref+=a;cal+=b;train+=a+[r for r in day if r["state"]=="task"]
        days += [data.transform(regime,p,s,olddata.eeg_eog(regime,p,s,prepare),base_model,model,sha,prepare) for s in (3,4)]
        dates=[x[0]["date"] for x in days]
        if np.any(np.diff(dates)<=0):raise ValueError("Chronology")
        a,_,selection=v56.split(days[2]);cal+=a;hold=days[3]
        eye=rel.EyeArtifact(ref,cal);baseline=v55.Motor(train,"motor_rel")
        get_parent=lambda rows:v55.scores_b2(rows,baseline);final=5
    h,_=v55.gate(selection,get_parent(selection),eye,rel.VETO_GRID)
    h2,_=v55.gate(hold,get_parent(hold),eye,() if h is None else (h,))
    partial=regime=="b2" and p in (1,5)
    if partial:h2=None
    experts=Experts(train,regime)
    def evidence(rows):
        parent=get_parent(rows)
        base=[rel.prefix_veto(a,b,eye.score(a),h2) for a,b in zip(rows,parent,strict=True)]
        sc=experts.score(rows)
        return base,lambda th:seqs(rows,parent,base,sc,th)
    b,fn=evidence(selection);h,sa=oc.select(selection,b,fn)
    b,fn=evidence(hold);hh,ha=oc.select(hold,b,fn,() if h is None else (h,))
    if partial:hh=None
    hist=dict(ocular_windows=base_model.n,fit_source=sha,dates=dates,eye_threshold=h2,recovery_threshold=hh,
              partial_diagnostic=partial,low=model.low,high=model.high,selector=experts.selector.metadata(),selection=sa,hold=ha)
    return name,hist,(regime,p,final,base_model,model,sha,get_parent,eye,h2,hh,experts,dates)

def evaluate(obj,prepare):
    regime,p,s,base_model,model,sha,get_parent,eye,h2,hh,experts,dates=obj
    rows=data.transform(regime,p,s,olddata.eeg_eog(regime,p,s,prepare),base_model,model,sha,prepare)
    if rows[0]["date"]<=dates[-1]:raise ValueError("Holdout date order")
    parent=get_parent(rows);base=[rel.prefix_veto(a,b,eye.score(a),h2) for a,b in zip(rows,parent,strict=True)]
    sc=experts.score(rows);audit=risk.RiskAudit(rows)
    ss={"parent":parent,"v56":base,"selected":seqs(rows,parent,base,sc,hh),"fixed_diagnostic":seqs(rows,parent,base,sc,.60)}
    ss.update({k:[t.commands(a,z) for a,z in zip(rows,v,strict=True)] for k,v in sc.items()})
    metrics={k:audit.metric(v) for k,v in ss.items()}
    mask=[np.logical_and.reduce([np.isfinite(v[i]).all(1) for v in sc.values()]) for i in range(len(rows))]
    auc={k:{n:v52.auc(rows,[z.max(1) if j==0 else z[:,j-1] for z in v],mask,j) for n,j in (("motion",0),("left",1),("right",2))} for k,v in sc.items()}
    neg={}
    for k,seq in ss.items():
        n=neg[k]=dict(frames=0,episodes=0,active=0)
        for r,c in zip(rows,seq,strict=True):
            if r["state"]=="task":continue
            n["frames"]+=len(c);n["episodes"]+=int(((c>0)&np.r_[True,(np.diff(r["tick"])!=1)|(c[1:]!=c[:-1])]).sum());n["active"]+=int((c>0).sum())
    return dict(counts={k:risk.totals(v) for k,v in metrics.items()},risk={k:risk.compare(metrics["v56"],metrics[k]) for k in ("selected","fixed_diagnostic")},absolute=risk.passes(metrics["selected"]),auc=auc,negative=neg,difficult=difficult(rows,sc,eye),
        physiology=physiology(rows,eye),windows=sum(len(r["tick"]) for r in rows),
        trials=sum(len(np.unique(r["trial"][r["y"]>0])) for r in rows),threshold=hh,held_date=rows[0]["date"])

def run(out,prepare=False,cohort="all",people=None):
    out.mkdir(parents=True,exist_ok=True);lock(out/"frozen_protocol.json",POLICY)
    shared=v54.donor_models() if cohort in ("all","a2") else None
    for regime,ids in (("a2",v54.COHORT),("b2",rd.B2_COHORT+(1,5))):
        if cohort not in ("all",regime):continue
        for p in ids:
            if people and p not in people:continue
            name,hist,obj=prepare_history(regime,p,prepare,shared)
            lock(out/(name+"-history.json"),hist);print("HISTORY",name,hist["recovery_threshold"],hist["selector"],flush=True)
            result=evaluate(obj,prepare);lock(out/(name+"-held.json"),result)
            print("HELD",name,result["counts"]["v56"],result["counts"]["selected"],result["auc"]["expert"]["motion"]["macro"],result["physiology"]["bound_fail"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.7.0"));p.add_argument("--prepare",action="store_true");p.add_argument("--cohort",choices=("all","a2","b2"),default="all");p.add_argument("--people",type=int,nargs="+");a=p.parse_args();run(a.report,a.prepare,a.cohort,a.people)
