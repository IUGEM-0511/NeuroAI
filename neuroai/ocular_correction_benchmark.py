"""Frozen held-date, actual EEG/EOG ablation; research only."""
import argparse
from pathlib import Path
import numpy as np
from . import ocular_correction as oc, ocular_correction_data as data
from . import relative_state_data as rd, relative_state as rel, relative_state_benchmark as v55
from . import state_drift_benchmark as v54, cognitive_safety_benchmark as v53
from . import state_trajectory as t, state_trajectory_benchmark as v52, paired_onset as onset
from . import delayed_intent as risk, effector_rhythm as m
from .delayed_intent_benchmark import lock

COG=("01","02","03","04","05")
POLICY=dict(version="5.6.0",release=False,compensation=False,regression="Historical explicit ocular blocks only, per-person ridge EEG~physical EOG, window-local causal 8Hz low-pass; gain .75 and 25% predicted-waveform energy cap. No future or held-date fitting. Invalid EOG cannot add output.",cohorts=dict(a2=v54.COHORT,b2=rd.B2_COHORT,b2_additional=(1,5),cognition=COG),split="2a v55 day1 fit/selection/hold, day2 held; 2b first two dates fit, day3 selection, day4 hold, day5 held. Additional subjects with missing rest events diagnostic only, no new policy. Cognition first two sessions fit/calibration, one month later test. No music/memory training.",arms=["raw_abs","raw_rel","raw_fusion","fixed_abs","fixed_rel","fixed_fusion"],fusion="Equal mean of independently trained absolute/relative model probabilities; same EEG-only heads and train data.",recovery="Only extend v55 frozen eye-vetoed parent episode prefix; raw and corrected fusion must agree with parent, two consecutive valid corrected windows, no flip or restart. Historical selection and hold both must strictly increase valid trials without any class-risk increase. Fixed diagnostic threshold .60.",context="Conservative intersection of independent absolute and robust-relative historical routes; mean probability for diagnostic calibration; measures lost known coverage. No motor or EOG inference on cognition corpus.",thresholds=oc.GRID)

class Fusion:
    def __init__(self,train):
        self.models={k:v55.Motor(train,k) for k in ("raw_abs","raw_rel","fixed_abs","fixed_rel")}
    def scores(self,rows):
        a={k:[v.score(r) for r in rows] for k,v in self.models.items()}
        for k in ("raw","fixed"):
            a[k+"_fusion"]=[.5*x+.5*y for x,y in zip(a[k+"_abs"],a[k+"_rel"],strict=True)]
        return a

def split(day):
    if len(day)==7:return v55.split_b2(day)
    if len(day)==1 and day[0]["run"]==6:return [],[],day
    raise ValueError("Partial date")

def correction_stats(rows,eye):
    stats={}
    for row in rows:
        p=eye.score(row) if eye is not None else np.full(len(row["tick"]),np.nan)
        a,b=row["raw_power"],row["fixed_power"]
        q=row["verified"]&(row["tick"]%4==0)
        for key,mask in (("ocular",q&(row["state"]=="unknown")),("mi_high_eye",q&(row["y"]>0)&(p>=.85)),("mi_low_eye",q&(row["y"]>0)&(p<.50)),("rest",q&np.isin(row["state"],["eo","ec"]))):
            if not mask.any():continue
            h=stats.setdefault(key,dict(mu=[],beta=[],fraction=[],n=0))
            for k,i,j in (("mu",1,3),("beta",4,12)):
                v=a[mask,i:j].sum((1,2));w=b[mask,i:j].sum((1,2))
                h[k].extend((w/np.maximum(v,1e-12)).tolist())
            h["fraction"].extend(row["fraction"][mask].tolist());h["n"]+=int(mask.sum())
    return {k:dict(n=v["n"],mu_retained=float(np.median(v["mu"])),beta_retained=float(np.median(v["beta"])),subtracted_energy=float(np.median(v["fraction"]))) for k,v in stats.items()}

def evaluate(rows,parent,base,sc,threshold):
    audit=risk.RiskAudit(rows)
    def seq(th):return [oc.recover(a,b,c,x,y,a["verified"],th) for a,b,c,x,y in zip(rows,parent,base,sc["raw_fusion"],sc["fixed_fusion"],strict=True)]
    seqs={"parent":parent,"v55":base,"selected":seq(threshold),"fixed_diagnostic":seq(.60)}
    seqs.update({k:[t.commands(a,z) for a,z in zip(rows,v,strict=True)] for k,v in sc.items()})
    mm={k:audit.metric(v) for k,v in seqs.items()}
    mask=[np.logical_and.reduce([np.isfinite(v[i]).all(1) for v in sc.values()]) for i in range(len(rows))]
    auc={k:{n:v52.auc(rows,[z.max(1) if j==0 else z[:,j-1] for z in v],mask,j) for n,j in (("motion",0),("left",1),("right",2))} for k,v in sc.items()}
    # Stratify actual non-task recordings, as opposed to inferred idle gaps.
    negative={}
    for k,ss in seqs.items():
        n=negative[k]=dict(frames=0,episodes=0,active=0)
        for a,c in zip(rows,ss,strict=True):
            if a["state"]=="task":continue
            ep=(c>0)&np.r_[True,(np.diff(a["tick"])!=1)|(c[1:]!=c[:-1])]
            n["frames"]+=len(c);n["episodes"]+=int(ep.sum());n["active"]+=int((c>0).sum())
    return dict(counts={k:risk.totals(v) for k,v in mm.items()},risk={k:risk.compare(mm["v55"],mm[k]) for k in ("selected","fixed_diagnostic")},absolute=risk.passes(mm["selected"]),auc=auc,negative=negative,threshold=threshold,metrics=mm)

def main_person(regime,p,prepare,shared=None):
    history_days=(1,) if regime=="a2" else (1,2)
    sources=[data.eeg_eog(regime,p,s,prepare) for s in history_days]
    model=data.fit(regime,sources);sha=[v[1] for v in sources]
    days=[data.transform(regime,p,s,src,model,sha,prepare) for s,src in zip(history_days,sources,strict=True)]
    del sources
    if regime=="a2":
        day=days[0];name=day[0]["person"]
        ref=[onset.interval(a,1,21) for a in day[:3]];cal=[onset.interval(a,21,41) for a in day[:3]]
        pr=dict(eo=[ref[0]],ec=[ref[1]],idle=[m.subset(a,a["y"]==0) for a in day[3:6]])
        people={name:v53.setup(pr,day[3:6]+ref[:2],[])};local=v53.personal_models(people)
        get_parent=lambda rows:v55.score_a2(rows,people,shared,local)
        train=day[3:6]+ref;selection=day[6:7]+v54.sections(day,41,61);hold=day[7:9]+v54.sections(day,61)
        eye=rel.EyeArtifact(ref,cal);h,_=v55.gate(selection,get_parent(selection),eye,rel.VETO_GRID)
        h2,_=v55.gate(hold,get_parent(hold),eye,() if h is None else (h,))
        final_day=2;dates=[day[0]["date"]]
    else:
        name=days[0][0]["person"];ref=[];cal=[];train=[]
        for day in days:
            a,b,_=split(day);ref+=a;cal+=b;train+=a+[r for r in day if r["state"]=="task"]
        # No held date enters the fit, even for new partial cohorts.
        days += [data.transform(regime,p,s,data.eeg_eog(regime,p,s,prepare),model,sha,prepare) for s in (3,4)]
        dates=[x[0]["date"] for x in days]
        if np.any(np.diff(dates)<=0):raise ValueError("Chronology")
        a,_,selection=split(days[2]);cal+=a;hold=days[3]
        eye=rel.EyeArtifact(ref,cal)
        baseline=v55.Motor(train,"motor_rel");get_parent=lambda rows:v55.scores_b2(rows,baseline)
        h,_=v55.gate(selection,get_parent(selection),eye,rel.VETO_GRID)
        h2,_=v55.gate(hold,get_parent(hold),eye,() if h is None else (h,))
        if p in (1,5):h2=None
        final_day=5
    fusion=Fusion(train)
    def evidence(rows):
        parent=get_parent(rows);base=[rel.prefix_veto(a,b,eye.score(a),h2) for a,b in zip(rows,parent,strict=True)]
        s=fusion.scores(rows)
        def candidates(th):return [oc.recover(a,b,c,x,y,a["verified"],th) for a,b,c,x,y in zip(rows,parent,base,s["raw_fusion"],s["fixed_fusion"],strict=True)]
        return base,candidates
    base,fn=evidence(selection);h,sa=oc.select(selection,base,fn)
    base,fn=evidence(hold);h_final,ha=oc.select(hold,base,fn,() if h is None else (h,))
    if regime=="b2" and p in (1,5):h_final=None
    hist=dict(ocular_windows=model.n,coef=model.coef.tolist() if model.coef is not None else None,fit_source=sha,dates=dates,eye_threshold=h2,selection=sa,hold=ha,recovery_threshold=h_final,partial_diagnostic=regime=="b2" and p in (1,5))
    print("HISTORY",name,model.n,h2,h_final,flush=True)
    # Persist historical decision before opening final date.
    return name,hist,(regime,p,final_day,model,sha,get_parent,eye,h2,h_final,fusion,dates)

def held_person(obj,prepare):
    regime,p,day,model,sha,get_parent,eye,h2,h,fusion,dates=obj
    rows=data.transform(regime,p,day,data.eeg_eog(regime,p,day,prepare),model,sha,prepare)
    if rows[0]["date"]<=dates[-1]:raise ValueError("Holdout date order")
    parent=get_parent(rows);base=[rel.prefix_veto(a,b,eye.score(a),h2) for a,b in zip(rows,parent,strict=True)]
    result=evaluate(rows,parent,base,fusion.scores(rows),h)
    result.update(windows=sum(len(a["tick"]) for a in rows),trials=sum(len(np.unique(a["trial"][a["y"]>0])) for a in rows),correction=correction_stats(rows,eye),held_date=rows[0]["date"])
    return result

class JointContext:
    def __init__(self,a,b):self.a=a;self.b=b
    def probability(self,r,calibrated=True):return .5*self.a.probability(r,calibrated)+.5*self.b.probability(r,calibrated)
    def route(self,r):
        a,b=self.a.route(r),self.b.route(r);return np.where((a>=0)&(a==b),a,-1)

def run(out,prepare=False,cohort="all",people_filter=None):
    out.mkdir(parents=True,exist_ok=True);lock(out/"frozen_protocol.json",POLICY)
    shared=v54.donor_models() if cohort in ("all","a2") else None
    # Separate files lock each history before that participant's held recordings.
    for regime,people in (("a2",v54.COHORT),("b2",rd.B2_COHORT+(1,5))):
        if cohort not in ("all",regime):continue
        for p in people:
            if people_filter is not None and p not in people_filter:continue
            name,hist,obj=main_person(regime,p,prepare,shared)
            lock(out/(name+"-history.json"),hist)
            val=held_person(obj,prepare);lock(out/(name+"-held.json"),val)
            print("HELD",name,val["counts"]["v55"],val["counts"]["selected"],val["auc"]["raw_fusion"],val["auc"]["fixed_fusion"],flush=True)
    if cohort in ("all","cognition"):
        for p in COG:
            ref=[];cal=[]
            for s in (1,2):
                for task in rd.TASKS[:3]:
                    a=rd.cog(p,s,task,prepare,cohort=COG);ref.append(v55.cut(a,0,40));cal.append(v55.cut(a,40,100))
            models=v55.context_models(ref,cal);key=f"cog-{p}"
            lock(out/(key+"-history.json"),v55.model_meta(models))
            models["joint"]=JointContext(models["absolute"],models["robust_relative"])
            rows=[rd.cog(p,3,k,prepare,cohort=COG) for k in rd.TASKS]
            result={k:v55.context_report(rows,v) for k,v in models.items()}
            lock(out/(key+"-held.json"),result)
            print("HELD",key,{k:(v["accepted"],v["by_state"]["music"]["accepted"]) for k,v in result.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.6.0"));p.add_argument("--prepare",action="store_true");p.add_argument("--cohort",choices=("all","a2","b2","cognition"),default="all");p.add_argument("--people",type=int,nargs="+");a=p.parse_args();run(a.report,a.prepare,a.cohort,a.people)
