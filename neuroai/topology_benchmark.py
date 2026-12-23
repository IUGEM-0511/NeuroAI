"""v4.8 frozen shared/personal topology and cross-date covariance experiment."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from . import topology_data as d,topology as m,delayed_intent as old,delayed_intent_data as dd
from . import effector_guard as guard
from .delayed_intent_benchmark import lock,restoration
from .effector_benchmark import summarize,diagnostics

GRID=tuple((a,b) for a in (.45,.55,.65,.75,.85,.92,.98,1.01) for b in (.55,.60,.70,.80,.90,.98,1.01))
FIXED=(.60,.60)
POLICY=dict(version="4.8.0",source="Zhou NEMAR nm000237 v1.1.0",split=d.SPLIT,
    channels=d.CHANNELS,bands=d.BANDS,
    dates="First three runs of day 1 and day 7, except person 20 (last available day 6); persons 17 and 20 day 2 calibration because day 1 all three selected runs have invalid timing/count. Replay people also days 4/5. Zero-based source sessions.",
    metadata_exclusions={str(k):v for k,v in d.EXCLUDED.items()},first_date="Earlier two available calibration runs train local models; last available calibration run held for individual threshold selection. Fit people both days for shared heads and reliability, with ref from their earlier calibration only.",
    windows="Complete Hann-taper 1s bands, 250ms hop; late 1.5-5s task windows plus explicit blank and idle, no verified cue offset. No input label/phase/date metadata to predictors. Event-conditioned offline, no free-running safety claim.",
    reference="Source reference from unlabeled valid windows in personal training runs. Target alignment uses only complete first run per date, not current/future data. All ablations evaluate later runs only; missing/poor prefix disables aligned method.",
    features="Matched band-power baseline on same 15-channel montage and identical training/decision policy; explicit lateral/midline topography; pairwise/OVR trial-mean shrinkage multiband CSP; matrix log tangent coordinates after reference normalization; fused features with donor cross-date stability weights.",
    heads="Independent regularized motion, left, right, foot, conditional side and right-vs-foot heads; shared/local 50/50. Same continuous score fusion and two-window persistence for all methods, no new veto thresholds.",
    calibration="Select base power on validation aggregate absolute risk; select new feature configurations on validation paired/absolute constraints per person and dataset; person-specific config on held first-date runs only. No feasible positive config -> abstain. All choices locked before later-date replay/fresh feature labels opened.",
    fixed=FIXED,grid=GRID,risk=old.RISK,align=m.ALIGN,release=False)

def group(g,calibration):
    man=dd.manifest("zhou")
    return [d.load(r,man) for r in d.records(g) if (r[2]==d.calibration_day(r[1]))==calibration]

def pri(scores):
    return {k:old.primary(v) for k,v in scores.items()}

def decision(r):
    # Identical continuous evidence combination for every feature ablation.
    with np.errstate(invalid="ignore",divide="ignore"):
        hand=np.maximum(r["left"]*(1-r["foot"]),r["right"]*r["right_vs_foot"])
        motion=.7*r["motion"]+.3*hand
        direction=.65*r["direction"]+.35*r["right"]/np.maximum(r["left"]+r["right"],1e-8)
    return dict(r,motion=motion,direction=direction)

def commands(rows,config):
    if config is None:return [np.zeros(len(r["ok"]),int) for r in rows]
    return [old.baseline(decision(r),*config) for r in rows]

class Evaluation:
    def __init__(self,rows):
        self.rows=rows;self.audit=old.RiskAudit(rows)
        self.people={}
        for p in sorted({r["person"] for r in rows}):
            ix=[i for i,r in enumerate(rows) if r["person"]==p]
            self.people[p]=(ix,old.RiskAudit([rows[i] for i in ix]))
    def metric(self,cmd):return self.audit.metric(cmd)
    def risks(self,cmd):
        return {p:a.metric([cmd[i] for i in ix]) for p,(ix,a) in self.people.items()}
    def acceptable(self,z,base,person_risk):
        mm=self.metric(z)
        if not old.passes(mm) or not old.compare(base,mm)["no_increase"]:return False
        q=self.risks(z)
        return all(old.passes(a) and old.compare(person_risk[p],a)["no_increase"] for p,a in q.items())

def select_base(rows):
    a=Evaluation(rows);best=None
    for cfg in GRID:
        z=commands(rows,cfg);q=a.metric(z)
        if old.passes(q):
            r=old.rank(q)+cfg
            if best is None or r>best[0]:best=(r,cfg,old.totals(q))
    if best is None:raise RuntimeError("Abstention must be feasible")
    return best[1],best[2]

def select(scores,basecfg):
    a=Evaluation(scores["power"]);b=commands(scores["power"],basecfg);bm=a.metric(b);bp=a.risks(b)
    best=None;separate={}
    for method in m.METHODS[1:]:
        h=None
        for cfg in GRID:
            z=commands(scores[method],cfg);q=a.metric(z);r=old.rank(q)
            if r[0]==0 or not a.acceptable(z,bm,bp):continue
            if h is None or r+cfg>h[0]:h=(r+cfg,cfg,old.totals(q))
        separate[method]=None if h is None else dict(config=h[1],totals=h[2])
        if h is not None and (best is None or h[0]>best[0]):best=(h[0],method,h[1],h[2])
    return None if best is None else dict(method=best[1],config=best[2],totals=best[3]),separate

def personal_thresholds(setup,shared,basecfg):
    if not setup["hold"]:return {}
    s,_=m.score(setup["hold"],shared,setup,False);s=pri(s);out={}
    for p in sorted({r["person"] for r in s["power"]}):
        a={k:[r for r in v if r["person"]==p] for k,v in s.items()}
        choice,_=select(a,basecfg);out[p]=choice
    return out

def picked(scores,policy):
    if policy is None:return commands(scores["power"],None)
    return commands(scores[policy["method"]],policy["config"])

def individual(scores,policies):
    z=[]
    for i,r in enumerate(scores["power"]):
        p=policies.get(r["person"])
        z.append(commands([scores[p["method"]][i]],p["config"])[0] if p else np.zeros(len(r["ok"]),int))
    return z

def auc(rows):
    result={}
    for p in sorted({r["person"] for r in rows}):
        label=[];vals={k:[] for k in ("motion","direction","left","right","foot","right_vs_foot")}
        for r in rows:
            if r["person"]!=p:continue
            q=r["ok"]&(r["phase"]==dd.LATE)&np.isfinite(r["motion"])
            for t in np.unique(r["trial"][q]):
                ix=q&(r["trial"]==t);label.append(int(r["y"][ix][0]))
                for k in vals:vals[k].append(float(r[k][ix].mean()))
        y=np.asarray(label);v={k:np.asarray(a) for k,a in vals.items()};out={}
        for name,key,classes,target in (("left_right","direction",(1,2),(2,)),("right_feet","right_vs_foot",(2,3),(2,)),
                ("hand_nonhand","motion",(1,2,3,5),(1,2)),("feet_hands","foot",(1,2,3),(3,))):
            ix=np.isin(y,classes);b=np.isin(y[ix],target)
            if len(set(b))==2:out[name]=float(roc_auc_score(b,v[key][ix]))
        q=np.isin(y,[1,2,3])
        if q.any() and set(y[q])=={1,2,3}:
            pred=np.argmax(np.stack([v[k][q] for k in ("left","right","foot")],1),1)+1
            out["effector_balanced_accuracy"]=float(balanced_accuracy_score(y[q],pred))
        result[p]=out
    return result

def report(scores,basecfg,global_policy,personal,drift,separate):
    rows=scores["power"];base=commands(rows,basecfg)
    z={"matched_power_calibrated":base,"shared_selected":picked(scores,global_policy),"individual_selected":individual(scores,personal)}
    for k in m.METHODS:
        z["fixed_"+k]=commands(scores[k],FIXED)
    for k,p in separate.items():z["calibrated_"+k]=commands(scores[k],None if p is None else p["config"])
    out={}
    for k,c in z.items():
        s=summarize(rows,c,base)
        s["restoration"]=restoration(rows,base,c)
        s["foot_to_right_trials"]=sum(len(np.unique(r["trial"][(r["y"]==3)&(v==2)])) for r,v in zip(rows,c))
        out[k]=s
    coverage=dict(people=len({r["person"] for r in rows}),runs=len(rows),
        windows=sum(len(r["ok"]) for r in rows),quality_rejection=sum(int((~r["ok"]).sum()) for r in rows),
        trials={str(k):sum(len(np.unique(r["trial"][r["y"]==k])) for r in rows) for k in (0,1,2,3,5)})
    return dict(methods=out,auc={k:auc(v) for k,v in scores.items()},coverage=coverage,drift=drift)

def show(name,out):
    print(name,"COVERAGE",out["coverage"],flush=True)
    for k,v in out["methods"].items():
        print(name,k,v["totals"],"feet→right",v["foot_to_right_trials"],"abs",v["budget"],"paired",v["paired"]["no_increase"],"people",v["all_people_pass"],"gain",v["observed_safe_gain"],flush=True)
    for k,a in out["auc"].items():
        keys=sorted({z for v in a.values() for z in v})
        print(name,"AUC",k,{z:round(float(np.mean([v[z] for v in a.values() if z in v])),4) for z in keys},flush=True)

def run(path):
    path.mkdir(parents=True,exist_ok=True);lock(path/"frozen_protocol.json",POLICY)
    fc=group("fit",True);f=group("fit",False)
    refs={p:m.reference([r for r in fc if r["person"]==p][:-1]) for p in sorted({r["person"] for r in fc})}
    shared=m.Models(fc+f,refs)
    print("SHARED TRAIN",len(fc),len(f),"reliability",float(np.mean(shared.reliability["fusion"])),flush=True)
    vc=group("validation",True);vi=m.person_setup(vc,shared)
    vl=group("validation",False);v,vd=m.score(vl,shared,vi,True);v=pri(v)
    config,bdetail=select_base(v["power"]);selected,sep=select(v,config)
    print("VALIDATION",config,bdetail,selected,sep,flush=True)
    # First-date labeled personal calibration only, without touching later test labels.
    rc=group("replay",True);ri=m.person_setup(rc,shared)
    nc=group("fresh",True);ni=m.person_setup(nc,shared)
    rp=personal_thresholds(ri,shared,config);npers=personal_thresholds(ni,shared,config)
    frozen=dict(matched_power=config,validation_baseline=bdetail,selected=selected,per_method=sep,replay_personal=rp,fresh_personal=npers,
                configured_people=dict(replay=sorted(ri["local"]),fresh=sorted(ni["local"])),reliability_mean=float(np.mean(shared.reliability["fusion"])))
    lock(path/"frozen_thresholds.json",frozen);print("FROZEN",frozen,flush=True)
    validation=report(v,config,selected,{},vd,sep);show("validation",validation)
    replay,rd=m.score(group("replay",False),shared,ri,True);replay=report(pri(replay),config,selected,rp,rd,sep);show("replay",replay)
    fresh,nd=m.score(group("fresh",False),shared,ni,True);fresh=report(pri(fresh),config,selected,npers,nd,sep);show("fresh",fresh)
    lock(path/"metrics.json",dict(policy=POLICY,frozen=frozen,validation=validation,replay=replay,fresh=fresh,release=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v4.8.0"));run(p.parse_args().report)
