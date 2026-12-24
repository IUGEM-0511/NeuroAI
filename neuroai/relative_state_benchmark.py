"""v5.5 frozen matched replay + actual five-date 2b + one-month cognitive holdout."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from . import relative_state as r, relative_state_data as data
from . import state_drift as d,state_drift_benchmark as v54
from . import cognitive_safety as cs,cognitive_safety_benchmark as v53
from . import state_trajectory as t,state_trajectory_benchmark as v52,paired_onset as o
from . import delayed_intent as old,effector_rhythm as m
from .delayed_intent_benchmark import lock

POLICY=dict(version="5.5.0",release=False,compensation=False,
    a2=dict(cohort=v54.COHORT,fit="Exact v5.4 day1 reference [1,21), MI blocks3–5, same 6 EEGMMIDB donors; state and EOG train separately. Cal [21,41); selection run6 + [41,61); risk hold run7/8 + [61,end); final day2 all blocks.",
            comparator="Reproduce v5.4 matched prefix, selected recovery was None for all 8. Fixed EOG prefix veto only. State ablations do not influence the motor decoder."),
    b2=dict(cohort=data.B2_COHORT,excluded={"1":"B0102T missing rest calibration","5":"B0504E missing rest calibration"},
            source=data.B2URL,raw_gdf=data.GDF_URL,archive_sha256=data.GDF_SHA,
            fit="Sessions1/2 true GDF chronology; EO/EC first 20s and first 2 separate eye-action events; motor train same rows + 2 MI sessions. No EOG direction features. Three bipolar EEG, no CAR or fabricated posterior.",
            calibration="Remaining next20s EO/EC and last 2 eye actions on sessions1/2; session3 first20s EO/EC and first2 eye actions. Three-session minimax temperature.",
            selection="Session3 later EO/EC + last2 eye actions + MI. Independent hold all session4. Final single session5 all blocks. GDF dates strictly increasing, verified trial starts and training labels vs MAT.",
            comparator="Same 2 independent logistic heads with absolute and relative sensorimotor power on matched train; fixed 0.60 relative parent baseline, diagnostic absolute; selected EOG veto only. Separate device-specific model, not direct transfer."),
    cognition=dict(cohort=data.COG_COHORT,source=data.CURL,fit="Session1 and 2 (90 min apart) [first 40s] EO,EC,math; held next60s calibration; session3 one month later all EO/EC/math/memory/music. Memory/music entirely unseen task labels; no ocular or MI command inference on this corpus."),
    calibration="Matched ABS pooled temperature vs REL pooled vs REL stable historical session weighting + minimax class-balanced NLL. Route from 2 previous contiguous nonoverlapping snapshots, class-distance radius from historical 95th percentile, fixed historical grid selected by correct coverage under <=2% wrong known route and <=1% unknown acceptance per session/class. Empirical, no formal future guarantee.",
    gate="EOG independent artifact head only; no state or direction label from eye features; prefix veto grid fixed. Each history selection and independent hold must reduce wrong/false trials/episodes, preserve both hands and all class-risk counts. No retry. On final test only evaluate, no deployment. Unknown/missing quality not new permission.",
    route_grid=r.ROUTE_GRID,veto_grid=r.VETO_GRID)

def cut(row,a,b):
    start=row["tick"][0]*.25
    return m.subset(row,(row["tick"]*.25>=start+a)&(row["tick"]*.25+1<=start+b))
def context_models(ref,cal):
    return {"absolute":r.Context(ref,cal,"ctx_abs",False,False),
            "relative":r.Context(ref,cal,"ctx_rel",False,False),
            "robust_relative":r.Context(ref,cal,"ctx_rel",True,True)}
def context_report(rows,model):
    out={};all_raw=[];all_cal=[];all_y=[]
    for row in rows:
        k=row.get("detail",row["state"])
        truth=r.STATES.index(row["state"]);ix=row["tick"]%4==0
        raw=model.probability(row,False)[ix];cal=model.probability(row)[ix];route=model.route(row)[ix]
        a=out.setdefault(k,dict(raw=[],cal=[],truth=[],samples=0,accepted=0,correct=0))
        a["raw"].extend(raw);a["cal"].extend(cal);a["truth"].extend([truth]*len(raw));a["samples"]+=len(raw)
        a["accepted"]+=int((route>=0).sum());a["correct"]+=int((route==truth).sum()) if truth<2 else 0
        all_raw.extend(raw);all_cal.extend(cal);all_y.extend([truth]*len(raw))
    by={}
    for k,a in out.items():
        y=a.pop("truth");raw=a.pop("raw");cal=a.pop("cal")
        by[k]=dict(a,raw=d.probability_metrics(raw,y),calibrated=d.probability_metrics(cal,y))
    return dict(raw=d.probability_metrics(all_raw,all_y),calibrated=d.probability_metrics(all_cal,all_y),by_state=by,
                samples=sum(a["samples"] for a in by.values()),accepted=sum(a["accepted"] for a in by.values()),accepted_correct=sum(a["correct"] for a in by.values()))
def eye_report(rows,model):
    y=[];p=[];by={}
    for a in rows:
        z=model.score(a);q=(a["tick"]%4==0)&np.isfinite(z)
        truth=a["state"]=="unknown";v=z[q];y.extend([truth]*len(v));p.extend(v)
        c=by.setdefault(a["state"],dict(samples=0,high=0));c["samples"]+=len(v);c["high"]+=int((v>=.85).sum())
    return dict(auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,by=by)
def model_meta(models):
    return {k:dict(fit=v.fit_n,cal=v.cal_n,history_sessions=v.sessions,temps=v.temps,route_threshold=v.threshold,
                   weights=v.weights.tolist() if v.available else None,threshold_audit=v.threshold_audit) for k,v in models.items()}

def evaluate(rows,base,eye,threshold,negative):
    audit=old.RiskAudit(rows);seq=[r.prefix_veto(a,b,p,threshold) for a,b,p in zip(rows,base,eye,strict=True)]
    raw=[r.prefix_veto(a,b,p,.85) for a,b,p in zip(rows,base,eye,strict=True)]
    codes={"base":base,"selected":seq,"fixed_diagnostic":raw}
    metrics={k:audit.metric(v) for k,v in codes.items()}
    by={}
    for k,ss in codes.items():
        a={}
        for row,cmd in zip(rows,ss,strict=True):
            if not negative(row):continue
            c=a.setdefault(row["state"],dict(frames=0,episodes=0,active=0))
            ep=(cmd>0)&np.r_[True,(np.diff(row["tick"])!=1)|(cmd[1:]!=cmd[:-1])]
            c["frames"]+=len(cmd);c["episodes"]+=int(ep.sum());c["active"]+=int((cmd>0).sum())
        by[k]=a
    return dict(threshold=threshold,counts={k:old.totals(v) for k,v in metrics.items()},
        relative=old.compare(metrics["base"],metrics["selected"]),diagnostic_relative=old.compare(metrics["base"],metrics["fixed_diagnostic"]),
        gain=r.improvement(metrics["base"],metrics["selected"]),absolute=old.passes(metrics["selected"]),negative=by,metrics=metrics,
        subset=all(np.all((a==0)|(a==b)) for a,b in zip(seq,base,strict=True)))
def gate(rows,base,eye,grid):
    return r.select_gate(rows,base,[eye.score(a) for a in rows],grid)

def score_a2(rows,people,shared,local):
    z,routes=v53.score(rows,people,shared,local)
    parent=[t.commands(a,b) for a,b in zip(rows,z["personal_state"],strict=True)]
    return [cs.veto_only(a,b,c,e,f) for a,b,c,e,f in zip(rows,parent,z["personal_pooled"],z["personal_independent"],routes,strict=True)]

class Motor:
    """Separate 3-channel 2b motor-only baseline. No EOG in fitting or inference."""
    def __init__(self,rows,key):
        self.key=key;xs=[];ys=[];gs=[]
        for a in rows:
            z=a[key];q=np.isfinite(z).all(1)&(a["y"]>=0)
            for c in (0,1,2):
                for tr in np.unique(a["trial"][q&(a["y"]==c)]):
                    ix=np.flatnonzero(q&(a["y"]==c)&(a["trial"]==tr))
                    ix=ix[np.linspace(0,len(ix)-1,min(4,len(ix))).astype(int)]
                    xs.extend(z[ix]);ys.extend([c]*len(ix));gs.extend([a["session"]]*len(ix))
        x=np.asarray(xs);y=np.asarray(ys);g=np.asarray(gs)
        self.head=[r.fit_binary(x,(y==c).astype(int),g,np.ones(x.shape[1])) for c in (1,2)]
    def score(self,a):
        v=a[self.key];q=np.isfinite(v).all(1);p=np.full((len(v),2),np.nan)
        if q.any():
            for j,h in enumerate(self.head):p[q,j]=r.expit(r.pred(h,v[q]))
        return p

def scores_b2(rows,model):return [t.commands(a,model.score(a)) for a in rows]

def split_b2(rows):
    # Explicit independent GDF rest/eye segments, never concatenate eye actions.
    early=[cut(a,0,20) for a in rows[:2]]+rows[2:4]
    mid=[cut(a,20,40) for a in rows[:2]]+rows[4:6]
    later=[cut(a,20,1000) for a in rows[:2]]+rows[4:6]+rows[6:]
    return early,mid,later

def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"frozen_protocol.json",POLICY)
    shared=v54.donor_models();history={};models={}
    for p in v54.COHORT:
        day=data.a2(p,1,prepare);name=day[0]["person"]
        ref=[o.interval(a,1,21) for a in day[:3]];cal=[o.interval(a,21,41) for a in day[:3]]
        context=context_models(ref,cal);eye=r.EyeArtifact(ref,cal)
        pr=dict(eo=[ref[0]],ec=[ref[1]],idle=[m.subset(a,a["y"]==0) for a in day[3:6]])
        people={name:v53.setup(pr,day[3:6]+ref[:2],[])};local=v53.personal_models(people)
        selection=day[6:7]+v54.sections(day,41,61);hold=day[7:9]+v54.sections(day,61)
        b=score_a2(selection,people,shared,local);h,a=gate(selection,b,eye,r.VETO_GRID)
        b=score_a2(hold,people,shared,local);h2,c=gate(hold,b,eye,() if h is None else (h,))
        history[name]=dict(context=model_meta(context),eye_temp=eye.temperature,selection=a,risk_hold=c,threshold=h2)
        models[name]=(p,people,local,context,eye,h2)
        print("HISTORY",name,h2,flush=True)
    for p in data.B2_COHORT:
        days=[data.b2(p,s,prepare) for s in (1,2,3,4)];name=days[0][0]["person"]
        dates=[a[0]["date"] for a in days]
        if np.any(np.diff(dates)<=0):raise ValueError("Sessions are not distinct chronological dates")
        ref=[];cal=[];train=[]
        for day in days[:2]:
            a,b,c=split_b2(day);ref+=a;cal+=b;train+=a+day[6:]
        a,_,selection=split_b2(days[2]);cal+=a;hold=days[3]
        context=context_models(ref,cal);eye=r.EyeArtifact(ref,cal)
        absolute=Motor(train,"motor_abs");relative=Motor(train,"motor_rel")
        b=scores_b2(selection,relative);h,a=gate(selection,b,eye,r.VETO_GRID)
        b=scores_b2(hold,relative);h2,c=gate(hold,b,eye,() if h is None else (h,))
        history[name]=dict(context=model_meta(context),eye_temp=eye.temperature,selection=a,risk_hold=c,threshold=h2,
                           historical_day_offsets=[j-dates[0] for j in dates])
        models[name]=(p,dates,absolute,relative,context,eye,h2)
        print("HISTORY",name,h2,dates[-1]-dates[0],flush=True)
    for p in data.COG_COHORT:
        ref=[];cal=[]
        for s in (1,2):
            for task in data.TASKS[:3]:
                a=data.cog(p,s,task,prepare);ref.append(cut(a,0,40));cal.append(cut(a,40,100))
        context=context_models(ref,cal);name=f"cog-{p}";history[name]=dict(context=model_meta(context))
        models[name]=(p,context);print("HISTORY",name,flush=True)
    lock(out/"historical_calibration.json",history)
    held={}
    for name,obj in models.items():
        if name.startswith("bnci-"):
            p,people,local,context,eye,h=obj;rows=data.a2(p,2,prepare);base=score_a2(rows,people,shared,local)
            results=evaluate(rows,base,[eye.score(a) for a in rows],h,lambda a:a["state"]!="task")
            results.update(context={k:context_report(rows[:3],v) for k,v in context.items()},eye=eye_report(rows[:3],eye),windows=sum(len(a["tick"]) for a in rows),trials=288)
        elif name.startswith("b2-"):
            p,dates,absolute,relative,context,eye,h=obj;rows=data.b2(p,5,prepare)
            if rows[0]["date"]<=dates[-1]:raise ValueError("Held session is not later")
            base=scores_b2(rows,relative);results=evaluate(rows,base,[eye.score(a) for a in rows],h,lambda a:a["state"]!="task")
            aa=[absolute.score(a) for a in rows];bb=[relative.score(a) for a in rows];mask=[np.isfinite(x).all(1)&np.isfinite(y).all(1) for x,y in zip(aa,bb,strict=True)]
            auc={k:{n:v52.auc(rows,[x.max(1) if i==0 else x[:,i-1] for x in pp],mask,i) for n,i in (("motion",0),("left",1),("right",2))} for k,pp in (("absolute",aa),("relative",bb))}
            results.update(context={k:context_report(rows[:6],v) for k,v in context.items()},eye=eye_report(rows[:6],eye),auc=auc,
                windows=sum(len(a["tick"]) for a in rows),trials=int(len(np.unique(rows[-1]["trial"][rows[-1]["y"]>0]))),
                held_day_offset=rows[0]["date"]-dates[0],
                absolute_motor_counts=old.totals(old.RiskAudit(rows).metric(scores_b2(rows,absolute))))
        else:
            p,context=obj;rows=[data.cog(p,3,k,prepare) for k in data.TASKS]
            results=dict(context={k:context_report(rows,v) for k,v in context.items()},windows=sum(len(a["tick"]) for a in rows),state_only=True)
        held[name]=results;print("HELD",name,results.get("counts"),{k:(v["calibrated"]["nll"],v["accepted"]) for k,v in results["context"].items()},flush=True)
    lock(out/"held_metrics.json",held);print("DONE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.5.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
