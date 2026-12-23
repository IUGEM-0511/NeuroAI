"""Frozen v4.7 replay and previously unused same-person dates. No device output."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from . import delayed_intent as old, delayed_intent_data as d
from . import effector_data as data, effector_guard as g
from .delayed_intent_benchmark import lock, coverage, restoration, POLICY as OLD_POLICY

POLICY=dict(version="4.7.0",parent=OLD_POLICY,confirmation=dict(
    dataset="Zhou NEMAR nm000237 v1.1.0",people=data.CONFIRM_IDS,dates=data.CONFIRM_DATES,
    exclusions={str(k):v for k,v in data.EXCLUDED.items()},same_people_new_dates=True),
    new_direction="Trial-mean shrinkage LDA on six surrounding bilateral pairs; excludes C3/C4 and both focal contrasts",
    effector="Multiclass spatial RF, separate right-versus-feet logistic model; trial-balanced cap 60 per person/class",
    split="Shared models fit on original fit people later dates. Per-person train first-date earlier runs; held first-date later runs calibrate thresholds. Shared threshold validation later dates; original audit is retrospective; Zhou dates 4/5 confirm frozen rules.",
    old_parent="Unchanged v4.6 models and thresholds; late windows and original baseline risk comparator retained",
    guard="Veto-only subset of v4.6 delayed proposals; no new or relabeled commands",
    risk="Per-person and per-dataset absolute and paired observed risks against v4.6 baseline. No feasible positive calibration -> abstain.",
    grid=g.GRID,fixed=g.FIXED,hand_min=g.HAND_MIN,conflict=g.CONFLICT,
    drift="Unlabeled normalized sensorimotor spectrum; median run reference from personal training, distance max(median absolute shift,90th percentile/2), threshold max(1, max leave-one-run-out shift+0.25). First run each date observes only; previous run gates next. No current or future run used to gate itself.",
    release=False)

def personal(cal):
    train,hold=data.split_first_date(cal)
    refs=data.profiles(train);x=data.normalized(train,refs)
    return dict(train=train,hold=hold,refs=refs,models=g.personal_models(x),drift=g.drift_references(x))

def scores(cal,later,info,heads,shared):
    refs=data.profiles(cal)
    raw=old.score(data.normalized(cal,refs),data.normalized(later,refs),heads)
    return g.enrich(raw,data.normalized(later,info["refs"]),shared,info["models"])

def commands(z,thresholds):return g.old_commands(old.primary(z),thresholds)

def individual(info,heads,shared,thresholds):
    z=scores(info["train"],info["hold"],info,heads,shared)
    b,p=commands(z,thresholds)
    return g.calibrate_people(old.primary(z),b,p)

def auc(rows):
    result={}
    for person in sorted({r["person"] for r in rows}):
        out={}
        for stage in (d.EARLY,d.LATE):
            u={}
            for k,classes,target in (("direction",(1,2),2),("ind_side",(1,2),2),
               ("right",(2,3),2),("right_vs_foot",(2,3),2),("eff_right",(2,3),2),("foot",(2,3),3)):
                labels=[];v=[]
                for r in rows:
                    if r["person"]!=person:continue
                    q=r["ok"]&(r["phase"]==stage)&np.isin(r["y"],classes)&np.isfinite(r[k])
                    for t in np.unique(r["trial"][q]):
                        i=q&(r["trial"]==t);labels.append(int(r["y"][i][0])==target);v.append(float(r[k][i].mean()))
                if len(set(labels))==2:u[k]=float(roc_auc_score(labels,v))
            out["early" if stage==d.EARLY else "late"]=u
        result[person]=out
    return result

def summarize(rows,cmd,base):
    a=old.RiskAudit(rows);b=a.metric(base);v=a.metric(cmd)
    pp=g.person_metrics(rows,base);pn=g.person_metrics(rows,cmd)
    pc={p:dict(absolute=old.passes(q),paired=old.compare(pp[p],q)["no_increase"]) for p,q in pn.items()}
    stats=old.totals(v);prior=old.totals(b)
    return dict(metrics=v,totals=stats,budget=old.passes(v),paired=old.compare(b,v),
      person_metrics=pn,person_constraints=pc,all_people_pass=all(all(q.values()) for q in pc.values()),
      observed_safe_gain=bool(g.acceptable(rows,base,cmd) and stats["correct"]>prior["correct"] and stats["right_correct"]>=prior["right_correct"]),
      restoration=restoration(rows,base,cmd))

def evaluate(cal,later,info,heads,shared,thresholds,params,persons):
    all_scores=scores(cal,later,info,heads,shared);p=old.primary(all_scores)
    base,prop=g.old_commands(p,thresholds)
    fixed=[g.guard(r,z,g.FIXED) for r,z in zip(p,prop)]
    global_guard=[g.guard(r,z,params) for r,z in zip(p,prop)]
    local=[g.guard(r,z,persons.get(r["person"])) for r,z in zip(p,prop)]
    gate,drift=g.drift_gate(data.normalized(later,info["refs"]),local,info["drift"])
    cmds=dict(baseline=base,delayed=prop,fixed_guard=fixed,shared_guard=global_guard,individual_guard=local,individual_drift=gate)
    return p,all_scores,cmds,drift

def diagnostics(rows,cmd):
    a={}
    for domain in sorted({r["domain"] for r in rows}):
        s=dict(proposed_windows=0,conflicting_proposed_windows=0,foot_to_right_trials=0,left_to_right_trials=0,right_to_left_trials=0)
        for r,p in zip(rows,cmd):
            if r["domain"]!=domain:continue
            s["proposed_windows"]+=int((p>0).sum())
            s["conflicting_proposed_windows"]+=int(((p>0)&g.conflict(r)).sum())
            for y,c,k in ((3,2,"foot_to_right_trials"),(1,2,"left_to_right_trials"),(2,1,"right_to_left_trials")):
                s[k]+=len(np.unique(r["trial"][(r["y"]==y)&(p==c)]))
        a[domain]=s
    return a

def report_result(p,z,cmds,drift):
    base=cmds["baseline"]
    return dict(methods={k:summarize(p,v,base)|{"conflicts":diagnostics(p,v)} for k,v in cmds.items()},
                auc=auc(z),coverage=coverage(z),drift=drift)

def print_result(name,result):
    for k,r in result["methods"].items():print(name,k,r["totals"],"budget",r["budget"],"paired",r["paired"]["no_increase"],"all_people",r["all_people_pass"],"gain",r["observed_safe_gain"],flush=True)
    for dom in ("graz","zhou"):
        people=[v for p,v in result["auc"].items() if p.startswith(dom+"-")]
        for stage in ("early","late"):
            keys=sorted({k for v in people for k in v[stage]})
            print(name,dom,stage,{k:round(float(np.mean([v[stage][k] for v in people if k in v[stage]])),4) for k in keys},flush=True)

def run(report):
    report.mkdir(parents=True,exist_ok=True);lock(report/"frozen_protocol.json",POLICY)
    fc,fit=data.divide(data.load_group("fit"));vc,val=data.divide(data.load_group("validation"))
    heads=old.fit(data.normalized(fit,data.profiles(fc)))
    shared=g.Heads(data.normalized(fit,data.profiles(data.split_first_date(fc)[0])))
    vi=personal(vc);vz=scores(vc,val,vi,heads,shared);vp=old.primary(vz)
    thresholds=old.calibrate(vp);b,p=g.old_commands(vp,thresholds)
    glob,global_detail=g.calibrate(vp,b,p)
    ac=data.load_group("audit",dates=(0,));ai=personal(ac)
    persons,person_detail=individual(ai,heads,shared,thresholds)
    frozen=dict(parent=thresholds,shared_guard=glob,shared_validation=global_detail,
      individual_guard=persons,individual_calibration=person_detail,
      drift_limits={k:v[1] for k,v in ai["drift"].items()})
    lock(report/"frozen_thresholds.json",frozen)
    print("FROZEN",glob,persons,"drift limits",frozen["drift_limits"],flush=True)
    print("PARENT", {k:{x:y for x,y in a.items() if x!="metrics"}|old.totals(a["metrics"]) for k,a in thresholds.items()},flush=True)
    # Only now open original audit outcomes and unseen-date outcomes.
    audit=data.load_group("audit",dates=(1,6));ar=evaluate(ac,audit,ai,heads,shared,thresholds,glob,persons)
    retrospective=report_result(*ar);print_result("retrospective",retrospective)
    dates={};combined=None
    for day in data.CONFIRM_DATES:
        late=data.load_group("confirm",dates=(day,))
        res=evaluate(ac,late,ai,heads,shared,thresholds,glob,persons)
        dates[str(day)]=report_result(*res);print_result("day"+str(day+1),dates[str(day)])
        if combined is None:combined=res
        else:
            p,z,cmd,drift=combined;rp,rz,rc,rd=res
            combined=(p+rp,z+rz,{k:cmd[k]+rc[k] for k in cmd},drift+rd)
    confirm=report_result(*combined);print_result("confirmation",confirm)
    lock(report/"metrics.json",dict(policy=POLICY,thresholds=frozen,retrospective=retrospective,dates=dates,confirmation=confirm,release=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v4.7.0"));run(p.parse_args().report)
