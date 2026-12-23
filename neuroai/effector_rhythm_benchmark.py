"""v4.9 frozen training / multiday risk hold / independent trial assessment."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from . import effector_rhythm_data as d,wrcc_rhythm_data as w,effector_rhythm as m
from . import topology_benchmark as b,delayed_intent as old,delayed_intent_data as dd
from .delayed_intent_benchmark import lock,restoration
from .effector_benchmark import summarize

BASE=(.65,.90)
TOPOLOGY=(.92,.80)
FIXED=(.60,.60)
GRID=b.GRID
METHODS=("topology","adaptive_single","topology_multi","adaptive_multi","aligned_multi","left_single","left_multi")
POLICY=dict(version="4.9.0",sources={"zhou":"nm000237/v1.1.0","wang":"nm000325/v1.0.0 (previously used cohort)",
    "wrcc":"nm000297/v1.0.0 (new cohort trial-file order)"},split=d.PEOPLE,
    channels=d.CHANNELS,bands=d.BANDS,mu=m.MU,beta=m.BETA,
    excluded={str(k):v for k,v in d.EXCLUDED.items()},
    training="Zhou shared fit persons 1–4 first/last dates; validation persons 5–7; replay 8–20 previously evaluated last dates. First available date last run held; session 3 run 0 for multiday fit, session 3 run 1 and session 4 runs 0/1 held for independent multiday threshold calibration; final later date run 0 unlabeled reference, rest test.",
    external="Wang same cohort as v3.8–4.0: day 1 front 160 labeled calibration versus last 80 held; day 2 first 40 unlabeled reference, later 200 test. WRCC three classes only, trial numbers 0–44 fit,45–59 hold,60–89 test; no chronological multiday claim. WRCC single session, no idle/blank evidence. WRCC lacks CPz: matched 14-channel CAR donor re-extraction, medial FCz/Cz only, no imputation; all other data 15 channels.",
    parameters="Regularized independent seven binary heads; 50/50 donor/local, broad topology retained, appended per-head Mu/Beta selected using historical class effect consistency. Compare unchanged broad power/topology on identical split; two adjacent eligible outputs required.",
    calibration="Freeze global thresholds on validation cohort; single-date personal thresholds fit on withheld early run; multi-date on each held date, require aggregate/person/date absolute and paired class constraints, preserve correct right count. Prefer left correct then total. No feasible gain -> abstain for replacement, leave base unchanged for additive left.",
    base=BASE,prior_topology=TOPOLOGY,fixed=FIXED,grid=GRID,risk=old.RISK,
    endpoint="Offline labeled event windows, not clinical or device safety; no free-running claim. Score only late window and explicit non-target windows. No test outcome used in threshold fitting.",release=False)

def group(g,cal):
    mans={k:d.manifest(k) for k in d.BASE}
    return [d.load(r,mans[r[1]]) for r in d.records(g) if ((r[3]!=d.last(r[2])) if r[1]=="zhou" else r[3]==0)==cal]

def final_blocks(rows):
    a=[];z=[]
    for p in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==p]
        if rr[0]["domain"]=="zhou":
            a.extend(r for r in rr if r["run"]==0);z.extend(r for r in rr if r["run"]!=0)
        elif rr[0]["domain"]=="wang":
            r=rr[0];q=r["trial"]<40;a.append(m.subset(r,q,0));z.append(m.subset(r,~q,1))
        else:
            r=rr[0];z.append(m.subset(r,r["trial"]>=60,2))
    return a,z

def left_only(r,base,cfg):
    if cfg is None:return base.copy()
    s=b.decision(r)
    # Extra left-vs-foot witness only replaces motion evidence for left rescue.
    s["motion"]=.7*r["motion"]+.3*r["left"]*r["left_vs_foot"]
    p=old.baseline(s,*cfg)
    return np.where((base==0)&(p==1),1,base)

def command(scores,method,cfg):
    if method.startswith("left_"):
        base=b.commands(scores["power"],BASE);source="adaptive_"+method.split("_")[1]
        return [left_only(r,p,cfg) for r,p in zip(scores[source],base)]
    return b.commands(scores[method],cfg)

class Audit(b.Evaluation):
    def __init__(self,rows):
        super().__init__(rows)
        self.days={}
        for p,j in sorted({(r["person"],r["date"]) for r in rows}):
            ix=[i for i,r in enumerate(rows) if (r["person"],r["date"])==(p,j)]
            self.days[p,j]=(ix,old.RiskAudit([rows[i] for i in ix]))
    def dayrisk(self,cmd):
        return {k:a.metric([cmd[i] for i in ix]) for k,(ix,a) in self.days.items()}
    def strict(self,z,base,people,days):
        if not self.acceptable(z,base,people):return False
        return all(old.passes(v) and old.compare(days[k],v)["no_increase"] for k,v in self.dayrisk(z).items())

def choose(scores,methods):
    a=Audit(scores["power"]);basecmd=b.commands(scores["power"],BASE);bm=a.metric(basecmd);bp=a.risks(basecmd);bd=a.dayrisk(basecmd);bt=old.totals(bm)
    choices={}
    for method in methods:
        best=None
        for cfg in GRID:
            cmd=command(scores,method,cfg);q=a.metric(cmd);z=old.totals(q)
            if z["correct"]<=bt["correct"] or z["left_correct"]<bt["left_correct"] or z["right_correct"]<bt["right_correct"]:continue
            if not a.strict(cmd,bm,bp,bd):continue
            rank=(z["left_correct"],z["correct"],*old.rank(q)[1:],*cfg)
            if best is None or rank>best[0]:best=(rank,cfg,z)
        choices[method]=None if best is None else dict(config=best[1],totals=best[2])
    return choices

def personal(setup,shared):
    output={}
    for p,z in sorted(setup.items()):
        q={}
        for stage,hold,methods in (("single",z["first_hold"],("topology","adaptive_single","left_single")),
                                   ("multi",z["multi_hold"],("topology_multi","adaptive_multi","left_multi"))):
            if not hold:continue
            scores,_=m.score(hold,shared,{p:z})
            q[stage]=choose(b.pri(scores),methods)
        output[p]=q
    return output

def select_person(scores,policies,stage):
    cmd=[]
    for i,r in enumerate(scores["power"]):
        options=policies.get(r["person"],{}).get(stage,{})
        best=None
        for method,v in options.items():
            if v is None:continue
            z=v["totals"];rank=(z["left_correct"],z["correct"],z["right_correct"],-z["wrong"],-z["false_trials"])
            if best is None or rank>best[0]:best=(rank,method,v["config"])
        one={k:[v[i]] for k,v in scores.items()}
        cmd.extend(command(one,best[1],best[2]) if best else b.commands(one["power"],None))
    return cmd

def quality(rows):
    out={}
    for p,j in sorted({(r["person"],r["date"]) for r in rows}):
        rr=[r for r in rows if (r["person"],r["date"])==(p,j)]
        y=[];k={name:[] for name,_,_ in m.HEADS};total=0;unavailable=0
        for r in rr:
            q=r["phase"]==dd.LATE
            for c,tid in sorted(set(zip(r["y"][q],r["trial"][q]))):
                ix=q&(r["trial"]==tid)&(r["y"]==c);total+=1
                ix&=r["ok"]&np.isfinite(r["direction"])
                if not ix.any():unavailable+=1;continue
                y.append(c)
                for name in k:k[name].append(float(r[name][ix].mean()))
        y=np.asarray(y);k={a:np.array(v) for a,v in k.items()};z=dict(total=total,unavailable=unavailable)
        for name,score,classes,target in (("left_right","direction",(1,2),(2,)),("left_feet","left_vs_foot",(1,3),(1,)),
                ("right_feet","right_vs_foot",(2,3),(2,)),("hand_nonhand","motion",(0,1,2,3,4,5,6),(1,2))):
            ix=np.isin(y,classes);truth=np.isin(y[ix],target);v=k[score][ix]
            if len(set(truth))<2:continue
            bins=np.minimum((v*5).astype(int),4);ece=sum(float((bins==i).mean())*abs(float(v[bins==i].mean()-truth[bins==i].mean())) for i in range(5) if (bins==i).any())
            z[name]=dict(auc=float(roc_auc_score(truth,v)),brier=float(np.mean((v-truth)**2)),ece=ece,n=len(v),
                         high_conf_wrong=int((((v>=.8)&~truth)|((v<=.2)&truth)).sum()))
        q=np.isin(y,[1,2,3])
        if set(y[q])=={1,2,3}:
            pred=np.argmax(np.stack([k[h][q] for h in ("left","right","foot")],1),1)+1
            z["effector_balanced_accuracy"]=float(balanced_accuracy_score(y[q],pred))
        out[f"{p}/day{j}"]=z
    return out

def left_failure(rows,cfg):
    z={}
    for r in rows:
        s=b.decision(r);cmd=old.baseline(s,*cfg)
        for t in np.unique(r["trial"][r["y"]==1]):
            q=(r["trial"]==t)&(r["y"]==1);v=q&r["ok"]&np.isfinite(s["motion"])&np.isfinite(s["direction"])
            if (cmd[q]==2).any():reason="wrong_right"
            elif (cmd[q]==1).any():reason="correct_left"
            elif not v.any():reason="no_eligible_window"
            elif not (s["motion"][v]>=cfg[0]).any():reason="weak_motion"
            elif not (s["direction"][v]<=1-cfg[1]).any():reason="weak_left_direction"
            else:reason="noncoincident_or_insufficient_persistence"
            z[reason]=z.get(reason,0)+1
    return z

def report(scores,selection,policies,drift,external=False):
    rows=scores["power"];base=b.commands(rows,BASE);z={"matched_power":base,"prior_topology":b.commands(scores["topology"],TOPOLOGY)}
    enabled=[k for k in METHODS if not external or k in ("topology","adaptive_single","left_single")]
    for name in ("power",*enabled):
        z["fixed_"+name]=command(scores,name,FIXED)
    for k in enabled:
        v=selection[k];z["global_"+k]=command(scores,k,None if v is None else v["config"])
    z["personal_single"]=select_person(scores,policies,"single")
    if not external:z["personal_multiday"]=select_person(scores,policies,"multi")
    out={}
    audit=Audit(rows);bd=audit.dayrisk(base)
    for k,x in z.items():
        s=summarize(rows,x,base);q=audit.dayrisk(x)
        s["day_constraints"]={f"{p}/day{j}":dict(absolute=old.passes(v),paired=old.compare(bd[p,j],v)["no_increase"]) for (p,j),v in q.items()}
        s["all_dates_pass"]=all(all(v.values()) for v in s["day_constraints"].values())
        s["observed_hierarchical_gain"]=s["observed_safe_gain"] and s["all_dates_pass"]
        out[k]=s
    coverage=dict(people=len({r["person"] for r in rows}),runs=len(rows),windows=sum(len(r["ok"]) for r in rows),
        rejected=sum(int((~r["ok"]).sum()) for r in rows),trials={str(c):sum(len(np.unique(r["trial"][r["y"]==c])) for r in rows) for c in sorted({int(c) for r in rows for c in np.unique(r["y"])})})
    return dict(methods=out,coverage=coverage,confidence={k:quality(v) for k,v in scores.items() if not external or k in ("power","topology","adaptive_single")},
         left_failure={k:left_failure(v,FIXED) for k,v in scores.items() if not external or k in ("power","topology","adaptive_single")},drift=drift)
def show(name,r):
    print(name,"COVERAGE",r["coverage"],flush=True)
    for k,v in r["methods"].items():print(name,k,v["totals"],"budget",v["budget"],"paired",v["paired"]["no_increase"],"people",v["all_people_pass"],"dates",v["all_dates_pass"],"gain",v["observed_hierarchical_gain"],flush=True)
    for k,rows in r["confidence"].items():
        z={h:{f:round(float(np.mean([v[h][f] for v in rows.values() if h in v])),4) for f in ("auc","brier","ece")} for h in ("left_right","left_feet","right_feet","hand_nonhand") if any(h in v for v in rows.values())}
        print(name,k,"CONFIDENCE",z,flush=True)
def bands(setup):
    return {p:{k:h.bands for k,h in z["models"].items() if h.mode=="adaptive"} for p,z in setup.items()}
def holdstats(setup,shared):
    result={}
    for stage,k in (("first_hold","adaptive_single"),("multi_hold","adaptive_multi")):
        rows=[r for z in setup.values() for r in z[stage]]
        if rows:
            score,_=m.score(rows,shared,setup)
            result[stage]=quality(b.pri(score)[k])
    return result

def run(path,wrcc_people):
    path.mkdir(parents=True,exist_ok=True)
    lock(path/"frozen_protocol.json",dict(POLICY,wrcc_people=wrcc_people))
    fc=group("fit",True);fl=group("fit",False)
    donors=[r for r in fc if r["date"]==d.first(int(r["person"].split("-")[1]))]
    refs={p:m.ref(m.split([r for r in donors if r["person"]==p],"zhou")[0]) for p in sorted({r["person"] for r in donors})}
    shared={mode:m.HeadModel(donors+fl,refs,mode) for mode in ("power","topology","adaptive")}
    vc=m.setups(group("validation",True),shared);vp,vl=final_blocks(group("validation",False));v,vd=m.score(vl,shared,vc,vp);v=b.pri(v)
    selection=choose(v,METHODS);print("VALIDATION SELECTED",selection,flush=True)
    rc=m.setups(group("replay",True),shared);rp=personal(rc,shared)
    wc=m.setups(group("external",True),shared);wp=personal(wc,shared)
    donor14=w.donor_rows()
    refs14={p:m.ref(m.split([r for r in donor14 if r["person"]==p],"zhou")[0]) for p in sorted(refs)}
    shared14={mode:m.HeadModel(donor14,refs14,mode) for mode in ("power","topology","adaptive")}
    wm=w.manifest()
    # Unseen trial outcomes are not passed to any estimator or threshold selector.
    wr=[w.load(p,wm) for p in wrcc_people]
    wr_cal=[m.subset(r,r["trial"]<60) for r in wr]
    x=m.setups(wr_cal,shared14);xp=personal(x,shared14)
    frozen=dict(global_config=selection,replay_personal=rp,wang_personal=wp,wrcc_personal=xp,
                shared_bands=shared["adaptive"].bands,shared14_bands=shared14["adaptive"].bands,replay_bands=bands(rc),wang_bands=bands(wc),wrcc_bands=bands(x))
    lock(path/"frozen_thresholds.json",frozen)
    validation=report(v,selection,{},vd);show("validation",validation)
    pp,zz=final_blocks(group("replay",False));s,dr=m.score(zz,shared,rc,pp);replay=report(b.pri(s),selection,rp,dr);show("zhou_replay",replay)
    pp,zz=final_blocks(group("external",False));s,dr=m.score(zz,shared,wc,pp);wang=report(b.pri(s),selection,wp,dr,True);show("wang_repeat",wang)
    pp,zz=final_blocks(wr);s,dr=m.score(zz,shared14,x,pp);wrcc=report(b.pri(s),selection,xp,dr,True);show("wrcc_fresh",wrcc)
    lock(path/"metrics.json",dict(policy=POLICY,frozen=frozen,validation=validation,replay=replay,wang=wang,wrcc=wrcc,
        held_confidence={"zhou":holdstats(rc,shared),"wang":holdstats(wc,shared),"wrcc":holdstats(x,shared14)},release=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v4.9.0"));p.add_argument("--wrcc-people",nargs="+",type=int,default=list(w.PEOPLE))
    a=p.parse_args()
    if len(set(a.wrcc_people))!=len(a.wrcc_people) or not set(a.wrcc_people)<=set(w.PEOPLE):raise ValueError("Invalid independent cohort")
    run(a.report,a.wrcc_people)
