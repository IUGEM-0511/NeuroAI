"""v4.6 frozen subject-disjoint, later-date replay (no device output)."""
import argparse,json
from pathlib import Path
import numpy as np
from . import delayed_intent_data as d
from . import delayed_intent as m

POLICY=dict(version="4.6.0",split=d.SPLIT,metadata_exclusions={str(k):v for k,v in d.EXCLUDED.items()},channels=list(d.CHANNELS),bands=[list(b) for b in d.BANDS],
    days={"graz":"all six runs on each of two dates, original competition 2a paradigm",
          "zhou":"first three runs on first and seventh dates; subjects 1-12 corrected 41 EEG cap only"},
    reference="Entire separate first date, explicit blank, fixation and instructed idle; labeled first-date training for individual heads. Shared fit subjects' later date only. Validation and audit later dates disjoint people.",
    primary="Fully-contained late-task windows; Graz arrow off at 1.25s, washout to 1.5s, stop 4s; Zhou late-task 1.5-5s (arrow offset unverified). Negatives fixation/blank/idle and other effector, scored event-conditioned not asynchronous.",
    early="Both: 0-1.25s after cue; used for nonmotor nuisance fit and comparative AUC; not used as motor command training or primary audit",
    hop=d.HOP,width=d.WIDTH,independent_hops=m.INDEPENDENT_HOPS,continuous_agreement="5 consecutive window scores for delayed recovery; earliest and final full windows are nonoverlapping",
    risk=m.RISK,grids={"motion":list(m.BASE_GRID),"direction":list(m.DIRECTION_GRID),"veto":list(m.VETO_GRID),"recovery":list(m.RECOVERY_GRID),"side":list(m.SIDE_GRID)},
    individual_model="Shared full bandpower baseline, individuals' earlier date heads (60/40); local physiological features and shared negative-only residual plus earlier-date personal residual; out-of-person hard negatives in fit only",
    release=False)

def lock(p,value):
    z=json.loads(json.dumps(value))
    if p.exists() and json.loads(p.read_text())!=z:raise ValueError(f"Frozen file differs: {p}")
    p.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")

def rows(phase):
    manifests={k:d.manifest(k) for k in d.BASE};cal=[];later=[]
    for rec in d.records():
        part,domain,p,j,run,_=rec
        if part!=phase:continue
        r=d.load(rec,manifests[domain]);r.update(person=f"{domain}-{p}",domain=domain,run=run)
        (cal if j==0 else later).append(r)
    phys={}
    for person in sorted({r["person"] for r in cal}):
        z=[r for r in cal if r["person"]==person]
        p=m.personal_profile(np.concatenate([r["x"] for r in z]),np.concatenate([r["y"] for r in z]),np.concatenate([r["ok"] for r in z]))
        rr=[r for r in later if r["person"]==person];pv={}
        for stage in (d.EARLY,d.LATE):
            info={}
            for side in m.HAND:
                q=[r["x"][r["ok"]&(r["phase"]==stage)&(r["y"]==side)] for r in rr]
                a=np.concatenate(q)
                if p is None or not len(a):continue
                # Power is natural log; convert difference to dB. Contralateral
                # C4 for left imagery and C3 for right imagery.
                c,i=(11,7) if side==1 else (7,11)
                db=10/np.log(10)*(a-p[0])
                info[str(side)]=dict(contralateral_mu_db=float(np.median(db[:,c,2])),
                    ipsilateral_mu_db=float(np.median(db[:,i,2])),
                    contra_minus_ipsi_mu_db=float(np.median(db[:,c,2]-db[:,i,2])),
                    contra_minus_ipsi_beta_db=float(np.median(db[:,c,3:5]-db[:,i,3:5])))
            pv["early" if stage==d.EARLY else "late"]=info
        phys[person]=pv
        for r in z+rr:
            if p is None:r["ok"][:]=False
            else:r["x"]=m.normalize(r["x"],p)
    return cal,later,phys

def coverage(rows):
    out={}
    for r in rows:
        p=r["person"];v=out.setdefault(p,dict(runs=0,windows=0,quality_rejected=0,early=0,late=0,negative=0))
        v["runs"]+=1;v["windows"]+=len(r["ok"]);v["quality_rejected"]+=int((~r["ok"]).sum())
        for key,stage in (("early",d.EARLY),("late",d.LATE),("negative",d.NEGATIVE)):v[key]+=int((r["phase"]==stage).sum())
    return out

def summary(rows,p):
    a=m.RiskAudit(rows).metric(p)
    per={}
    for person in sorted({r["person"] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r["person"]==person]
        per[person]=m.RiskAudit([rows[i] for i in ix]).metric([p[i] for i in ix])
    return dict(metrics=a,totals=m.totals(a),budget=m.passes(a),per_person=per,
        local_people=sorted({r["person"] for r in rows if r["local"]}))

def restoration(rows,base,new):
    result={}
    for dom in sorted({r["domain"] for r in rows}):
        v={str(c):dict(restored=0,lost=0) for c in m.HAND}
        for r,b,z in zip(rows,base,new):
            if r["domain"]!=dom:continue
            for c in m.HAND:
                for trial in np.unique(r["trial"][r["y"]==c]):
                    q=(r["trial"]==trial)&(r["y"]==c);old=b[q];nt=z[q]
                    oc=(old==c).any() and not (old==3-c).any()
                    nc=(nt==c).any() and not (nt==3-c).any()
                    v[str(c)]["restored"]+=int(not (old>0).any() and nc)
                    v[str(c)]["lost"]+=int(oc and not nc)
        result[dom]=v
    return result

def run(report):
    report.mkdir(parents=True,exist_ok=True)
    lock(report/"frozen_protocol.json",POLICY)
    fc,fit,_=rows("fit");vc,val,vphys=rows("validation")
    heads=m.fit(fit);val_scores=m.score(vc,val,heads);f=m.calibrate(m.primary(val_scores))
    lock(report/"frozen_thresholds.json",f)
    print("FROZEN", {k:{x:y for x,y in a.items() if x!="metrics"}|m.totals(a["metrics"]) for k,a in f.items()},flush=True)
    # Independent outcomes only loaded after validation thresholds are locked.
    ac,audit,phys=rows("audit");scores=m.score(ac,audit,heads);p=m.primary(scores)
    b=f["baseline"];bp=[m.baseline(r,b["mt"],b["dt"]) for r in p]
    result={"baseline":summary(p,bp)}
    for name in ("veto","delayed"):
        t=f[name];cand=[m.protected(r,c,t["vt"],t["rt"],t["st"]) for r,c in zip(p,bp)]
        v=summary(p,cand);v["paired"]=m.compare(result["baseline"]["metrics"],v["metrics"])
        v["restoration"]=restoration(p,bp,cand)
        v["observed_net_gain"]=bool(v["budget"] and v["paired"]["no_increase"] and
            v["totals"]["correct"]>result["baseline"]["totals"]["correct"] and
            v["totals"]["right_correct"]>=result["baseline"]["totals"]["right_correct"])
        result[name]=v
    lock(report/"coverage.json",dict(fit_cal=coverage(fc),fit_later=coverage(fit),validation_cal=coverage(vc),
        validation_later=coverage(val),audit_cal=coverage(ac),audit_later=coverage(audit)))
    out=dict(policy=POLICY,thresholds=f,methods=result,auc=m.auc_by_phase(scores),
        physiology=phys,validation_auc=m.auc_by_phase(val_scores),
        validation_physiology=vphys,release=False)
    lock(report/"metrics.json",out)
    for name,r in result.items():print(name,r["totals"],"budget",r["budget"],"paired",r.get("paired",{}).get("no_increase"),"restoration",r.get("restoration"),flush=True)
    for dom in d.BASE:
        people=[v for p,v in out["auc"].items() if p.startswith(dom+"-")]
        for phase in ("early","late"):
            keys=sorted({k for v in people for k in v[phase]})
            print(dom,phase,{k:float(np.mean([v[phase][k] for v in people if k in v[phase]])) for k in keys},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v4.6.0"));run(p.parse_args().report)
