"""Frozen real-signal v4.4 research evaluation; no promotion or hardware commands."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from . import personal_cognition as pc
from . import personal_cognition_benchmark as b
from . import personal_cognition_data as old
from . import physio_evidence as ph
from . import physio_evidence_data as fresh

POLICY=dict(version="4.4.0",split={"shin_a":[15,7],"cmx":[10,6],"net":[9,5]},
            risk=b.POLICY["risk"],motion_grid=b.POLICY["motion_grid"],direction_grid=b.POLICY["direction_grid"],
            verified="same-band central attenuation >=0.5 dB and central-control contrast >=0.25 dB; lateral hemisphere agreement required for both sides",
            reference="Day 1 NET runs 1/2 labeled onboarding. Train/val day 2 run 2; test day 4 run 2. First run rest-only refresh on target day, drift >=1 dB, 50% blend. No target-day motor labels for refresh. Historical Shin/CMx split unchanged.",
            candidates=["baseline","physio","verified","control","refreshed"],
            paired_validation=True,release=False)

def people_for(domain,rows):
    grouped={}
    for p in sorted({r["person"] for r in rows},key=lambda v:int(v.split("-")[-1])):
        r=[a for a in rows if a["person"]==p]
        if domain in ("shin_a","cmx"):
            cal,audit=pc.selection(rows,domain,p);ref=[]
        elif domain=="net":
            cal=[a for a in r if a["session"]=="01"]
            # The user's later day varies only by participant split, not by outcome.
            target="02" if len(grouped)<14 else "04"
            ref=[a for a in r if a["session"]==target and a["task"]=="01"]
            audit=[a for a in r if a["session"]==target and a["task"]=="02"]
        elif domain=="longrest":
            cal=[a for a in r if a["session"]=="0"];ref=[];audit=[a for a in r if a["session"] in ("1","2")]
        else:raise ValueError("Unknown domain")
        if not cal or not audit:raise ValueError("Missing split")
        grouped[p]=(ph.safe_profile(domain,cal),cal,ref,audit)
    return grouped

def calibrate(rows,has_direction,base=None):
    best=None
    for t in POLICY["motion_grid"]:
        for c in POLICY["direction_grid"] if has_direction else [1.01]:
            m,_=b.audit(rows,t,c)
            if not b.passes(m) or (base is not None and not b.comparison(base,m)["no_increase"]):continue
            v=b.totals(m);rank=(v["correct_direction"] if has_direction else v["motor_hits"],v["motor_hits"],-v["false_trials"],-v["false_episodes"],-v["wrong_direction"],t+c)
            if best is None or rank>best[0]:best=(rank,t,c,m,v)
    if best is None:raise ValueError("Abstention not feasible")
    _,t,c,m,v=best
    return dict(motion=t,direction=c,validation=m,totals=v)

def summarize(rows,frozen):
    m,detail=b.audit(rows,frozen["motion"],frozen["direction"],True)
    coverage=sum(int(np.isfinite(r["motion"]).sum()) for r in rows)
    return dict(metrics=m,totals=b.totals(m),budget_pass=b.passes(m),auc=b.auc(rows),scored_frames=coverage,
                total_frames=sum(len(r["end"]) for r in rows),records=detail)

def diagnostic_rows(people,ids,domain,context):
    xx=[];yy=[];gg=[]
    for p in ids:
        for r in people[p][-1]:
            q=np.isin(r["y"],list(pc.NEGATIVE|pc.POSITIVE))&np.isfinite(r["on"])
            if not q.any():continue
            end=r["end"][q];on=r["on"][q]
            # Annotation timestamps and file identity ONLY in a negative-control
            # diagnostic, strictly excluded from all candidate inference features.
            f=np.column_stack([end-on,end/r["end"][-1]])
            if context and domain!="net":
                cat=["imagery","arithmetic"] if domain=="shin_a" else ["mentalarithmetic","nback","motorimagery"] if domain=="cmx" else ["02"]
                task="arithmetic" if domain=="shin_a" and r["session"].endswith("arithmetic") else r["task"]
                f=np.column_stack([f,np.tile([task==k for k in cat],(len(f),1))])
            xx.append(f);yy.append(r["y"][q]);gg.extend([p]*len(f))
    return np.concatenate(xx),np.concatenate(yy),np.asarray(gg)

def confounds(people,fit,test,domain):
    out={}
    for context in (False,True):
        x,y,g=diagnostic_rows(people,fit,domain,context);model=pc.Head(x,y,g)
        x,y,g=diagnostic_rows(people,test,domain,context);s=model.score(x);a={}
        for p in test:
            q=g==p;z=np.isin(y[q],list(pc.POSITIVE))
            if len(np.unique(z))==2:a[p]=float(roc_auc_score(z,s[q]))
        out["time_and_file" if context else "time_only"]=dict(per_person=a,macro=float(np.mean(list(a.values()))) if a else None)
    return out

def event_rhythm(people,ids,domain):
    """Retrospective paired pre/task/post diagnostic, never a score input."""
    if domain!="shin_a":return {"available":False,"reason":"NET intertrial gaps too short for clean 2s pre/post baseline; CMx exact MI duration unknown"}
    by={};duration=10 if domain=="shin_a" else 5
    for p in ids:
        values=[]
        for r in people[p][-1]:
            power=ph.region_power(r["x"],domain);end=r["end"];ok=r["ok"]
            for tr in np.unique(r["trial"][np.isin(r["y"],list(pc.POSITIVE))]):
                q=(r["trial"]==tr)&np.isin(r["y"],list(pc.POSITIVE))
                if not q.any():continue
                onset=float(r["on"][q][0]);c=int(r["y"][q][0])
                other=np.unique(r["on"][np.isfinite(r["on"])])
                previous=other[other<onset];following=other[other>onset]
                prev_end=max(previous)+duration if len(previous) else 0.
                next_start=min(following) if len(following) else np.inf
                pre=ok&(end>=onset-4)&(end<=onset-1)&(end-2>=prev_end)&(r["y"]<0)
                late=ok&q&(end>=onset+3)
                if pre.sum()<2 or late.sum()<2:continue
                base=np.median(power[pre],0);dv=np.median(power[late],0)-base
                contra=1 if c==1 else 0;ipsi=1-contra
                post=ok&(end>=onset+duration+2)&(end<=onset+duration+4)&(end<=next_start)&(r["y"]<0)
                # The full two-second window must lie after the event; for NET
                # a short intertrial interval cannot establish clean rebound.
                pm=float(np.mean(np.median(power[post],0)[2:4,contra]-base[2:4,contra])) if domain=="shin_a" and post.sum()>=2 else None
                values.append(dict(side=c,mu_contra=float(dv[1,contra]),mu_ipsi=float(dv[1,ipsi]),mu_control=float(np.mean(dv[1,2:])),beta_contra=float(np.mean(dv[2:4,contra])),post_beta=pm))
        if values:
            by[p]=dict(trials=len(values),**{k:float(np.median([a[k] for a in values if a[k] is not None])) if any(a[k] is not None for a in values) else None for k in ("mu_contra","mu_ipsi","mu_control","beta_contra","post_beta")})
    return dict(available=bool(by),per_person=by,macro_median={k:float(np.median([a[k] for a in by.values() if a[k] is not None])) if any(a[k] is not None for a in by.values()) else None for k in ("mu_contra","mu_ipsi","mu_control","beta_contra","post_beta")},trials=sum(v["trials"] for v in by.values()))

def long_audit(heads,thresholds,report):
    rows=fresh.records("longrest");people=people_for("longrest",rows);ids=list(people)
    results={}
    for name in ("baseline","physio","verified","refreshed"):
        if name=="baseline":r=ph.baseline_predict(people,ids,heads[name],local=False)
        else:r,_=ph.predict(people,ids,"feat",heads[name],verified=name in ("verified","refreshed"),refresh=False,local=False)
        v=summarize(r,thresholds[name]);m=v["metrics"]["0"];hours=m["seconds"]/3600;events=m["episodes"]
        v.update(hours=hours,episodes_per_hour=events/hours,poisson_upper95=float(chi2.ppf(.95,2*(events+1))/(2*hours)),no_motor_training=True)
        results[name]=v
        print("longrest",name,"hours",hours,"episodes",events,"rate",v["episodes_per_hour"],flush=True)
    for n,v in results.items():v["paired_risk"]=b.comparison(results["baseline"]["metrics"],v["metrics"])
    out=dict(people=len(ids),profile_ready=sum(v[0] is not None for v in people.values()),segments=2*len(ids),raw_quality_frames=sum(int(r["ok"].sum()) for p in ids for r in people[p][-1]),results=results,release=False,
             note="Held external preprocessed eyes-closed rest. First 5-min segment personal baseline only, later two independently replayed. No target-device MI labels or threshold retuning. Poisson upper bound descriptive under independence/homogeneous rate assumption, not guaranteed safety.")
    (report/"longrest_metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def run(domain,report):
    report.mkdir(parents=True,exist_ok=True);lock=report/"frozen_protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=POLICY:raise ValueError("Protocol changed")
    lock.write_text(json.dumps(POLICY,indent=2)+"\n")
    rows=fresh.records(domain) if domain=="net" else old.records(domain);people=people_for(domain,rows);ids=list(people)
    n,m=POLICY["split"][domain];fit=ids[:n];val=ids[n:n+m];test=ids[n+m:];hand=domain=="shin_a"
    print(domain,"split",len(fit),len(val),len(test),"profile-ready",sum(v[0] is not None for v in people.values()),flush=True)
    # Baseline same architecture/split as v4.3 for Shin & CMx; all new candidates
    # must fit same empirical risk budget and not exceed class risks on validation.
    heads={"baseline":ph.baseline_train(people,fit,hand)}
    v=ph.baseline_predict(people,val,heads["baseline"]);frozen={"baseline":calibrate(v,hand)}
    print(domain,"baseline validation",frozen["baseline"]["totals"],flush=True)
    heads["physio"]=ph.train(people,fit,"feat",hand)
    heads["verified"]=heads["physio"]
    heads["control"]=ph.train(people,fit,"control",False)
    if domain=="net":heads["refreshed"]=ph.train(people,fit,"feat",False,refresh=True)
    for name in heads:
        if name=="baseline":continue
        r,_=ph.predict(people,val,"control" if name=="control" else "feat",heads[name],verified=name in ("verified","refreshed"),refresh=name=="refreshed")
        frozen[name]=calibrate(r,hand and name!="control",frozen["baseline"]["validation"] if name!="control" else None)
        print(domain,name,"validation",frozen[name]["motion"],frozen[name]["direction"],frozen[name]["totals"],flush=True)
    path=report/f"{domain}_thresholds.json"
    if path.exists() and json.loads(path.read_text())!=frozen:raise ValueError("Frozen thresholds changed")
    path.write_text(json.dumps(frozen,indent=2)+"\n")
    results={};drift={}
    for name in heads:
        if name=="baseline":r=ph.baseline_predict(people,test,heads[name])
        else:r,diag=ph.predict(people,test,"control" if name=="control" else "feat",heads[name],verified=name in ("verified","refreshed"),refresh=name=="refreshed");drift.update(diag)
        results[name]=summarize(r,frozen[name]);print(domain,name,"audit",results[name]["totals"],"budget",results[name]["budget_pass"],flush=True)
    for n,v in results.items():v["paired_risk"]=b.comparison(results["baseline"]["metrics"],v["metrics"])
    out=dict(domain=domain,people=len(ids),split=dict(fit=fit,validation=val,audit=test),profile_ready={p:v[0] is not None for p,v in people.items()},thresholds=frozen,
             methods=results,drift=drift,confound_diagnostics=confounds(people,fit,test,domain),event_rhythm=event_rhythm(people,test,domain),
             raw_quality_frames=sum(int(r["ok"].sum()) for p in test for r in people[p][-1]),release=False)
    (report/f"{domain}_metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if domain=="net":long_audit(heads,frozen,report)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("domain",choices=["shin_a","cmx","net"]);p.add_argument("--report",type=Path,default=Path("reports/v4.4.0"));a=p.parse_args();run(a.domain,a.report)
