"""Stage-adaptive personalization; frozen research protocol; new external audits."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from . import autonomous_calibration as ac
from . import autonomous_data as data
from . import fewshot_benchmark as v39
from . import fewshot_personal as f
from . import transfer_risk as risk
from . import openbmi_calibration_benchmark as met

REPORT=Path("reports/v4.0.0")
METHODS=("shared_0","fixed_40","active_20","active_40","chronological_40","random_40")
def records(source,pairs,methods=METHODS):
    out={k:[] for k in methods}
    for d1,d2 in pairs:
        if (d1["domain"],d1["p"],d1["day"],d2["day"])!=(d2["domain"],d2["p"],1,2):raise ValueError("Session identity")
        s1=source.score(d1);s2=source.score(d2)
        keep=np.ones(len(d2["y"]),bool)
        if d2["domain"]=="Wang2025":keep=~np.isin(d2["trial"],np.unique(d2["trial"])[:v39.wang.EARLY])
        ok=f.usable(d2)[keep];base=v39.baseline(s2[keep],ok)
        for k in methods:
            if k=="shared_0":
                s=s2;details=dict(trials=0,good_trials=0,segments=0,enabled={stage:False for stage in f.STAGES})
            elif k=="fixed_40":
                p=f.Personal(source,d1,40,"personal_spatial",s1);s=p.score(source,d2,s2)
                details=dict(trials=p.labeled,good_trials=p.good_trials,segments=p.valid_segments,enabled=p.enabled)
            else:
                mode,n=k.rsplit("_",1);p=ac.Autonomous(source,d1,int(n),mode,s1);s=p.score(source,d2,s2);details=p.details()
            out[k].append(dict(domain=d2["domain"],person=d2["p"],y=d2["y"][keep],ok=ok,base=base,stable=s[keep],aligned=s2[keep],details=details))
    return out
def impact(rs,ps):
    result={}
    for stage in (0,1,2):
        mask_name=("motion","hand","target")[stage];diff=[];worse=0
        for r in rs:
            ok=r["ok"];y=r["y"];q,l=f.stage_labels(y,mask_name);q&=ok
            a=met.binary_auc(l[q],r["aligned"][q,stage]);b=met.binary_auc(l[q],r["stable"][q,stage])
            if a is not None and b is not None:
                diff.append(b-a);worse+=int(b<a-.02)
        result[mask_name]=dict(people=len(diff),median_delta=None if not diff else float(np.median(diff)),deteriorated_gt_002=worse)
    correct=sum(int(((p>0)&(p==r["y"])).sum()) for p,r in zip(ps,rs))
    wrong=sum(int(((p>0)&(p!=r["y"])).sum()) for p,r in zip(ps,rs))
    return dict(stage_impact=result,correct=correct,wrong=wrong)
def added_risk(rs,ps):
    # Person-level any new error by class, one-sided exact descriptive bound.
    # Adjust within cohort across all eight truth strata & both directions.
    out={}
    for j in f.CLASSES:
        for k in (1,2):
            if j==k:continue
            eligible=[(r,p) for r,p in zip(rs,ps) if (r["y"]==j).any()]
            bad=[int(((r["y"]==j)&(p==k)&(r["base"]!=k)).sum()) for r,p in eligible]
            n=len(bad);events=sum(v>0 for v in bad)
            out[f"{j}->{k}"]=dict(people=n,people_with_new_error=events,added=int(sum(bad)),upper95_simultaneous_within_cohort=None if not n else risk.upper_binomial(events,n,.05/14))
    return out
def budgets(rs):
    d=[r["details"] for r in rs];a=[q["trials"] for q in d]
    out=dict(mean=float(np.mean(a)),median=float(np.median(a)),min=min(a),max=max(a),total=sum(a),zero_update=sum(not any(q["enabled"].values()) for q in d),histogram=dict(Counter(map(str,a))))
    if "diagnosis" in d[0]:
        out.update(diagnosis=sum(q["diagnosis"] for q in d),confirmation=sum(q["confirmation"] for q in d),
                   training=sum(q["training"] for q in d),stage_total={k:sum(q["stage_trials"][k] for q in d) for k in f.STAGES},
                   confirmed={k:sum(q["enabled"][k] for q in d) for k in f.STAGES},
                   reasons={k:dict(Counter(q["reasons"][k] for q in d)) for k in f.STAGES},
                   models={k:dict(Counter(q["mode"][k] for q in d)) for k in f.STAGES})
    return out
def summarize(rs,lock,ref):
    s=v39.summary(rs,lock)
    direct=[v39.direct(r) for r in rs];guarded=[v39.direct(r,v39.FIXED) for r in rs];recovery=[v39.candidate(r,lock["params"]) for r in rs]
    s.update(budget=budgets(rs),paired_hand=v39.paired_hand(rs,ref),
             direct_impact=impact(rs,direct),guarded_impact=impact(rs,guarded),recovery_impact=impact(rs,recovery),
             direct_new_risk=added_risk(rs,direct),recovery_new_risk=added_risk(rs,recovery),
             participants=[dict(person=r["person"],details=r["details"]) for r in rs])
    return s
def run(report=REPORT,new=True,exploratory=False):
    methods=METHODS+(("pooled_active_20","pooled_active_40") if exploratory else ())
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    train=v39.sources();source=f.Shared(train)
    cal=records(source,v39.openbmi_pairs(v39.CAL),methods);dev=records(source,v39.openbmi_pairs(v39.DEV),methods)
    ver=v39.apply_verifiers(cal,[dev]);locks={k:v39.select(v) if k!="shared_0" else dict(params=None,eligible=0) for k,v in dev.items()}
    lock=dict(version="4.0.0",methods=list(methods),training=source.decoder.training_counts,
        cal=list(v39.CAL),dev=list(v39.DEV),audit=list(v39.AUDIT),rules=dict(diagnosis=ac.DIAG,confirmation=ac.CONFIRM,pool=ac.POOL,batch=ac.BATCH,minimum_gain=ac.MIN_GAIN,max_class_harm=ac.MAX_HARM,adequate=ac.ADEQUATE,modes=list(ac.MODES)),
        recovery=locks,grid=len(v39.GRID),new_external_protocol=dict(Pan2023="all 14; day1/day2; first 20 cues each excluded for unlabeled reference",PoloHortiguela2025="all 6; static/moving conditions, not claimed separate dates; run0 reference only; run1..10 explicit rest and ankle imagery"))
    path=report/"frozen_policy.json"
    if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Frozen protocol changed")
    path.write_text(json.dumps(lock,indent=2)+"\n");print("FROZEN",locks,flush=True)
    result=dict(version="4.0.0",lock=lock,groups={},release=False)
    groups=[("OpenBMI_audit",lambda:v39.openbmi_pairs(v39.AUDIT)),("Wang2025_audit",v39.wang_pairs)]
    if new:groups +=[("Pan2023_new",lambda:data.pairs("pan")),("PoloHortiguela2025_new",lambda:data.pairs("polo"))]
    for name,get in groups:
        rs=records(source,get(),methods)
        for k,v in rs.items():
            for r in v:r["verify"]=ver[k].score(r)
        ref=rs["shared_0"]
        result["groups"][name]=dict(people=len(ref),segments=sum(len(r["y"]) for r in ref),quality_rejected=sum((~r["ok"]).sum().item() for r in ref),
                                    methods={k:summarize(v,locks[k],ref) for k,v in rs.items()})
        print("EVALUATED",name,{k:(v["budget"]["mean"],v["auc"]["motion"]["median"],v["auc"]["hand"]["median"],v["auc"]["target_other"]["median"],v["direct_impact"]["wrong"],v["recovery_impact"]["wrong"],v["screen"]["passed"]) for k,v in result["groups"][name]["methods"].items()},flush=True)
    result["seconds"]=round(time.monotonic()-start,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path);p.add_argument("--historical-only",action="store_true");p.add_argument("--exploratory",action="store_true");a=p.parse_args();run(a.report or (REPORT/"exploratory" if a.exploratory else REPORT),not a.historical_only,a.exploratory)
if __name__=="__main__":main()
