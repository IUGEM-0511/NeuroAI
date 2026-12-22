"""v3.5 chronological matched replay and untouched Weibo2014 transfer."""
import argparse,json,time
from pathlib import Path
import numpy as np
from . import cross_day as cd
from . import spatial_conflict as sc
from . import personal_calibration as pc
from . import openbmi_scale_data as offline
from . import openbmi_scale_benchmark as base
from . import openbmi_online_data as online31
from . import openbmi_calibration_data as online32
from . import openbmi_calibration_benchmark as met
from . import temporal_hard_benchmark as v33
from . import decoupled_benchmark as v34
from . import decoupled as isolated
from . import split_risk as split
from . import weibo_split_data as weibo

REPORT=Path("reports/v3.5.0")
PRIOR=Path("reports/v3.4.0")
NAMES=("baseline","v33_fixed","v34_fixed","v34_frozen","split_raw_direct","split_calibrated_direct","joint_fixed","joint_frozen","split_fixed","split_frozen","selected_policy")

class Pair:
    def __init__(self,donors,source,target=None):
        self.prior=v34.Pair(donors,source,target)
        self.split=split.Learner(self.prior.old,donors,target)
        self.target=target
    def evaluate(self,z,ref=None):
        ref=z["ref"] if ref is None else ref
        old=self.prior.evaluate(z,ref)
        r=self.split.evaluate(z,ref,old["base"],bool(z["ref_ok"]) if self.target is None else True)
        r["old"]=old;return r

def predictions(r,lock,previous,diagnostic=False):
    old=v34.prediction(r["old"],previous["v34"],previous["v33"])
    raw=sc.decode(r["raw"]);s=sc.decode(r["scores"])
    raw[~r["ok"]]=-1;s[~r["ok"]]=-1
    if r["profile"] is None:s=r["base"].copy()
    return dict(baseline=r["base"].copy(),v33_fixed=old["v33_fixed"],v34_fixed=old["v34_fixed"],v34_frozen=old["v34_frozen"],
                split_raw_direct=raw,split_calibrated_direct=s,
                joint_fixed=split.recover(r,[split.FIXED]*2,False),joint_frozen=split.recover(r,lock["joint"]["params"],False),
                split_fixed=split.recover(r,[split.FIXED]*2),split_frozen=split.recover(r,lock["independent"]["params"]),
                selected_policy=r["base"].copy())

def scope(r):
    """Keep exact supported task denominator; other motor tasks never become rest."""
    use=(r["y"]>=0)&(r["y"]<=2);n=len(use)
    return {k:(v[use] if isinstance(v,np.ndarray) and v.ndim and len(v)==n else v) for k,v in r.items() if k!="old"}

def evaluate_record(r,p):
    """Only for aggregate evaluation; no labels enter inference."""
    use=(r["y"]>=0)&(r["y"]<=2)
    z=scope(r);return z,{k:v[use] for k,v in p.items()}

def error_audit(records,preds,name):
    out={}
    for a,b in sc.PAIRS:
        count=0;motion=[];direction=[];high_both=0
        for r,p in zip(records,preds):
            m,h=split.confidence(r["scores"],b)
            take=(r["y"]==a)&(p[name]==b)&(r["base"]!=b)
            count+=int(take.sum());motion.extend(m[take]);direction.extend(h[take]);high_both+=int((take&(m>=.70)&(h>=.70)).sum())
        out[f"{a}->{b}"]=dict(new_wrong=count,median_motion=float(np.median(motion)) if count else None,
                              median_direction=float(np.median(direction)) if count else None,both_at_least_70=high_both,
                              failure="false movement on rest" if a==0 else "wrong hand conditional on movement")
    return out

def summary(records,lock,previous,diagnostic=False):
    pp=[predictions(r,lock,previous,diagnostic) for r in records]
    scoped=[evaluate_record(r,p) for r,p in zip(records,pp)]
    rr=[v[0] for v in scoped];pred=[v[1] for v in scoped];y=np.concatenate([r["y"] for r in rr])
    counts={k:cd.counts(y,np.concatenate([p[k] for p in pred])) for k in NAMES}
    pairs={k:sc.paired(rr,[p[k] for p in pred]) for k in NAMES if k!="baseline"}
    auc={k:{"motion":[],"direction":[]} for k in ("raw","calibrated")}
    brier={k:{"motion":[],"direction":[]} for k in auc}
    for r in rr:
        if r["profile"] is None:continue
        y=r["y"];ok=r["ok"];h=ok&(y>0)
        for k,s in (("raw",r["raw"]),("calibrated",r["scores"])):
            auc[k]["motion"].append(met.binary_auc(y[ok]>0,s[ok,0]));auc[k]["direction"].append(met.binary_auc(y[h]==2,s[h,1]))
            if pc.support(y[ok]):
                e=(s[:,0]-(y>0))**2;f=(s[:,1]-(y==2))**2
                brier[k]["motion"].append(float(.5*e[ok&(y==0)].mean()+.25*e[ok&(y==1)].mean()+.25*e[ok&(y==2)].mean()))
                brier[k]["direction"].append(float(.5*f[ok&(y==1)].mean()+.5*f[ok&(y==2)].mean()))
    ood={}
    for label in (3,4,5,6):
        n=sum(int((r["y"]==label).sum()) for r in records)
        if not n:continue
        ood[str(label)]=dict(total=n,rejected_quality=sum(int(((r["y"]==label)&~r["ok"]).sum()) for r in records),
            non_target_command={k:sum(int(((r["y"]==label)&(p[k]>0)).sum()) for r,p in zip(records,pp)) for k in NAMES})
    return dict(people=len(rr),segments=sum(len(r["y"]) for r in rr),all_segments=sum(len(r["y"]) for r in records),
                rejected=sum(int((~r["ok"]).sum()) for r in rr),supported=sum(r["profile"] is not None for r in rr),
                methods=counts,paired=pairs,auc={k:{j:met.aggregate(v) for j,v in d.items()} for k,d in auc.items()},
                brier={k:{j:met.aggregate(v) for j,v in d.items()} for k,d in brier.items()},
                error_audit={k:error_audit(rr,pred,k) for k in ("v34_fixed","v34_frozen","joint_frozen","split_fixed","split_frozen")},
                out_of_scope=ood,diagnostic=diagnostic)

def freeze(records):
    rr=[scope(r) for r in records]
    return dict(independent=split.select(rr),joint=split.select(rr,False))

def screen(records,lock,fresh=False):
    rr=[scope(r) for r in records];params=lock["independent"]["params"]
    if not any(p is not None for p in params):return dict(empirical=False,statistical=False,promoted=False,reason="no_development_candidate")
    d=sc.paired(rr,[split.recover(r,params) for r in rr])
    bound={f"{a}->{b}":cd.upper_binomial(d[f"{a}->{b}"]["people_new"],d[f"{a}->{b}"]["people"],sc.ALPHA) for a,b in sc.PAIRS}
    return dict(empirical=bool(sc.strict(d)),statistical=bool(fresh and sc.strict(d) and all(v<=sc.BUDGET for v in bound.values())),
                promoted=False,comparison=d,upper=bound,reason="offline cue-defined study; no deployment promotion")

def run(cache=offline.CACHE,o31=online31.CACHE,o32=online32.CACHE,external=weibo.CACHE,report=REPORT,openbmi_only=False):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    expected=json.loads((PRIOR/"metrics.json").read_text()) if (PRIOR/"metrics.json").exists() else None
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR];source=base.Donors(donors);models={}
    def model(p):
        if p not in models:models[p]=Pair(donors,source,get(p,1))
        return models[p]
    def off(ids):return [model(p).evaluate(get(p,2),model(p).target["ref"]) for p in ids]
    dev=off(offline.DEV);src=Pair(donors,source);sd=[src.evaluate(get(p,2)) for p in offline.DEV]
    def prior_lock(rr):
        return dict(v33=pc.select([r["old"]["old"] for r in rr]),v34=isolated.select([r["old"] for r in rr]))
    lock=dict(protocol="3.5.0",personal=freeze(dev),source_only=freeze(sd),prior_personal=prior_lock(dev),prior_source=prior_lock(sd),training=[0,40,60,80,100],
              selection="class-wise no-new-error on historical development only",new_dataset="Weibo2014 nm000146 v1.0.3")
    if expected:
        for k,n in (("prior_personal","personal"),("prior_source","source_only")):
            if lock[k]["v34"]!=expected["lock"][n] or lock[k]["v33"]!=expected["lock"]["v33_"+n]:raise ValueError("v3.4 frozen control mismatch")
    p=report/"frozen_policy.json"
    if p.exists() and json.loads(p.read_text())!=lock:raise ValueError("Frozen lock changed")
    p.write_text(json.dumps(lock,indent=2)+"\n")
    print("FROZEN",json.dumps(lock),flush=True)
    a=off(offline.AUDIT);t=off(offline.TEST)
    def on(cache,module):
        m=offline.digest_rows(cache/"online_manifest.json")
        return [model(p).evaluate(module.load(cache,p,m)[0],model(p).target["ref"]) for p in module.PEOPLE]
    r31=on(o31,online31);r32=on(o32,online32)
    groups={k:summary(v,lock["personal"],lock["prior_personal"]) for k,v in dict(development=dev,retrospective_combined=a+t,prior_online_combined=r31,new_online_combined=r32).items()}
    if expected:
        for k,g in groups.items():
            for name in ("baseline","v33_fixed","v34_fixed","v34_frozen"):
                if g["methods"][name]!=expected["groups"][k]["methods"][name]:raise ValueError("Historical replay mismatch "+k+"/"+name)
    result=dict(version="3.5.0",lock=lock,groups=groups,replay_exact=expected is not None,screen=dict(openbmi=screen(a,lock["personal"])),
                data=dict(reused_openbmi=146,new_weibo=0),release=False,openbmi_seconds=round(time.monotonic()-start,2))
    (report/"openbmi_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("OPENBMI COMPLETE",result["openbmi_seconds"],flush=True)
    if openbmi_only:return result
    return finish(result,src,external,report,start)

def finish(result,src,external,report,start):
    lock=result["lock"];rows=weibo.manifest(external)
    out={}
    for relative in (False,True):
        records=[src.evaluate(weibo.load(external,p,rows,relative)) for p in weibo.PEOPLE]
        a=records[:len(weibo.AUDIT)];t=records[len(weibo.AUDIT):]
        tag="relative" if relative else "observed"
        for k,rr in (("audit",a),("final",t),("combined",records)):
            out["weibo_"+tag+"_"+k]=summary(rr,lock["source_only"],lock["prior_source"],relative)
        if not relative:result["screen"].update(weibo_audit=screen(a,lock["source_only"],True),weibo_final=screen(t,lock["source_only"],True))
    result["groups"].update(out)
    result["data"].update(new_weibo=len(weibo.PEOPLE),new_files=len(rows),new_bytes=sum(v["size"] for v in rows.values()),new_weibo_all_segments=out["weibo_observed_combined"]["all_segments"])
    result["seconds"]=round(time.monotonic()-start,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("COMPLETE",result["data"],result["seconds"],flush=True)
    return result

def external_only(cache,external,report):
    start=time.monotonic()
    result=json.loads((report/"openbmi_metrics.json").read_text());lock=json.loads((report/"frozen_policy.json").read_text())
    if result["lock"]!=lock:raise ValueError("Lock changed")
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR];src=Pair(donors,base.Donors(donors))
    dev=[src.evaluate(get(p,2)) for p in offline.DEV]
    if freeze(dev)!=lock["source_only"] or pc.select([r["old"]["old"] for r in dev])!=lock["prior_source"]["v33"] or isolated.select([r["old"] for r in dev])!=lock["prior_source"]["v34"]:raise ValueError("Source lock changed")
    return finish(result,src,external,report,start)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in (("cache",offline.CACHE),("online31",online31.CACHE),("online32",online32.CACHE),("external",weibo.CACHE),("report",REPORT)):p.add_argument("--"+key,type=Path,default=default)
    p.add_argument("--openbmi-only",action="store_true");p.add_argument("--external-only",action="store_true");a=p.parse_args()
    if a.external_only:return external_only(a.cache,a.external,a.report)
    run(a.cache,a.online31,a.online32,a.external,a.report,a.openbmi_only)
if __name__=="__main__":main()
