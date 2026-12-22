"""Matched v3.4 replay, explicit physical veto and Cho quality diagnostics."""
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
from . import openbmi_calibration_benchmark as metrics
from . import temporal_hard_benchmark as prior
from . import cho_temporal_data as cho
from . import device_quality as quality
from . import decoupled as new

REPORT=Path("reports/v3.4.0")
PRIOR=Path("reports/v3.3.0")
GROUPS=("development","retrospective_combined","prior_online_combined","new_online_combined")
RANKINGS=("v33_mean","v33_temporal","simple_split","isolated")

class Pair:
    def __init__(self,donors,source,target=None):
        self.target=target
        self.heads=source.heads if target is None else source.personalized(target)[0]
        self.old=prior.Learner(donors,self.heads,target)
        self.new=new.Learner(donors,self.heads,target)
    def evaluate(self,z,ref=None):
        ref=z["ref"] if ref is None else ref
        profile=bool(z["ref_ok"]) if self.target is None else True
        if self.target is None:
            r=self.old.evaluate(z,ref,profile=profile)
        else:
            s,_,_=base.full_scores(z,ref,self.heads);b=cd.predict(s);b[~z["ok"]]=-1
            r=self.old.evaluate(z,ref,b,profile=profile)
        n=self.new.evaluate(z,ref,r["base"],profile)
        n["old"]=r
        return n

def rankings(r):
    a=r["old"]["scores"]["mean"];t=r["old"]["scores"]["temporal"]
    p=r["profile"]
    return dict(v33_mean=a,v33_temporal=t,simple_split=np.column_stack([t[:,0],a[:,1]]),
                isolated=pc.fuse(r["paths"],p["weights"]) if p is not None else r["paths"].mean(1))

def prediction(r,lock,old_lock,diagnostic=False):
    old=prior.predict(r["old"],old_lock)
    out=dict(baseline=r["base"].copy(),v33_frozen=old["frozen_recovery"],v33_fixed=old["fixed_recovery"],
             v34_fixed=new.propose(r,pc.FIXED),v34_frozen=new.propose(r,lock["params"]),
             selected_policy=r["base"].copy())
    if not diagnostic:return out
    # Relative-only diagnostic never represents physically accepted commands.
    for k,s in rankings(r).items():
        v=sc.decode(s);v[~r["ok"]]=-1;out["simulated_"+k]=v
    return out

def summary(records,lock,old_lock,diagnostic=False):
    predictions=[prediction(r,lock,old_lock,diagnostic) for r in records]
    y=np.concatenate([r["y"] for r in records])
    methods={k:cd.counts(y,np.concatenate([p[k] for p in predictions])) for k in predictions[0]}
    paired={k:sc.paired(records,[p[k] for p in predictions]) for k in predictions[0] if k!="baseline"}
    a={k:[] for k in RANKINGS};b={k:[] for k in RANKINGS}
    fail=dict(baseline_rejected_true=0,quality=0,no_profile=0,motion=0,hand=0,agreement=0,verifier=0,recovered=0)
    for r in records:
        y=r["y"];ok=r["ok"];pr=r["profile"]
        u=(y>0)&(r["base"]==-1);fail["baseline_rejected_true"]+=int(u.sum());fail["quality"]+=int((u&~ok).sum());u &= ok
        if pr is None or r["old"]["profile"] is None:fail["no_profile"]+=int(u.sum());continue
        for k,s in rankings(r).items():
            a[k].append(metrics.binary_auc(y[ok]>0,s[ok,0]))
            hand=ok&(y>0);b[k].append(metrics.binary_auc(y[hand]==2,s[hand,1]))
        p=new.policy(pr,lock["params"] or pc.FIXED);s=pc.fuse(r["paths"],p["weights"])
        m=s[:,0]>=p["cut"][0];h=np.where(y==1,1-s[:,1]>=p["cut"][1],s[:,1]>=p["cut"][2])
        c=new.independent_vote(r["paths"],s,p["cut"],p["n"])==y
        recovered=new.propose(r,lock["params"] or pc.FIXED)==y
        for k,mask in (("motion",~m),("hand",m&~h),("agreement",m&h&~c),("verifier",m&h&c&~recovered),("recovered",recovered)):
            fail[k]+=int((u&mask).sum())
    if fail["baseline_rejected_true"]!=sum(v for k,v in fail.items() if k!="baseline_rejected_true"):raise ValueError("Rejection count mismatch")
    return dict(people=len(records),segments=sum(len(r["y"]) for r in records),supported=sum(r["profile"] is not None and r["old"]["profile"] is not None for r in records),
                rejected=sum(int((~r["ok"]).sum()) for r in records),methods=methods,paired=paired,movement_auc={k:metrics.aggregate(v) for k,v in a.items()},
                hand_auc={k:metrics.aggregate(v) for k,v in b.items()},rejection_pipeline=fail,diagnostic=diagnostic)

def screen(records,lock):
    if lock["params"] is None:return dict(empirical=False,statistical=False,promoted=False,reason="no_development_candidate")
    d=sc.paired(records,[new.propose(r,lock["params"]) for r in records])
    return dict(empirical=bool(sc.strict(d)),statistical=False,promoted=False,reason="previously evaluated cohort; no independent deployment validation",comparison=d,
                bounds={f"{a}->{b}":cd.upper_binomial(d[f"{a}->{b}"]["people_new"],d[f"{a}->{b}"]["people"],sc.ALPHA) for a,b in sc.PAIRS})

def match_quality(strict,rel,q):
    for k in ("y","trial"):
        if not np.array_equal(strict[k],rel[k]) or not np.array_equal(rel[k],q[k]):raise ValueError("Different protocol segment identities")
    if not np.array_equal(strict["ok"],q["physical"]) or not np.array_equal(rel["ok"],q["prior_relative"]):
        raise ValueError("Raw quality replay mismatch")
    z=dict(rel)
    z["ok"]=rel["ok"]&q["relative"]
    z["ref_ok"]=bool(rel["ref_ok"] and q["profile_ok"] and q["prefix_relative"]>=30)
    if not z["ref_ok"]:z["ok"]=np.zeros_like(rel["ok"])
    return z

def run(cache=offline.CACHE,o31=online31.CACHE,o32=online32.CACHE,strict=cho.CACHE,relative=cho.RELATIVE_CACHE,qcache=quality.CACHE,report=REPORT,freeze_only=False,external=True):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    expected=json.loads((PRIOR/"metrics.json").read_text()) if (PRIOR/"metrics.json").exists() else None
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR];source=base.Donors(donors)
    models={}
    def model(p):
        if p not in models:models[p]=Pair(donors,source,get(p,1))
        return models[p]
    def off(ids):return [model(p).evaluate(get(p,2),model(p).target["ref"]) for p in ids]
    dev=off(offline.DEV);source_only=Pair(donors,source);sd=[source_only.evaluate(get(p,2)) for p in offline.DEV]
    lock=dict(protocol="3.4.0",personal=new.select(dev),source_only=new.select(sd),v33_personal=pc.select([r["old"] for r in dev]),v33_source_only=pc.select([r["old"] for r in sd]),
              quality="prefix-only per-channel robust amplitude, physical gate separate",development_people=len(dev),training=[0,40,60,80,100])
    if expected and (lock["v33_personal"]!=expected["lock"]["personal"] or lock["v33_source_only"]!=expected["lock"]["source_only"]):raise ValueError("v3.3 development lock mismatch")
    path=report/"frozen_policy.json"
    if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("v3.4 frozen policy changed")
    path.write_text(json.dumps(lock,indent=2)+"\n");print("FROZEN",json.dumps(lock),flush=True)
    if freeze_only:return lock
    a=off(offline.AUDIT);t=off(offline.TEST)
    def online(cache,module):
        manifest=offline.digest_rows(cache/"online_manifest.json")
        return [model(p).evaluate(module.load(cache,p,manifest)[0],model(p).target["ref"]) for p in module.PEOPLE]
    r31=online(o31,online31);r32=online(o32,online32)
    records=dict(development=dev,retrospective_combined=a+t,prior_online_combined=r31,new_online_combined=r32)
    groups={k:summary(v,lock["personal"],lock["v33_personal"]) for k,v in records.items()}
    exact=None
    if expected:
        for k,g in groups.items():
            for n,o in (("baseline","baseline"),("v33_frozen","frozen_recovery"),("v33_fixed","fixed_recovery")):
                if g["methods"][n]!=expected["groups"][k]["methods"][o]:raise ValueError("Historical replay mismatch "+k+"/"+n)
        exact=True
    result=dict(version="3.4.0",data=dict(reused_openbmi=146,reused_cho=52 if external else 0,new_recordings=0),lock=lock,groups=groups,
                v33_replay_exact=exact,screen=screen(a,lock["personal"]),release=False)
    (report/"openbmi_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("OPENBMI COMPLETE",round(time.monotonic()-start,2),flush=True)
    if not external:return result
    return complete_external(result,source_only,strict,relative,qcache,report,start)

def complete_external(result,source_only,strict,relative,qcache,report,start):
    lock=result["lock"];groups=result["groups"]
    result["data"]["reused_cho"]=52
    rows=cho.manifest(strict);rr=cho.manifest(relative);qr=cho.manifest(qcache)
    if rows!=rr or rows!=qr:raise ValueError("Source manifest mismatch")
    buckets={k:[] for k in ("strict","relative_old","relative_calibrated")}
    quality_rows=[]
    for p in cho.PEOPLE:
        s=cho.load(strict,p,rows);r=cho.load(relative,p,rr,relative=True);q=quality.load(qcache,p,qr)
        z=match_quality(s,r,q)
        buckets["strict"].append(source_only.evaluate(s))
        buckets["relative_old"].append(source_only.evaluate(r))
        buckets["relative_calibrated"].append(source_only.evaluate(z))
        quality_rows.append(dict(physical=int(s["ok"].sum()),old_relative=int(r["ok"].sum()),calibrated=int(z["ok"].sum()),
                            prefix_physical=int(q["prefix_physical"]),prefix_relative=int(q["prefix_relative"]),scale=float(q["scale"]),limit=float(q["limit"])))
    for k,records in buckets.items():
        # Cho subjects have already been examined in v3.3. Relative outputs
        # are simulated research-only, not physical command outputs.
        for name,selected in (("audit",records[:42]),("final",records[42:]),("combined",records)):
            groups["cho_"+k+"_"+name]=summary(selected,lock["source_only"],lock["v33_source_only"],k!="strict")
    result["quality"]=dict(physical=sum(q["physical"] for q in quality_rows),prior_relative=sum(q["old_relative"] for q in quality_rows),
                           calibrated_relative=sum(q["calibrated"] for q in quality_rows),median_prefix_scale_uv=float(np.nanmedian([q["scale"] for q in quality_rows])),
                           median_channel_limit=float(np.nanmedian([q["limit"] for q in quality_rows])),
                           profiles_with_30_windows=sum(q["prefix_relative"]>=30 for q in quality_rows),physical_replay_exact=True,
                           relative_replay_exact=True,relative_only_diagnostic=True)
    result["seconds"]=round(time.monotonic()-start,2)
    (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("COMPLETE",result["quality"],result["seconds"],flush=True)
    return result

def external_only(cache,strict,relative,qcache,report):
    start=time.monotonic()
    result=json.loads((report/"openbmi_metrics.json").read_text())
    lock=json.loads((report/"frozen_policy.json").read_text())
    if result["lock"]!=lock:raise ValueError("Lock changed")
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR];source=base.Donors(donors);source_only=Pair(donors,source)
    records=[source_only.evaluate(get(p,2)) for p in offline.DEV]
    if new.select(records)!=lock["source_only"] or pc.select([r["old"] for r in records])!=lock["v33_source_only"]:
        raise ValueError("Source lock changed")
    return complete_external(result,source_only,strict,relative,qcache,report,start)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in (("cache",offline.CACHE),("online31",online31.CACHE),("online32",online32.CACHE),("strict",cho.CACHE),("relative",cho.RELATIVE_CACHE),("quality",quality.CACHE),("report",REPORT)):p.add_argument("--"+key,type=Path,default=default)
    p.add_argument("--freeze-only",action="store_true");p.add_argument("--openbmi-only",action="store_true");p.add_argument("--external-only",action="store_true");a=p.parse_args()
    if a.external_only:return external_only(a.cache,a.strict,a.relative,a.quality,a.report)
    run(a.cache,a.online31,a.online32,a.strict,a.relative,a.quality,a.report,a.freeze_only,not a.openbmi_only)
if __name__=="__main__":main()
