"""v3.3 matched OpenBMI replay and untouched Cho2017 cohort validation."""
import argparse,json,time
from pathlib import Path
import numpy as np
from . import cross_day as cd
from . import spatial_conflict as sc
from . import personal_calibration as pc
from . import temporal_hard as th
from . import openbmi_scale_data as offline
from . import openbmi_online_data as old_online
from . import openbmi_calibration_data as new_online
from . import openbmi_spatial_benchmark as v31
from . import openbmi_calibration_benchmark as v32
from . import cho_temporal_data as cho

REPORT=Path("reports/v3.3.0")
LOCK=Path("benchmarks/v3.3.0/frozen_policy.json")
PRI32=Path("benchmarks/v3.2.0")
METHODS=("mean","temporal","hard","mix")

def supported(day):
    return bool(day["ref_ok"] and all(pc.support(th.block(day,a,b)[1]) for a,b in ((0,40),(40,60),(60,80),(80,100))))

class Learner:
    def __init__(self,donors,base_heads,target=None,source_model=None):
        self.base_heads=base_heads;self.profile=None;self.verifier=None
        if target is not None and not supported(target):
            self.model=None;return
        days=donors+[target] if target is not None else donors
        masses=[.5/len(donors)]*len(donors)+[.5] if target is not None else [1/len(donors)]*len(donors)
        self.model=source_model if source_model is not None else th.TemporalModel(days,masses)
        middle=[]
        for z in donors:
            c,y=th.block(z,60,80)
            if pc.support(y):middle.append((c,y))
        if len(middle)<2:return
        if target is not None:
            middle.append(th.block(target,60,80));ms=[.5/(len(middle)-1)]*(len(middle)-1)+[.5]
        else:ms=[1/len(middle)]*len(middle)
        ver=[]
        for (c,y),m in zip(middle,ms):
            s,b=self.raw(c);p=th.paths(s);ver.append((th.verifier_features(s,b),y,m,p))
        self.verifier=[]
        for k in (1,2):
            blocks=[]
            for x,y,m,p in ver:
                s=p.mean(1);d=s[:,0]*(s[:,1] if k==2 else 1-s[:,1])
                blocks.append((x,y,m,d))
            self.verifier.append(cd.fit_balanced(blocks,k,hard=True))
        if target is not None:
            p=ver[-1][3];ym=ver[-1][1];final=[th.block(target,80,100)]
        else:
            p=np.concatenate([r[3] for r in ver]);ym=np.concatenate([r[1] for r in ver])
            final=[th.block(z,80,100) for z in donors if pc.support(th.block(z,80,100)[1])]
            if len(final)<2:return
        w=pc.weights(p,ym)
        if w is None:return
        c=np.concatenate([r[0] for r in final]);y=np.concatenate([r[1] for r in final])
        s,b=self.raw(c);p=th.paths(s);v=sc.verify_scores(self.verifier,th.verifier_features(s,b))
        cut=pc.thresholds(pc.fuse(p,w),y)
        if cut is None:return
        self.profile=dict(weights=w,thresholds=cut,cal=dict(paths=p,verifier=v,base=cd.predict(b),y=y,ok=np.ones(len(y),bool)))

    def raw(self,c):
        s=self.model.scores(c)
        b=cd.scores(self.base_heads,sc.tangent(c)) if len(c) else np.empty((0,3))
        return s,b

    def evaluate(self,day,ref,base=None,profile=True):
        ok=day["ok"];n=len(ok)
        c=sc.aligned_cov(day,ref)
        profile=self.profile if profile else None
        if base is None:
            b=np.zeros((n,3));b[:,0]=1.
            if len(c):b[ok]=cd.scores(self.base_heads,sc.tangent(c))
            base=cd.predict(b);base[~ok]=-1
        scores={k:np.column_stack([np.zeros(n),np.full(n,.5)]) for k in METHODS}
        verifier=np.zeros((n,2))
        if self.model is not None and profile is not None:
            s,b=self.raw(c)
            for k in METHODS:scores[k][ok]=s[k]
            if len(c):verifier[ok]=sc.verify_scores(self.verifier,th.verifier_features(s,b))
        return dict(person=day["p"],y=day["y"],ok=ok,base=base,paths=th.paths(scores),
                    new_verifier=verifier,profile=profile,scores=scores)

class Personal:
    def __init__(self,source,donors,d1):
        self.previous=v32.Person(source,donors,d1);self.d1=d1
        self.learn=Learner(donors,self.previous.old.base_heads,d1)
    def evaluate(self,d2,old30,old31,old32):
        p=self.previous.evaluate(d2,old30)
        r=self.learn.evaluate(d2,self.d1["ref"],p["base"])
        r["prior"]=v32.predictions(p,old32,old31)
        return r

def predict(r,lock):
    p=r["profile"];out={"baseline":r["base"].copy()}
    for k in METHODS:
        z=sc.decode(r["scores"][k]) if p is not None else r["base"].copy()
        z[~r["ok"]]=-1;out[k]=z
    if p is not None:
        z=pc.decode(pc.fuse(r["paths"],p["weights"]),p["thresholds"]);z[~r["ok"]]=-1
    else:z=r["base"].copy()
    out["personal_fusion"]=z
    out["fixed_recovery"]=pc.propose(r,pc.FIXED)
    out["frozen_recovery"]=pc.propose(r,lock["params"])
    out["selected_policy"]=r["base"].copy()
    if "prior" in r:
        out["v32_weighted_personal"]=r["prior"]["weighted_personal"]
        out["v32_frozen_candidate"]=r["prior"]["frozen_candidate"]
    return out

def verify_prior(records,expected):
    y=np.concatenate([r["y"] for r in records])
    for name in records[0]["prior"]:
        now=cd.counts(y,np.concatenate([r["prior"][name] for r in records]))
        if now!=expected["methods"][name]:raise ValueError("v3.2 replay mismatch "+name)
    return True

def summary(records,lock):
    predictions=[predict(r,lock) for r in records]
    y=np.concatenate([r["y"] for r in records])
    counts={k:cd.counts(y,np.concatenate([p[k] for p in predictions])) for k in predictions[0]}
    paired={k:sc.paired(records,[p[k] for p in predictions]) for k in predictions[0] if k!="baseline"}
    move={k:[] for k in METHODS};hand={k:[] for k in METHODS}
    # Prespecified difficulty tests from the matched mean model, evaluation only.
    diffs={k:dict(weak_true_movement=0,weak_detected=0,hard_idle=0,hard_idle_rejected=0,
                        confused_hand=0,hand_corrected=0) for k in METHODS}
    fail={k:0 for k in ("baseline_rejected_true_hand","quality","no_profile","movement","hand","consensus","verifier","recovered")}
    for r in records:
        y=r["y"];ok=r["ok"];p=r["profile"]
        u=(y>0)&(r["base"]==-1);fail["baseline_rejected_true_hand"]+=int(u.sum())
        fail["quality"]+=int((u&~ok).sum());u&=ok
        if p is None:fail["no_profile"]+=int(u.sum());continue
        a=r["scores"]["mean"];imag=ok&(y>0)
        weak=imag&(a[:,0]<.5);idle=ok&(y==0)&(a[:,0]>=.5)
        conf=imag&(np.where(a[:,1]>=.5,2,1)!=y)
        for k in METHODS:
            s=r["scores"][k];move[k].append(v32.binary_auc(y[ok]>0,s[ok,0]));hand[k].append(v32.binary_auc(y[imag]==2,s[imag,1]))
            d=diffs[k];d["weak_true_movement"]+=int(weak.sum());d["weak_detected"]+=int((weak&(s[:,0]>=.5)).sum())
            d["hard_idle"]+=int(idle.sum());d["hard_idle_rejected"]+=int((idle&(s[:,0]<.5)).sum())
            d["confused_hand"]+=int(conf.sum());d["hand_corrected"]+=int((conf&(np.where(s[:,1]>=.5,2,1)==y)).sum())
        params=lock["params"] or pc.FIXED
        pol=pc.policy(p,params);s=pc.fuse(r["paths"],pol["weights"])
        m=s[:,0]>=pol["cut"][0];h=np.where(y==1,1-s[:,1]>=pol["cut"][1],s[:,1]>=pol["cut"][2])
        a=pc.eligible(r["paths"],s,pol["cut"],pol["consensus"])==y
        recovered=pc.propose(r,params)==y
        for k,mask in (("movement",~m),("hand",m&~h),("consensus",m&h&~a),("verifier",m&h&a&~recovered),("recovered",recovered)):
            fail[k]+=int((u&mask).sum())
    if fail["baseline_rejected_true_hand"]!=sum(v for k,v in fail.items() if k!="baseline_rejected_true_hand"):raise ValueError("Missing rejection category")
    return dict(people=len(records),supported=sum(r["profile"] is not None for r in records),segments=sum(len(r["y"]) for r in records),
        quality_rejected=sum(int((~r["ok"]).sum()) for r in records),methods=counts,paired=paired,
        movement_auc={k:v32.aggregate(v) for k,v in move.items()},hand_auc={k:v32.aggregate(v) for k,v in hand.items()},
        hard_diagnostics=diffs,rejection_pipeline=fail,recovery_diagnostic="frozen" if lock["params"] else "fixed_only")

def screen(records,lock,fresh_subjects=False):
    params=lock["params"]
    if params is None:return dict(empirical=False,statistical=False,promoted=False,comparison=None,bounds=None,reason="no_development_candidate")
    d=sc.paired(records,[pc.propose(r,params) for r in records])
    bounds={k:dict(people=d[k]["people"],events=d[k]["people_new"],upper=cd.upper_binomial(d[k]["people_new"],d[k]["people"],sc.ALPHA)) for k in (f"{a}->{b}" for a,b in sc.PAIRS)}
    empirical=bool(sc.strict(d));statistical=bool(fresh_subjects and empirical and all(v["people"]>0 and v["upper"]<=sc.BUDGET for v in bounds.values()))
    return dict(empirical=empirical,statistical=statistical,promoted=False,comparison=d,bounds=bounds,
                reason="offline cue-defined protocol; no deployment promotion" if fresh_subjects else "previously evaluated people")

def run(cache,online31,online32,external,report,freeze_only=False):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    old30=json.loads(v31.PREV.read_text())["frozen"]
    old31=json.loads((v32.PRIOR/"frozen_policy.json").read_text())["frozen"]
    old32=json.loads((PRI32/"frozen_policy.json").read_text())["frozen"] if (PRI32/"frozen_policy.json").exists() else None
    expected=json.loads((PRI32/"metrics.json").read_text()) if (PRI32/"metrics.json").exists() else None
    digest=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digest)[0]
    donors=[get(p,1) for p in offline.DONOR];source=v31.Source(donors);models={}
    if old32 is None:
        # Code-only v3.2 release: recompute private threshold lock from old development only.
        olddev=[v32.Person(source,donors,get(p,1)).evaluate(get(p,2),old30) for p in offline.DEV]
        old32=pc.select(olddev)
    donor=Learner(donors,source.old.heads)
    def model(p):
        if p not in models:models[p]=Personal(source,donors,get(p,1))
        return models[p]
    def off(ids):return [model(p).evaluate(get(p,2),old30,old31,old32) for p in ids]
    dev=off(offline.DEV)
    # Source-only guard uses a matched unlabeled early reference on old dev.
    source_dev=[]
    for p in offline.DEV:
        z=get(p,2);source_dev.append(donor.evaluate(z,z["ref"],profile=z["ref_ok"]))
    lock=dict(protocol="v3.3.0",training=[0,40,60,80,100],personal=pc.select(dev),source_only=pc.select(source_dev),
              source_dataset="OpenBMI",external_dataset="Cho2017",development_people=len(dev))
    for p in (report/"frozen_policy.json",LOCK):
        if p.exists() and json.loads(p.read_text())!=lock:raise ValueError("Frozen v3.3 protocol changed")
    (report/"frozen_policy.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("FROZEN",json.dumps(lock),flush=True)
    if freeze_only:return lock
    a=off(offline.AUDIT);t=off(offline.TEST)
    expected31=offline.digest_rows(online31/"online_manifest.json");expected32=offline.digest_rows(online32/"online_manifest.json")
    r31=[model(p).evaluate(old_online.load(online31,p,expected31)[0],old30,old31,old32) for p in old_online.PEOPLE]
    r32=[model(p).evaluate(new_online.load(online32,p,expected32)[0],old30,old31,old32) for p in new_online.PEOPLE]
    groups={"development":dev,"retrospective_combined":a+t,"prior_online_combined":r31,"new_online_combined":r32}
    exact=None if expected is None else all(verify_prior(v,expected["groups"][k]) for k,v in groups.items())
    summaries={k:summary(v,lock["personal"]) for k,v in groups.items()}
    # No Cho labels/files read for fitting/selection above this point.
    rows=cho.manifest(external)
    def ext(ids):
        out=[]
        for p in ids:
            z=cho.load(external,p,rows)
            out.append(donor.evaluate(z,z["ref"],profile=z["ref_ok"]))
        return out
    ca=ext(cho.AUDIT);ct=ext(cho.TEST)
    extgroups=dict(cho_audit=ca,cho_final=ct,cho_combined=ca+ct)
    summaries.update({k:summary(v,lock["source_only"]) for k,v in extgroups.items()})
    m=dict(version="3.3.0",data=dict(openbmi_reused_bdf=146,cho_new_bdf=len(ca+ct),cho_new_people=len(ca+ct),
        cho_source_files=len(rows),cho_bytes=sum(x["size"] for x in rows.values()),cho_segments=sum(len(r["y"]) for r in ca+ct)),
        v32_replay_exact=exact,lock=lock,groups=summaries,screen_openbmi=screen(a,lock["personal"]),
        screen_cho_audit=screen(ca,lock["source_only"],True),screen_cho_final=screen(ct,lock["source_only"],True),
        seconds=round(time.monotonic()-start,2),release=False)
    (report/"metrics.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("COMPLETE",m["data"],"replay",exact,"seconds",m["seconds"],flush=True)
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=offline.CACHE)
    p.add_argument("--online31",type=Path,default=old_online.CACHE);p.add_argument("--online32",type=Path,default=new_online.CACHE)
    p.add_argument("--external",type=Path,default=cho.CACHE);p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--workers",type=int,default=12);p.add_argument("--preloaded",action="store_true");p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    if not a.preloaded:
        offline.acquire(a.cache,a.workers)
        if not a.freeze_only:
            old_online.acquire(a.online31,a.workers);new_online.acquire(a.online32,a.workers);cho.acquire(a.external,a.workers)
    run(a.cache,a.online31,a.online32,a.external,a.report,a.freeze_only)
if __name__=="__main__":main()
