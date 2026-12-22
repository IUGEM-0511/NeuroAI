"""v3.2 chronology-safe fusion/threshold calibration and new-record replay."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import rankdata
from . import cross_day as cd
from . import openbmi_scale_data as offline
from . import openbmi_online_data as online
from . import openbmi_calibration_data as fresh
from . import openbmi_spatial_benchmark as prev
from . import spatial_conflict as sc
from . import personal_calibration as pc

REPORT=Path("reports/v3.2.0")
LOCK=Path("benchmarks/v3.2.0/frozen_policy.json")
PRIOR=Path("benchmarks/v3.1.0")

def block(day,lo,hi):
    take=day["ok"]&(day["trial"]>=lo)&(day["trial"]<hi)
    return sc.aligned_cov(day,day["ref"],take),day["y"][take]

def evidence(model,c):
    a,t,b=model.raw(c)
    s=sc.scores(model.source_head,sc.csp_features(c,model.source_w))
    paths=np.stack([a,t,s],axis=1)
    x=np.column_stack([sc.evidence_features(a,t,b),s,np.abs(s-a),np.abs(s-t)])
    return paths,x,b

class Person:
    def __init__(self,source,donors,day):
        self.old=prev.Person(source,day)
        self.profile=None;self.heads=None
        if not self.old.available:return
        c,y=block(day,60,80)
        if not pc.support(y):return
        p,x,_=evidence(self.old,c)
        w=pc.weights(p,y)
        if w is None:return
        # Only middle block fits new verifier; final block never enters fitting.
        sources=[]
        for z in donors:
            cc,yy=block(z,60,80)
            if pc.support(yy):
                pp,xx,_=evidence(self.old,cc);sources.append((pp,xx,yy))
        if len(sources)<2:return
        sources=[(*v,.5/len(sources)) for v in sources]+[(p,x,y,.5)]
        self.heads=[]
        for k in (1,2):
            blocks=[]
            for pp,xx,yy,mass in sources:
                s=pp.mean(1);difficulty=s[:,0]*(s[:,1] if k==2 else 1-s[:,1])
                blocks.append((xx,yy,mass,difficulty))
            self.heads.append(cd.fit_balanced(blocks,k,hard=True))
        c,y=block(day,80,100)
        if not pc.support(y):return
        p,x,b=evidence(self.old,c)
        v=sc.verify_scores(self.heads,x)
        cut=pc.thresholds(pc.fuse(p,w),y)
        if cut is None:return
        self.profile=dict(weights=w,thresholds=cut,cal=dict(paths=p,verifier=v,base=cd.predict(b),
                          y=y,ok=np.ones(len(y),bool)))

    def evaluate(self,d2,old_frozen):
        r=self.old.evaluate(d2,old_frozen)
        r["paths"]=np.stack([r["personal"],r["tangent"],r["source"]],axis=1)
        r["profile"]=self.profile
        v=np.zeros((len(r["ok"]),2))
        if self.profile is not None:
            c=sc.aligned_cov(d2,self.old.d1["ref"])
            _,x,_=evidence(self.old,c);v[r["ok"]]=sc.verify_scores(self.heads,x)
        r["new_verifier"]=v
        return r

def direct(r,w,cut):
    if r["profile"] is None:return r["base"].copy()
    z=pc.decode(pc.fuse(r["paths"],w),cut);z[~r["ok"]]=-1
    return z

def predictions(r,frozen,old_lock):
    old=prev.predict(r,old_lock)
    profile=r["profile"]
    w=profile["weights"] if profile else np.full((2,3),1/3)
    cut=profile["thresholds"] if profile else pc.ANCHOR
    global_policy=pc.policy(profile,pc.FIXED)
    if global_policy is not None:global_policy["floors"]=np.full(2,pc.FIXED[2])
    global_pred=pc.recover(r["base"],r["paths"],r["new_verifier"],r["ok"],global_policy)
    return dict(day1_frozen=r["base"].copy(),v31_fusion=old["fusion_two_stage"],
        v31_candidate=old["frozen_candidate"],equal_three_path=direct(r,np.full((2,3),1/3),pc.ANCHOR),
        weighted_fixed=direct(r,w,pc.ANCHOR),weighted_personal=direct(r,w,cut),
        global_verifier_only=global_pred,calibrated_fixed=pc.propose(r,pc.FIXED),frozen_candidate=pc.propose(r,frozen["params"]),
        selected_policy=r["base"].copy())

def binary_auc(y,score):
    pos=np.asarray(y,bool);n=int(pos.sum())
    if not n or n==len(pos):return None
    rank=rankdata(score);return float((rank[pos].sum()-n*(n+1)/2)/(n*(len(pos)-n)))

def aggregate(values):
    v=[x for x in values if x is not None]
    return dict(people=len(v),median=float(np.median(v)) if v else None,mean=float(np.mean(v)) if v else None)

def summary(records,frozen,old_lock):
    ps=[predictions(r,frozen,old_lock) for r in records]
    y=np.concatenate([r["y"] for r in records])
    methods={k:cd.counts(y,np.concatenate([p[k] for p in ps])) for k in ps[0]}
    pairs={k:sc.paired(records,[p[k] for p in ps]) for k in ps[0] if k!="day1_frozen"}
    # Matched subset: ranking diagnostic among people with usable personal profile.
    mv={key:[] for key in ("equal_three_path","weighted")}
    hand={key:[] for key in mv}
    stages={key:0 for key in ("true_hand_baseline_rejects","quality_reject","no_profile",
                              "movement_gate","hand_gate","consensus_gate","verifier_gate","recovered")}
    enabled=np.zeros(2,int);profiles=[];w_rows=[]
    for r,p in zip(records,ps):
        use=(r["y"]>0)&(r["base"]==-1)
        stages["true_hand_baseline_rejects"]+=int(use.sum())
        stages["quality_reject"]+=int((use&~r["ok"]).sum())
        use&=r["ok"]
        profile=r["profile"]
        if profile is None:
            stages["no_profile"]+=int(use.sum());continue
        profiles.append(profile["thresholds"]);w_rows.append(profile["weights"])
        for key,w in (("equal_three_path",np.full((2,3),1/3)),("weighted",profile["weights"])):
            s=pc.fuse(r["paths"],w);valid=r["ok"];imagery=valid&(r["y"]>0)
            mv[key].append(binary_auc(r["y"][valid]>0,s[valid,0]))
            hand[key].append(binary_auc(r["y"][imagery]==2,s[imagery,1]))
        # Count mutually exclusive recovery bottlenecks for frozen diagnostic.
        # If no development policy qualified, use the predeclared fixed policy,
        # explicitly for diagnosis rather than pretending a candidate qualified.
        params=frozen["params"] or pc.FIXED
        policy=pc.policy(profile,params);s=pc.fuse(r["paths"],policy["weights"])
        enabled+=np.isfinite(policy["floors"])
        move=s[:,0]>=policy["cut"][0]
        hand_ok=np.where(r["y"]==1,1-s[:,1]>=policy["cut"][1],s[:,1]>=policy["cut"][2])
        cand=pc.eligible(r["paths"],s,policy["cut"],policy["consensus"])
        same=cand==r["y"]
        actual=pc.propose(r,params)==r["y"]
        for label,mask in (("movement_gate",~move),("hand_gate",move&~hand_ok),
                           ("consensus_gate",move&hand_ok&~same),("verifier_gate",move&hand_ok&same&~actual),
                           ("recovered",actual)):
            stages[label]+=int((use&mask).sum())
    if stages["true_hand_baseline_rejects"]!=sum(v for k,v in stages.items() if k!="true_hand_baseline_rejects"):
        raise ValueError("Non-exhaustive failure decomposition")
    # Prespecified descriptive risk/coverage sweep; never used to tune the lock.
    curve=[]
    pivot=frozen["params"] or pc.FIXED
    for q in (.60,.70,.80,.90):
        params=(pivot[0],pivot[1],q,pivot[3])
        pp=[pc.propose(r,params) for r in records]
        zz=np.concatenate(pp)
        curve.append(dict(verifier_floor=q,correct=int(((y>0)&(zz==y)).sum()),wrong=int(((zz>0)&(zz!=y)).sum()),
                          accepted=int((zz>0).sum()),paired=sc.paired(records,pp)))
    return dict(people=len(records),calibrated_people=len(profiles),methods=methods,paired=pairs,risk_coverage_curve=curve,
        diagnostics=dict(movement_auc={k:aggregate(v) for k,v in mv.items()},
                         hand_auc={k:aggregate(v) for k,v in hand.items()},
                         median_thresholds=np.median(profiles,axis=0).tolist() if profiles else None,
                         mean_weights=np.mean(w_rows,axis=0).tolist() if profiles else None,
                         enabled_recovery_classes=enabled.tolist(),failure_breakdown=stages,
                         failure_policy="frozen_candidate" if frozen["params"] else "calibrated_fixed"))

def replay_check(records,old_lock,expected):
    y=np.concatenate([r["y"] for r in records]);ps=[prev.predict(r,old_lock) for r in records]
    for k in ps[0]:
        if cd.counts(y,np.concatenate([p[k] for p in ps]))!=expected["methods"][k]:
            raise ValueError("v3.1 replay mismatch: "+k)
    return True

def run(cache,prior_online,new_online,report,freeze_only=False):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    old_metrics=json.loads((PRIOR/"metrics.json").read_text())
    old_lock=json.loads((PRIOR/"frozen_policy.json").read_text())["frozen"]
    old_frozen=json.loads(prev.PREV.read_text())["frozen"]
    digests=offline.digest_rows(offline.NEW_MANIFEST)
    def get(p,d):return offline.load_cache(cache,p,d,digests)[0]
    donors=[get(p,1) for p in offline.DONOR];source=prev.Source(donors);models={}
    def model(p):
        if p not in models:models[p]=Person(source,donors,get(p,1))
        return models[p]
    def off(ids):return [model(p).evaluate(get(p,2),old_frozen) for p in ids]
    dev=off(offline.DEV);frozen=pc.select(dev)
    lock=dict(protocol="v3.2.0",development_people=len(offline.DEV),grid_size=len(pc.GRID),
              training_trials=[0,60],weight_and_verifier_trials=[60,80],threshold_trials=[80,100],frozen=frozen)
    for path in (report/"frozen_policy.json",LOCK):
        if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Frozen v3.2 policy changed")
    (report/"frozen_policy.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("FROZEN",json.dumps(lock),flush=True)
    if freeze_only:return lock
    a=off(offline.AUDIT);t=off(offline.TEST)
    checks=[replay_check(r,old_lock,old_metrics[k]) for r,k in ((dev,"development"),(a,"retrospective_audit"),(t,"retrospective_test"))]
    prior_digest=offline.digest_rows(prior_online/"online_manifest.json")
    pa=[model(p).evaluate(online.load(prior_online,p,prior_digest)[0],old_frozen) for p in online.AUDIT]
    pt=[model(p).evaluate(online.load(prior_online,p,prior_digest)[0],old_frozen) for p in online.TEST]
    checks.extend(replay_check(r,old_lock,old_metrics[k]) for r,k in ((pa,"online_audit"),(pt,"online_test")))
    expected=offline.digest_rows(new_online/"online_manifest.json");rows=[]
    def novel(ids):
        out=[]
        for p in ids:
            z,rr=fresh.load(new_online,p,expected);rows.extend(rr)
            out.append(model(p).evaluate(z,old_frozen))
        return out
    na=novel(fresh.AUDIT);nt=novel(fresh.TEST)
    (new_online/"online_manifest.json").write_text(json.dumps(rows,indent=2)+"\n")
    groups=dict(development=dev,retrospective_audit=a,retrospective_test=t,retrospective_combined=a+t,
                prior_online_audit=pa,prior_online_test=pt,prior_online_combined=pa+pt,
                new_online_audit=na,new_online_test=nt,new_online_combined=na+nt)
    summaries={k:summary(r,frozen,old_lock) for k,r in groups.items()}
    m=dict(version="3.2.0",protocol=dict(dataset="OpenBMI NEMAR nm000338 v1.0.5",new_subjects=False,
          new_run="session-two online run-4",grid=len(pc.GRID),risk_budget=sc.BUDGET,alpha_per_pair=sc.ALPHA,
          release=False,training_trials=[0,60],weight_verifier_trials=[60,80],threshold_trials=[80,100]),
          data=dict(reused_recordings=122,new_recordings=len(na+nt),new_files=len(rows),new_bytes=sum(x["bytes"] for x in rows),
                    new_segments=sum(len(r["y"]) for r in na+nt),quality_rejected=sum(int((~r["ok"]).sum()) for r in na+nt)),
          v31_replay_exact=all(checks),frozen=frozen,
          retrospective_screen=pc.screen(a,frozen["params"]),prior_online_screen=pc.screen(pa,frozen["params"]),
          new_online_screen=pc.screen(na,frozen["params"]),new_online_final_screen=pc.screen(nt,frozen["params"]),
          groups=summaries,seconds=round(time.monotonic()-start,2))
    # The public export is aggregate-only by construction: no person IDs,
    # per-person performance, EEG features, raw hashes or source manifest.
    (report/"metrics.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print("REPLAY EXACT",all(checks),"NEW AUDIT",json.dumps(m["new_online_screen"]),"NEW FINAL",json.dumps(m["new_online_final_screen"]),flush=True)
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=offline.CACHE)
    p.add_argument("--prior-online",type=Path,default=online.CACHE)
    p.add_argument("--new-online",type=Path,default=fresh.CACHE)
    p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--preloaded",action="store_true");p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    if not a.preloaded:
        offline.acquire(a.cache,a.workers)
        if not a.freeze_only:
            online.acquire(a.prior_online,a.workers)
            fresh.acquire(a.new_online,a.workers)
    run(a.cache,a.prior_online,a.new_online,a.report,a.freeze_only)
if __name__=="__main__":main()
