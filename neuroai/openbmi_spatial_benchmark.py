"""v3.1 personalized spatial separation and symmetric conflict experiment."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from . import cross_day as cd
from . import openbmi_scale_data as data
from . import openbmi_scale_benchmark as prev
from . import openbmi_online_data as online
from . import spatial_conflict as sc

REPORT=Path("reports/v3.1.0")
PREV=Path("benchmarks/v3.0.0/metrics.json")

def supported(pair):return all((pair[1]==k).any() for k in cd.CLASS_NAMES)

class Source:
    def __init__(self,days):
        self.old=prev.Donors(days)
        self.first=[sc.cov_block(z,True) for z in days]
        self.mine=[sc.cov_block(z,False) for z in days]
        if not all(supported(v) for v in self.first+self.mine):raise ValueError("Incomplete donor calibration")
        self.mean=np.mean([sc.class_means(c,y) for c,y in self.first],axis=0)
        self.n=len(days)

class Person:
    def __init__(self,source,day1):
        self.d1=day1;self.old=source.old
        self.base_heads,_,_,self.personalized=source.old.personalized(day1)
        a=sc.cov_block(day1,True);b=sc.cov_block(day1,False)
        self.personalized=bool(self.personalized and supported(a) and supported(b))
        self.available=bool(self.personalized and day1["ref_ok"])
        self.source_w=sc.filters(source.mean)
        self.personal_w=sc.filters(.5*source.mean+.5*sc.class_means(*a)) if self.personalized else self.source_w
        first=[*source.first,a] if self.personalized else source.first
        mine=[*source.mine,b] if self.personalized else source.mine
        masses=[.5/source.n]*source.n+[.5] if self.personalized else [1/source.n]*source.n
        def fit(f):return sc.fit_two([(f(c),y,m) for (c,y),m in zip(first,masses)])
        self.source_head=fit(lambda c:sc.csp_features(c,self.source_w))
        self.personal_head=fit(lambda c:sc.csp_features(c,self.personal_w))
        self.tangent_head=fit(sc.tangent)
        mining=[]
        for (c,y),m in zip(mine,masses):
            a,t,base=self.raw(c)
            mining.append((sc.evidence_features(a,t,base),y,m,a,t))
        self.verifier=sc.fit_verifiers(mining)

    def raw(self,c):
        t=sc.tangent(c)
        a=sc.scores(self.personal_head,sc.csp_features(c,self.personal_w))
        b=sc.scores(self.tangent_head,t)
        base=cd.scores(self.base_heads,t) if len(c) else np.empty((0,3))
        return a,b,base

    def evaluate(self,d2,old_frozen):
        old=prev.person(self.d1,d2,self.old)
        oldp=prev.preds(old,old_frozen,False)
        c=sc.aligned_cov(d2,self.d1["ref"]);ok=d2["ok"]
        def fill(x):
            out=np.column_stack([np.zeros(len(ok)),np.full(len(ok),.5)]);out[ok]=x
            return out
        a,t,base=self.raw(c)
        source=sc.scores(self.source_head,sc.csp_features(c,self.source_w))
        ref=d2["ref"] if self.available and d2["ref_ok"] else self.d1["ref"]
        ca=sc.aligned_cov(d2,ref);aligned=sc.scores(self.personal_head,sc.csp_features(ca,self.personal_w))
        v=np.zeros((len(ok),2));v[ok]=sc.verify_scores(self.verifier,sc.evidence_features(a,t,base))
        return dict(person=d2["p"],y=d2["y"],ok=ok,base=oldp["day1_frozen"],base_scores=old["base_scores"],
                    old_hard=oldp["aligned_hard_fixed"],old_candidate=oldp["v30_frozen_candidate"],source=fill(source),personal=fill(a),tangent=fill(t),aligned=fill(aligned),verifier=v,available=self.available,personalized=self.personalized)

def predict(r,frozen):
    a=r["personal"];t=r["tangent"];s=r["source"];fusion=sc.joint_scores(a,t)
    ac=sc.decode(a);tc=sc.decode(t)
    agree=np.where(ac==tc,ac,-1)
    out=dict(day1_frozen=r["base"].copy(),v30_hard_fixed=r["old_hard"].copy(),v30_candidate=r["old_candidate"].copy(),
             source_csp=sc.decode(s),personal_csp=ac,aligned_personal_csp=sc.decode(r["aligned"]),tangent_two_stage=tc,
             fusion_two_stage=sc.decode(fusion),conflict_agreement=agree,
             conflict_fixed=sc.propose(r,sc.FIXED),frozen_candidate=sc.propose(r,frozen["params"]),selected_policy=r["base"].copy())
    for p in out.values():p[~r["ok"]]=-1
    return out

def metric(r):
    base=r["base_scores"][:,2]-r["base_scores"][:,1]
    scores={"baseline_margin":base,"source_csp":r["source"][:,1],"personal_csp":r["personal"][:,1],
            "aligned_personal_csp":r["aligned"][:,1],"tangent_two_stage":r["tangent"][:,1],"fusion_two_stage":sc.joint_scores(r["personal"],r["tangent"])[:,1]}
    y=r["y"];ok=r["ok"]
    result={}
    for k,s in scores.items():
        cut=0 if k=="baseline_margin" else .5
        p=np.where(s>=cut,2,1)
        left=(y==1)&ok;right=(y==2)&ok
        bal=float(((p[left]==1).mean()+(p[right]==2).mean())/2) if left.any() and right.any() else None
        result[k]=dict(auc=sc.auc(y,ok,s),balanced_accuracy=bal)
    return result

def summary(records,frozen):
    if not records:return None
    pred=[predict(r,frozen) for r in records];y=np.concatenate([r["y"] for r in records])
    methods={k:cd.counts(y,np.concatenate([p[k] for p in pred])) for k in pred[0]}
    pairs={k:sc.paired(records,[p[k] for p in pred]) for k in pred[0] if k!="day1_frozen"}
    by=[]
    for r,p in zip(records,pred):
        by.append(dict(person=r["person"],available=r["available"],personalized=r["personalized"],quality_rejected=int((~r["ok"]).sum()),
                       methods={k:cd.counts(r["y"],v) for k,v in p.items()},hand_discrimination=metric(r)))
    hd={}
    for name in by[0]["hand_discrimination"]:
        hd[name]={}
        for key in ("auc","balanced_accuracy"):
            vals=[z["hand_discrimination"][name][key] for z in by if z["hand_discrimination"][name][key] is not None]
            hd[name][key]=dict(people=len(vals),median=float(np.median(vals)) if vals else None,mean=float(np.mean(vals)) if vals else None)
    # Right versus left disagreements in the two stage system, guard does not flip.
    conflict=0;both=0
    for r in records:
        a=sc.decode(r["personal"]);b=sc.decode(r["tangent"])
        conflict+=int((r["ok"]&(a>0)&(b>0)&(a!=b)).sum());both+=int((r["ok"]&(a>0)&(b>0)).sum())
    return dict(people=len(records),methods=methods,paired=pairs,hand_discrimination=hd,active_hand_conflict=dict(conflicting=conflict,both_active=both),by_person=by)

def replay_check(dev,audit,test,old):
    for records,name in [(dev,"development"),(audit,"independent_audit"),(test,"test")]:
        y=np.concatenate([r["y"] for r in records])
        for key,oldname in [("base","day1_frozen"),("old_hard","aligned_hard_fixed"),("old_candidate","v30_frozen_candidate")]:
            if cd.counts(y,np.concatenate([r[key] for r in records]))!=old[name]["methods"][oldname]:raise ValueError(f"v3.0 replay mismatch {name}/{key}")
    return True

def public_summary(m):
    """Strip participant-level outputs and identifiers from shareable results."""
    out=json.loads(json.dumps(m,allow_nan=False))
    for k in ("source","development","retrospective_audit","retrospective_test","online_audit","online_test"):
        out["protocol"][k+"_people"]=len(out["protocol"].pop(k))
    d=out["data"];days=d.pop("online_days")
    d.update(segments=sum(x["segments"] for x in days),
             quality_rejected=sum(x["segments"]-x["valid"] for x in days))
    for v in out.values():
        if isinstance(v,dict):v.pop("by_person",None)
    return out

def run(cache,online_cache,report,freeze_only=False):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    old=json.loads(PREV.read_text());old_frozen=old["frozen"]
    expected=data.digest_rows(data.NEW_MANIFEST)
    def get(p,d):return data.load_cache(cache,p,d,expected)[0]
    source=Source([get(p,1) for p in data.DONOR])
    models={}
    def model(p):
        if p not in models:models[p]=Person(source,get(p,1))
        return models[p]
    def offline(ids):return [model(p).evaluate(get(p,2),old_frozen) for p in ids]
    dev=offline(data.DEV);frozen=sc.select(dev)
    lock=dict(protocol="v3.1.0",development_people=len(data.DEV),frozen=frozen)
    for path in [report/"frozen_policy.json",Path("benchmarks/v3.1.0/frozen_policy.json")]:
        if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Frozen policy changed")
    (report/"frozen_policy.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("FROZEN",json.dumps(lock),flush=True)
    if freeze_only:return lock
    audit=offline(data.AUDIT);test=offline(data.TEST)
    exact=replay_check(dev,audit,test,old)
    # Old 42 people are retrospective replay, not new independent subjects.
    expected_online=data.digest_rows(online_cache/"online_manifest.json")
    rows=[];days=[]
    def new_run(ids):
        records=[]
        for p in ids:
            z,r=online.load(online_cache,p,expected_online);rows.extend(r)
            days.append(dict(person=p,day=2,run=4,segments=len(z["y"]),valid=int(z["ok"].sum()),prefix_good=z["prefix_good"],reference_available=z["ref_ok"]))
            records.append(model(p).evaluate(z,old_frozen))
        return records
    online_audit=new_run(online.AUDIT);screen=sc.audit(online_audit,frozen)
    online_test=new_run(online.TEST);test_screen=sc.audit(online_test,frozen)
    m=dict(version="3.1.0",protocol=dict(dataset="NEMAR OpenBMI nm000338 v1.0.5",source=list(data.DONOR),development=list(data.DEV),
        retrospective_audit=list(data.AUDIT),retrospective_test=list(data.TEST),online_audit=list(online.AUDIT),online_test=list(online.TEST),online_run="ses-2/acq-test_run-4",
        grid=len(sc.GRID),risk_budget=sc.BUDGET,alpha_per_wrong_pair=sc.ALPHA,channels=list(cd.CHANNELS),bands=list(cd.BANDS),
        fresh_recordings=True,fresh_subjects=False,release=False),
        data=dict(reused_original_recordings=104,new_original_recordings=len(days),new_files=len(rows),new_bytes=sum(r["bytes"] for r in rows),online_days=days),
        v30_replay_exact=exact,frozen=frozen,retrospective_screen=sc.audit(audit,frozen),online_screen=screen,online_final_test_screen=test_screen,
        development=summary(dev,frozen),retrospective_audit=summary(audit,frozen),retrospective_test=summary(test,frozen),
        retrospective_combined=summary(audit+test,frozen),online_audit=summary(online_audit,frozen),online_test=summary(online_test,frozen),online_combined=summary(online_audit+online_test,frozen),seconds=round(time.monotonic()-start,2))
    # Preserve source pinning in the private cache; export only aggregate metrics.
    (online_cache/"online_manifest.json").write_text(json.dumps(rows,indent=2)+"\n")
    (report/"metrics.json").write_text(json.dumps(public_summary(m),indent=2,allow_nan=False)+"\n")
    print("EXACT PRIOR",exact,"ONLINE AUDIT",json.dumps(screen),"ONLINE TEST",json.dumps(test_screen),flush=True)
    for split in ("retrospective_combined","online_combined","online_test"):
        print(split,json.dumps({"methods":m[split]["methods"],"hand_discrimination":m[split]["hand_discrimination"]}),flush=True)
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=data.CACHE);p.add_argument("--online-cache",type=Path,default=online.CACHE);p.add_argument("--report",type=Path,default=REPORT)
    p.add_argument("--workers",type=int,default=12);p.add_argument("--preloaded",action="store_true");p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    if not a.preloaded:
        data.acquire(a.cache,a.workers)
        if not a.freeze_only:online.acquire(a.online_cache,a.workers)
    run(a.cache,a.online_cache,a.report,a.freeze_only)
if __name__=="__main__":main()
