"""Full OpenBMI v3.0 cross-date benchmark with independent subject-level gate."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from . import cross_day as cd
from . import openbmi_benchmark as ob
from . import openbmi_scale_data as data
from . import drift_aware as da

FEATURES=len(cd.BANDS)*cd.N*(cd.N+1)//2
V29_METRICS=Path("benchmarks/v2.9.0/metrics.json")

def feats(day,ref,mask=None):
    take=day["ok"] if mask is None else day["ok"]&mask
    c=day["c"][take]
    if not len(c):return np.empty((0,FEATURES))
    return cd.features(c.reshape(-1,*c.shape[2:]),ref).reshape(len(c),2,FEATURES).mean(1)

def block(day,first):
    take=(day["trial"]<60)==first
    return feats(day,day["ref"],take),day["y"][day["ok"]&take]

def supported(pair):
    return all((pair[1]==k).any() for k in cd.CLASS_NAMES)

def full_scores(day,ref,heads,mask=None):
    ok=day["ok"] if mask is None else day["ok"]&mask
    x=feats(day,ref,mask)
    s=np.zeros((len(day["y"]),3));s[:,0]=1.
    if len(x):s[ok]=cd.scores(heads,x)
    return s,x,ok

def verifier(model,x,ok):
    out=np.zeros(len(ok))
    if len(x):out[ok]=model.predict_proba(x)[:,1]
    return out

def recall(y,p):
    n=int((y==2).sum())
    return float(((y==2)&(p==2)).sum()/n) if n else None

class Donors:
    def __init__(self,days):
        self.first=[block(z,True) for z in days]
        self.mine=[block(z,False) for z in days]
        if not all(supported(p) for p in self.first+self.mine):raise ValueError("Donor calibration lacks required class")
        self.heads=ob.fit_heads(ob.fit_block(self.first,[1/len(days)]*len(days)))
        self.hard_blocks=ob.mine(self.heads,self.mine,[.5/len(days)]*len(days))
        self.hard=cd.fit_balanced(self.hard_blocks,2,hard=True)
        self.uniform=cd.fit_balanced(self.hard_blocks,2,hard=False)
        self.n=len(days)

    def personalized(self,d1):
        first=block(d1,True);mine=block(d1,False)
        if not supported(first) or not supported(mine):
            return self.heads,self.hard,self.uniform,False
        heads=ob.fit_heads(ob.fit_block([*self.first,first],[.5/self.n]*self.n+[.5]))
        mining=[*self.hard_blocks,*ob.mine(heads,[mine],[.5])]
        hard=cd.fit_balanced(mining,2,hard=True)
        uniform=cd.fit_balanced(mining,2,hard=False)
        return heads,hard,uniform,True

def person(d1,d2,donors):
    if d1["p"]!=d2["p"] or d1["day"]!=1 or d2["day"]!=2:raise ValueError("Incorrect day pairing")
    heads,hard,uniform,personal=donors.personalized(d1)
    base_scores,_,_=full_scores(d2,d1["ref"],heads)
    b=cd.predict(base_scores);b[~d2["ok"]]=-1
    adaptation=bool(personal and d1["ref_ok"] and d2["ref_ok"])
    adapted={}
    for strength in da.STRENGTHS:
        ref=da.interpolate(d1["ref"],d2["ref"],strength) if adaptation else d1["ref"]
        s,x,ok=full_scores(d2,ref,heads)
        h=verifier(hard,x,ok);u=verifier(uniform,x,ok)
        if not adaptation:
            # Same exact baseline for every adaptive diagnostic or candidate.
            s[:]=[1.,0.,0.];s[b==1]=[0.,1.,0.];s[b==2]=[0.,0.,1.]
            h[:]=0.;u[:]=0.;h[b==2]=1.;u[b==2]=1.
        adapted[strength]=dict(heads=s,hard=h,uniform=u)
    take=d1["trial"]>=60
    d1s,_,_=full_scores(d1,d1["ref"],heads,take);d1b=cd.predict(d1s);d1b[~(d1["ok"]&take)]=-1
    return dict(person=d1["p"],y=d2["y"],ok=d2["ok"],base=b,base_scores=base_scores,adapted=adapted,
                drift=da.drift(d1,d2),adaptation_available=adaptation,personalized=personal,
                flags=d2["flags"],quality_day1=int((~d1["ok"]).sum()),quality_day2=int((~d2["ok"]).sum()),
                day1_held=cd.counts(d1["y"][take],d1b[take]),
                day1_right_recall=recall(d1["y"][take],d1b[take]),
                laterality_day1=da.laterality(d1),laterality_day2=da.laterality(d2),
                score_auc_left=da.ranking_auc(d2["y"],d2["ok"],base_scores,1),score_auc_fixation=da.ranking_auc(d2["y"],d2["ok"],base_scores,0),
                failure=da.classify_failures(d2["y"],d2["ok"],base_scores,b,d2["flags"]))

def preds(r,frozen,release=False):
    b=r["base"];a=r["adapted"][1.];half=r["adapted"][.5]
    cut=frozen["cutoff"]
    p={
      "day1_frozen":b.copy(),
      "day2_aligned":cd.predict(a["heads"]),
      "half_aligned":cd.predict(half["heads"]),
      "aligned_uniform_fixed":cd.candidate(b,a["heads"],a["uniform"],da.FIXED),
      "aligned_hard_fixed":cd.candidate(b,a["heads"],a["hard"],da.FIXED),
      "half_hard_fixed":da.candidate(r,(.5,"all",da.FIXED),cut),
      "drift_high_half_fixed":da.candidate(r,(.5,"high",da.FIXED),cut),
      "v29_frozen_candidate":da.candidate(r,(1.,"all",da.V29),cut),
      "v30_frozen_candidate":da.candidate(r,frozen["policy"],cut)
    }
    p["selected_policy"]=p["v30_frozen_candidate"].copy() if release else b.copy()
    for v in p.values():v[~r["ok"]]=-1
    return p

def check_v29(dev):
    m=json.loads(V29_METRICS.read_text())
    group={"development":(5,6,7),"independent_audit":(8,9),"test":(10,11,12)}
    names={"day1_frozen":"day1_frozen","day2_aligned":"day2_aligned",
           "aligned_uniform_fixed":"aligned_uniform_fixed","aligned_hard_fixed":"aligned_hard_fixed","v29_frozen_candidate":"frozen_candidate"}
    for split,ids in group.items():
        records=[r for r in dev if r["person"] in ids]
        y=np.concatenate([r["y"] for r in records])
        ps=[preds(r,{"cutoff":None,"policy":None}) for r in records]
        for new,old in names.items():
            now=cd.counts(y,np.concatenate([v[new] for v in ps]))
            if now!=m[split]["methods"][old]:raise ValueError(f"v2.9 replay mismatch {split}/{old}: {now}")
    return True

def aggregate_failure(records):
    out={"total":0,"categories":{},"quality_flags":{}}
    for r in records:
        f=r["failure"];out["total"]+=f["total"]
        for field in ("categories","quality_flags"):
            for k,v in f[field].items():out[field][k]=out[field].get(k,0)+v
    return out

def summarize(records,frozen,release):
    if not records:return None
    ps=[preds(r,frozen,release) for r in records];y=np.concatenate([r["y"] for r in records])
    methods={name:cd.counts(y,np.concatenate([p[name] for p in ps])) for name in ps[0]}
    pairs={name:da.paired(records,[p[name] for p in ps]) for name in ps[0] if name!="day1_frozen"}
    by=[]
    for r,p in zip(records,ps):
        stats={name:cd.counts(r["y"],v) for name,v in p.items()}
        by.append(dict(person=r["person"],personalized=r["personalized"],adaptation_available=r["adaptation_available"],drift=r["drift"],
                       quality_day1=r["quality_day1"],quality_day2=r["quality_day2"],day1_held=r["day1_held"],
                       day1_right_recall=r["day1_right_recall"],laterality_day1=r["laterality_day1"],laterality_day2=r["laterality_day2"],
                       score_auc_left=r["score_auc_left"],score_auc_fixation=r["score_auc_fixation"],failure=r["failure"],methods=stats))
    return dict(people=len(records),methods=methods,paired=pairs,by_person=by,failure=aggregate_failure(records))

def diagnostics(records,frozen):
    if not records:return None
    ps=[preds(r,frozen) for r in records]
    base=[recall(r["y"],v["day1_frozen"]) for r,v in zip(records,ps)]
    full=[recall(r["y"],v["day2_aligned"]) for r,v in zip(records,ps)]
    half=[recall(r["y"],v["half_aligned"]) for r,v in zip(records,ps)]
    old=[r["day1_right_recall"] for r in records]
    dist=[r["drift"]["distance"] if r["drift"] is not None else None for r in records]
    lat=[r["laterality_day2"] for r in records]
    qual=[r["failure"]["categories"]["quality_rejected"]/max(1,r["failure"]["total"]) for r in records]
    left_auc=[r["score_auc_left"] for r in records if r["score_auc_left"] is not None]
    fix_auc=[r["score_auc_fixation"] for r in records if r["score_auc_fixation"] is not None]
    good=lambda x,z:None if x is None or z is None else x-z
    delta=[good(a,b) for a,b in zip(full,base)]
    dh=[good(a,b) for a,b in zip(half,base)]
    cross=[good(a,b) for a,b in zip(base,old)]
    cut=frozen["cutoff"]
    strata={}
    for label in ("low","high","unavailable"):
        group=[r for r in records if (r["drift"] is None if label=="unavailable" else (r["drift"] is not None and cut is not None and ((r["drift"]["distance"]<=cut)==(label=="low"))))]
        if group:
            s=summarize(group,frozen,False);strata[label]=dict(people=len(group),methods=s["methods"],failure=s["failure"])
    return dict(people=len(records),fixed_baseline_threshold_curve=da.threshold_curve(records),
                score_margin_auc={"right_vs_left":{"people":len(left_auc),"median":float(np.median(left_auc)) if left_auc else None},"right_vs_fixation":{"people":len(fix_auc),"median":float(np.median(fix_auc)) if fix_auc else None}},drift_available=sum(v is not None for v in dist),
                drift_median=float(np.median([v for v in dist if v is not None])) if any(v is not None for v in dist) else None,
                day1_to_day2_recall_delta=da.bootstrap_delta([v for v in cross if v is not None]),
                full_alignment_recall_delta=da.bootstrap_delta([v for v in delta if v is not None]),
                half_alignment_recall_delta=da.bootstrap_delta([v for v in dh if v is not None]),
                correlations={"drift_vs_full_alignment_gain":da.corr(dist,delta),"drift_vs_half_alignment_gain":da.corr(dist,dh),"drift_vs_cross_day_change":da.corr(dist,cross),
                              "day1_held_recall_vs_day2":da.corr(old,base),"day2_laterality_vs_day2_recall":da.corr(lat,base),"quality_reject_rate_vs_day2_recall":da.corr(qual,base)},
                full_alignment_people=dict(improved=sum(v>0 for v in delta if v is not None),worsened=sum(v<0 for v in delta if v is not None),unchanged=sum(v==0 for v in delta if v is not None)),
                half_alignment_people=dict(improved=sum(v>0 for v in dh if v is not None),worsened=sum(v<0 for v in dh if v is not None),unchanged=sum(v==0 for v in dh if v is not None)),
                strata=strata)

def run(cache,report,allow_incomplete=False,freeze_only=False):
    report.mkdir(parents=True,exist_ok=True);t=time.monotonic()
    expected={**data.digest_rows(data.OLD_MANIFEST),**data.digest_rows(data.NEW_MANIFEST)}
    manifests={};day_info={};missing=[];memo={}
    def get(p,d):
        if (p,d) not in memo:
            z,rows=data.load_cache(cache,p,d,expected)
            manifests[p,d]=rows;day_info[p,d]=dict(person=p,day=d,samples=z["n_samples"],segments=len(z["y"]),valid=int(z["ok"].sum()),prefix_good=z["prefix_good"],reference_available=z["ref_ok"])
            memo[p,d]=z
        return memo[p,d]
    donors=Donors([get(p,1) for p in data.DONOR])
    dev=[person(get(p,1),get(p,2),donors) for p in data.DEV]
    exact=check_v29(dev)
    frozen=da.select(dev)
    lock=report/"frozen_policy.json"
    frozen_obj={"protocol":"v3.0.0","development_people":list(data.DEV),"v29_replay_exact":exact,"frozen":frozen}
    pinned_lock=Path("benchmarks/v3.0.0/frozen_policy.json")
    for earlier in (lock,pinned_lock):
        if earlier.exists() and json.loads(earlier.read_text())!=frozen_obj:raise ValueError("Frozen development policy changed")
    lock.write_text(json.dumps(frozen_obj,indent=2)+"\n")
    print("DEVELOPMENT FROZEN",json.dumps(frozen_obj),flush=True)
    if freeze_only:return frozen_obj
    def collect(ids):
        out=[]
        for p in ids:
            try:d1=get(p,1);d2=get(p,2)
            except FileNotFoundError as e:
                if not allow_incomplete:raise
                missing.append(dict(person=p,reason="missing_cache",file=str(e)));continue
            out.append(person(d1,d2,donors))
        return out
    # Freeze before loading audit or test participant data into models.
    audit=collect(data.AUDIT)
    audited=da.audit(audit,frozen,len(data.AUDIT))
    print("AUDIT",json.dumps(audited),flush=True)
    test=collect(data.TEST)
    test_pair=da.paired(test,[da.candidate(r,frozen["policy"],frozen["cutoff"]) for r in test]) if test and frozen["policy"] is not None else None
    test_emp=bool(test_pair is not None and len(test)==len(data.TEST) and da.strict_gain(test_pair))
    release=bool(audited["statistical"] and test_emp)
    rows=[r for _,rr in sorted(manifests.items()) for r in rr]
    # If one day of a missing pair was read, declare this explicitly; never claim
    # that recording was part of the complete-person evaluation.
    new_people=[r["person"] for r in audit+test]
    metrics=dict(version="3.0.0",protocol=dict(dataset="OpenBMI NEMAR nm000338 v1.0.5",run="acq-train_run-1",donor=list(data.DONOR),development=list(data.DEV),audit=list(data.AUDIT),test=list(data.TEST),
                strengths=list(da.STRENGTHS),routes=list(da.ROUTES),grid_size=len(da.CANDIDATE_GRID),risk_budget=cd.BUDGET,alpha_per_negative_class=cd.ALPHA,
                baseline_threshold=cd.BASE,prefix_seconds=cd.PREFIX,channels=list(cd.CHANNELS)),
                data=dict(expected_recordings=len(data.JOBS),recordings=len(manifests),files=len(rows),bytes=sum(r["bytes"] for r in rows),new_complete_people=new_people,missing=missing,
                          complete=(len(audit)==len(data.AUDIT) and len(test)==len(data.TEST) and len(manifests)==len(data.JOBS)),days=[v for _,v in sorted(day_info.items())]),
                frozen=frozen,v29_replay_exact=exact,audit=audited,final_test_gate=dict(empirical=test_emp,comparison=test_pair,release=release),
                development=summarize(dev,frozen,release),independent_audit=summarize(audit,frozen,release),test=summarize(test,frozen,release),
                fresh_diagnostics=diagnostics(audit+test,frozen),test_diagnostics=diagnostics(test,frozen),seconds=round(time.monotonic()-t,2))
    (report/"openbmi_manifest.json").write_text(json.dumps(rows,indent=2)+"\n")
    (report/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print("FINAL",json.dumps({"data":metrics["data"]["recordings"],"fresh":len(new_people),"release":release,"audit":len(audit),"test":len(test),"diagnostics":metrics["fresh_diagnostics"],"test_methods":metrics["test"]["methods"] if test else None}),flush=True)
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=data.CACHE);p.add_argument("--report",type=Path,default=data.REPORT)
    p.add_argument("--workers",type=int,default=12);p.add_argument("--preloaded",action="store_true");p.add_argument("--allow-incomplete",action="store_true");p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    if not a.preloaded:data.acquire(a.cache,a.workers,data.JOBS[:20] if a.freeze_only else data.JOBS)
    run(a.cache,a.report,a.allow_incomplete,a.freeze_only)

if __name__=="__main__":main()
