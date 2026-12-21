"""v1.5 matched noise augmentation and external-background gate benchmarking."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .command_data import download_dataset,runs,stream_truth,LABELS,quality
from .command_model import concat
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .transfer_model import fit_alignment
from .transfer_benchmark import source_ids
from .sample_efficient import aligned_vectors
from .noise_aware import (augment_features,fit_noise_aware,apply_policy,AUGMENT_SD_RANGE,
                          MIN_ACTIVE_RECALL)
from .signal_guard import SignalShiftGuard
from .hybrid_benchmark import rest_raw
from .adaptive_benchmark import fetch_rest_set

TRAIN_REST=tuple(range(60,80))
VALID_REST=tuple(range(80,90))
TEST_REST=tuple(range(90,110))
NOISE_LEVELS=(0,5,10,15)
POLICIES=("confidence_only","confidence_guard","mi_only_joint","rest_aware_joint")

def prepare(cache,s):
    xs=[];ys=[];aug=[];ay=[]
    rng=np.random.default_rng(15000+s)
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad);mask=ok&(truth>=0)
        if not xs:
            ref=fit_alignment(descriptors(x,ok));guard=SignalShiftGuard.fit(x[ok]);nref=int(ok.sum())
            trials=(np.searchsorted(starts,ends[mask]-1,side="right")-1)
        w=x[mask];y=truth[mask];z=aligned_vectors(descriptors(x,mask),ref)
        az,azy,aok=augment_features(w,y,ref,rng)
        if not xs:first_ids=np.flatnonzero(aok)
        xs.append(z);ys.append(y);aug.append(az);ay.append(azy)
    if len(xs)!=6:raise ValueError("Expected six task runs.")
    print("Prepared augmented T",s,flush=True)
    return dict(subject=s,x=np.concatenate(xs),y=np.concatenate(ys),a=np.concatenate(aug),ay=np.concatenate(ay),
                first=xs[0],first_y=ys[0],first_a=aug[0],first_ay=ay[0],first_ids=first_ids,
                trials=trials,ref=ref,guard=guard,nref=nref)

def rest_features(cache,subjects,subsample):
    result=[]
    for s in subjects:
        for r in (1,2):
            path=Path(cache)/"rest"/f"S{s:03d}R{r:02d}.edf"
            x,ok,_=rest_raw(path)
            if subsample:
                x=x[::4];ok=ok[::4]
            if not ok.any():raise ValueError("Empty rest recording.")
            result.append((r,x,ok,descriptors(x,ok)))
    return result

def score_valid(model,guard,x,f,ref):
    z=aligned_vectors(f,ref);p=model.scores(z);clean=model.clean_classifier.predict(z)
    good=guard.accept(x);uncertain=p.max(1)>=model.confidence;state=p.argmax(1)
    act=model.activity.predict(z)[:,1];mi=model.activity_mi_only.predict(z)[:,1]
    decisions={
        "confidence_only":np.where(uncertain,state,-1),
        "confidence_guard":np.where(uncertain&good,state,-1),
        "mi_only_joint":apply_policy(p,model.confidence,good,mi,model.mi_threshold)[0],
        "rest_aware_joint":apply_policy(p,model.confidence,good,act,model.activity_threshold)[0],
    }
    return clean.argmax(1),p.argmax(1),decisions

def fold(cache,rows,s,rest_train,rest_validate,rest_test):
    ids=source_ids(rows,s);src=[r for r in rows if r["subject"] in ids]
    local=next(r for r in rows if r["subject"]==s)
    sx=np.concatenate([r["x"] for r in src]);sy=np.concatenate([r["y"] for r in src])
    sa=np.concatenate([r["a"] for r in src]);say=np.concatenate([r["ay"] for r in src])
    ref=local["ref"];guard=local["guard"]
    rt=aligned_vectors(rest_train,ref);rv=aligned_vectors(rest_validate,ref)
    model=fit_noise_aware(sx,sy,sa,say,local["first"],local["first_y"],local["first_a"],local["first_ay"],
                          local["first_ids"],local["trials"],rt,rv)
    print("Fitted noise-aware and background gate",s,flush=True)
    by={str(k):dict(y=[],clean=[],aug=[],decisions={p:[] for p in POLICIES},n_all=0) for k in NOISE_LEVELS}
    rng={k:np.random.default_rng(150000+100*k+s) for k in NOISE_LEVELS}
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad)
        mask=ok&(truth>=0);x=x[mask];y=truth[mask]
        for k in NOISE_LEVELS:
            w=x if k==0 else (x+rng[k].normal(0,k,x.shape)).astype(np.float32)
            ok=quality(w);r=by[str(k)];r["n_all"]+=len(w)
            if not ok.any():continue
            clean,aug,dec=score_valid(model,guard,w[ok],descriptors(w,ok),ref)
            r["y"].append(y[ok]);r["clean"].append(clean);r["aug"].append(aug)
            for p in POLICIES:r["decisions"][p].append(dec[p])
    for r in by.values():
        for key in ("y","clean","aug"):r[key]=np.concatenate(r[key])
        r["decisions"]={k:np.concatenate(v) for k,v in r["decisions"].items()}
    rest={}
    for eye,x,ok,f in rest_test:
        r=rest.setdefault(str(eye),{"windows":0,"quality_valid":0,"forced_clean_active":0,"forced_aug_active":0,
                                    **{k:{"accepted":0,"active":0} for k in POLICIES}})
        clean,aug,dec=score_valid(model,guard,x[ok],f,ref)
        r["windows"]+=len(x);r["quality_valid"]+=int(ok.sum())
        r["forced_clean_active"]+=int((clean>0).sum());r["forced_aug_active"]+=int((aug>0).sum())
        for k,p in dec.items():r[k]["accepted"]+=int((p>=0).sum());r[k]["active"]+=int((p>0).sum())
    print("Scored joint clean/noise/rest",s,flush=True)
    return by,rest,{"confidence":model.confidence,"activity_threshold":model.activity_threshold,
                    "mi_threshold":model.mi_threshold}

def policy_metrics(y,p,all_windows):
    y=np.asarray(y);p=np.asarray(p);ok=p>=0;active=p>0
    correct=(p==y)&ok;truly_active=y>0;idle=y==0
    return {"quality_valid_windows":len(y),"all_original_windows":all_windows,"accepted":int(ok.sum()),
            "coverage_all":float(ok.sum()/all_windows),
            "accepted_accuracy":float(correct.sum()/ok.sum()) if ok.any() else None,
            "correct_fraction_all":float(correct.sum()/all_windows),
            "idle_active_fraction_quality_valid":float((active&idle).sum()/idle.sum()),
            "correct_active_fraction_quality_valid":float((correct&truly_active).sum()/truly_active.sum()),
            "class_coverage_quality_valid":[float(ok[y==k].mean()) if (y==k).any() else None for k in range(5)]}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.5.0/metrics.json");p.add_argument("--preloaded",action="store_true")
    a=p.parse_args()
    if not a.preloaded:
        download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    rt=concat([r[3] for r in rest_features(a.cache,TRAIN_REST,True)])
    rv=concat([r[3] for r in rest_features(a.cache,VALID_REST,True)])
    test=rest_features(a.cache,TEST_REST,False)
    print("Prepared disjoint rest groups",flush=True)
    folds=[fold(a.cache,rows,s,rt,rv,test) for s in range(1,10)]
    noise={}
    for level in map(str,NOISE_LEVELS):
        rr=[f[0][level] for f in folds];y=np.concatenate([r["y"] for r in rr])
        group=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rr,1)])
        n=sum(r["n_all"] for r in rr)
        noise[level]={"original_windows":n,"quality_valid":len(y),
                      "clean_trained":metrics(y,np.concatenate([r["clean"] for r in rr]),group,5),
                      "noise_augmented":metrics(y,np.concatenate([r["aug"] for r in rr]),group,5),
                      "policies":{k:policy_metrics(y,np.concatenate([r["decisions"][k] for r in rr]),n) for k in POLICIES}}
    rest={}
    for eye in ("1","2"):
        rr=[f[1][eye] for f in folds]
        r={k:sum(a[k] for a in rr) for k in ("windows","quality_valid","forced_clean_active","forced_aug_active")}
        for k in POLICIES:
            r[k]={key:sum(a[k][key] for a in rr) for key in ("accepted","active")}
            r[k]["active_fraction_all"]=r[k]["active"]/r["windows"]
            r[k]["coverage_all"]=r[k]["accepted"]/r["windows"]
        r["forced_clean_active_fraction_all"]=r["forced_clean_active"]/r["windows"]
        r["forced_aug_active_fraction_all"]=r["forced_aug_active"]/r["windows"]
        rest["eyes_open" if eye=="1" else "eyes_closed"]=r
    d={"version":"1.5.0","dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "protocol":"Historical nine held-user T/E folds, clean training vs one random 3–18 µV white-noise copy per quality-valid labeled T window. Target first T run reference and labels. Two trial-grouped calibration OOF passes select confidence and activity thresholds, distinct external resting train/validation/test people. E and external test never used for fitting. Scores/states only, no commands.",
       "labels":LABELS,"source_participants_per_fold":8,"participants":9,
       "target_label_windows_total":sum(len(r["first_y"]) for r in rows),
       "target_reference_windows_total":sum(r["nref"] for r in rows),
       "source_task_augmented_windows_total":sum(len(r["ay"]) for r in rows),
       "augmentation_sd_range_uv":AUGMENT_SD_RANGE,"minimum_calibration_active_recall":MIN_ACTIVE_RECALL,
       "rest_split":{"train_subjects":list(TRAIN_REST),"validation_subjects":list(VALID_REST),
                     "test_subjects":list(TEST_REST),"train_windows_subsampled":len(rt[0]),
                     "validation_windows_subsampled":len(rv[0]),"test_recordings":len(test)},
       "mean_thresholds":{k:float(np.mean([r[2][k] for r in folds])) for k in ("confidence","activity_threshold","mi_threshold")},
       "noise":noise,"external_rest_test":rest}
    print("Forced BA",[(k,round(100*r["clean_trained"]["mean_subject_balanced_accuracy"],3),
                       round(100*r["noise_augmented"]["mean_subject_balanced_accuracy"],3)) for k,r in noise.items()],flush=True)
    print("Policies",[(k,r["policies"]["rest_aware_joint"]) for k,r in noise.items()],flush=True)
    print("Rest",rest,flush=True)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
if __name__=="__main__":main()
