"""v1.3 source-only self-supervision, whole-trial calibration budgets and joint binary transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,binary_windows,LABELS
from .command_model import concat,sub,fit_hierarchy,predict_hierarchy,describe
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .transfer_model import fit_alignment,align
from .transfer_benchmark import source_ids
from .sample_efficient import (valid_budget,aligned_vectors,fit_masked_encoder,fit_weighted,
                               generic_reference,generic_vectors,BUDGETS,SSL_EPOCHS,MASK_RATE,
                               TARGET_WEIGHT,FUSION_WEIGHT)

METHODS=("classical","weighted_raw","weighted_ssl","classical_ssl_fusion")

def prepare(cache,s):
    parts=[];ys=[];pretrain=[]
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(raw);f=descriptors(x,ok)
        truth=stream_truth(ends,starts,y,bad)[ok]
        if not parts:
            ref=fit_alignment(f);nref=int(ok.sum())
            trial=np.searchsorted(starts,ends[ok]-1,side="right")-1
            first_trial=trial[truth>=0]
        z=aligned_vectors(f,ref)
        pretrain.append(z)
        parts.append(sub(align(f,ref),truth>=0));ys.append(truth[truth>=0])
    if len(parts)!=6:raise ValueError("Expected six T task runs.")
    full=concat(parts);y=np.concatenate(ys);first=parts[0];first_y=ys[0]
    # Feature maps are identical to aligned_vectors for the labeled subset.
    xx=[]
    off=0
    # Avoid retaining another full feature copy in the preprocessing loop.
    for z,part in zip(pretrain,parts):
        # The selection mask must be reconstructed from the already-selected covariance
        # descriptors rather than relying on unlabeled ordering; compute tangent vectors.
        from .command_model import geometric_features
        xx.append(geometric_features(part,np.eye(part[0].shape[-1])).astype(np.float32))
    print("Prepared T",s,flush=True)
    return {"subject":s,"y":y,"first_y":first_y,"first_trial":first_trial,
            "full":full,"first":first,"z":np.concatenate(xx),"first_z":xx[0],
            "pretrain":np.concatenate(pretrain),"ref":ref,"nref":nref}

def p(f,m):return predict_hierarchy(f,m)[0]

def fold(cache,rows,target,individual):
    ids=source_ids(rows,target);src=[r for r in rows if r["subject"] in ids]
    local=next(r for r in rows if r["subject"]==target)
    sy=np.concatenate([r["y"] for r in src]);z=np.concatenate([r["z"] for r in src])
    pooled=fit_hierarchy(concat([r["full"] for r in src]),sy)
    enc=fit_masked_encoder(np.concatenate([r["pretrain"] for r in src]))
    x=enc.features(z)
    print("Pretrained masked encoder",target,flush=True)
    models={};counts={}
    for b in BUDGETS:
        mask=np.zeros(len(local["first_y"]),bool) if b==0 else np.ones(len(local["first_y"]),bool) if b=="full" else valid_budget(local["first_y"],local["first_trial"],b,5)
        counts[str(b)]={"labeled_windows":int(mask.sum()),"labeled_trials":int(len(np.unique(local["first_trial"][mask])))}
        if b==0:
            m=None;raw=fit_weighted(z,sy);ssl=fit_weighted(x,sy)
        else:
            ty=local["first_y"][mask];tz=local["first_z"][mask]
            m=fit_hierarchy(sub(local["first"],mask),ty)
            raw=fit_weighted(z,sy,tz,ty);ssl=fit_weighted(x,sy,enc.features(tz),ty)
        models[str(b)]=(m,raw,ssl)
    yy=[];pred={str(b):{k:[] for k in METHODS} for b in BUDGETS}
    for _,raw,starts,labels,bad in runs(Path(cache)/"bnci2a"/f"A{target:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad)
        mask=ok&(truth>=0)
        f=descriptors(x,mask);af=align(f,local["ref"]);z=aligned_vectors(f,local["ref"])
        h=enc.features(z)
        base=p(af,pooled);ensemble=np.mean([p(af,individual[s]) for s in ids],axis=0)
        yy.append(truth[mask])
        for b,(personal,raw,ssl) in models.items():
            classical=base if personal is None else .5*(ensemble+p(af,personal))
            rp=raw.predict(z);sp=ssl.predict(h)
            for key,q in zip(METHODS,(classical,rp,sp,(1-FUSION_WEIGHT)*classical+FUSION_WEIGHT*sp)):
                pred[b][key].append(q.argmax(1))
    print("Scored all trial budgets for held-out E",target,flush=True)
    return np.concatenate(yy),{b:{k:np.concatenate(v) for k,v in m.items()} for b,m in pred.items()},counts

def binary_features(cache,kind,s,session):
    x,y,annotated,_=binary_windows(Path(cache)/("bnci2"+kind)/f"{kind.upper()}{s:02d}{session}.mat",kind)
    f=concat([describe(x[i:i+128]) for i in range(0,len(x),128)])
    return f,y,annotated

def binary_joint(cache):
    # Separate two-hand branch. Source A T, and optionally eight other B T participants.
    # Each B target reference is all eligible task epochs in its T recordings. No B E fitting.
    ax=[];ay=[]
    for s in range(1,10):
        f,y,_=binary_features(cache,"a",s,"T");ax.append(generic_vectors(f,generic_reference(f)));ay.append(y)
    a=np.concatenate(ax);ya=np.concatenate(ay)
    b={}
    for s in range(1,10):
        f,y,_=binary_features(cache,"b",s,"T");ref=generic_reference(f);b[s]=(generic_vectors(f,ref),y,ref)
    a_only=fit_weighted(a,ya,classes=2)
    yy=[];groups=[];pred={k:[] for k in ("a_only","a_plus_other_b","a_plus_other_b_four_per_class")}
    cal=0;annotated=0
    for s in range(1,10):
        other=[v for j,v in b.items() if j!=s]
        z=np.concatenate([a]+[v[0] for v in other]);y=np.concatenate([ya]+[v[1] for v in other])
        tz,ty,ref=b[s];ix=np.concatenate([np.flatnonzero(ty==k)[:4] for k in (0,1)])
        if len(ix)!=8:raise ValueError("Insufficient B target labeled trials.")
        joint=fit_weighted(z,y,classes=2);personal=fit_weighted(z,y,tz[ix],ty[ix],classes=2)
        f,ey,n=binary_features(cache,"b",s,"E");ez=generic_vectors(f,ref)
        yy.append(ey);groups.append(np.full(len(ey),s));annotated+=n;cal+=len(ty)
        for k,m in zip(pred,(a_only,joint,personal)):pred[k].append(m.predict(ez).argmax(1))
    ys=np.concatenate(yy);g=np.concatenate(groups)
    return {"dataset":"BNCI 2014-004 (BCI Competition IV 2b)",
            "protocol":"Three common channels, A T source only versus A T plus eight other B T subjects. Target B T task/artifact-selected eligible epochs fit reference; optional earliest four per hand class labeled. B E scoring only. Both datasets historical.",
            "source_a_labeled_trials":len(ya),"target_b_reference_trials_total":cal,
            "target_b_labeled_trials_budget_total":9*8,"annotated_target_b_E_trials":annotated,
            "methods":{k:metrics(ys,np.concatenate(v),g,2) for k,v in pred.items()}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.3.0/metrics.json");p.add_argument("--preloaded",action="store_true")
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if not a.preloaded:download_dataset(a.cache,"a");download_dataset(a.cache,"b")
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    individual={r["subject"]:fit_hierarchy(r["full"],r["y"]) for r in rows}
    scored=[fold(a.cache,rows,s,individual) for s in range(1,10)]
    yy=np.concatenate([r[0] for r in scored]);g=np.concatenate([np.full(len(r[0]),s) for s,r in enumerate(scored,1)])
    budgets={}
    for b in map(str,BUDGETS):
        budgets[b]={"labeled_windows_total":sum(r[2][b]["labeled_windows"] for r in scored),
                    "labeled_trials_total":sum(r[2][b]["labeled_trials"] for r in scored),
                    "methods":{k:metrics(yy,np.concatenate([r[1][b][k] for r in scored]),g,5) for k in METHODS}}
        print("Budget",b,[(k,round(100*v["mean_subject_balanced_accuracy"],4)) for k,v in budgets[b]["methods"].items()],flush=True)
    d={"version":"1.3.0","dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "protocol":"Historical nine held-person-out T/E folds. Source eight T sessions, all quality-valid source windows for masked descriptor self-supervision. Target first T run only, signal-only reference. Labels from earliest eligible complete trials per class or full first run. E scoring only, no E model selection.",
       "labels":LABELS,"participants":9,"source_participants_per_fold":8,
       "total_target_reference_quality_valid_windows":sum(r["nref"] for r in rows),
       "mask_rate":MASK_RATE,"ssl_epochs":SSL_EPOCHS,"target_weight":TARGET_WEIGHT,"fusion_weight":FUSION_WEIGHT,
       "budgets":budgets}
    d["binary_joint"]=binary_joint(a.cache)
    print("Binary joint",[(k,round(100*v["mean_subject_balanced_accuracy"],4)) for k,v in d["binary_joint"]["methods"].items()],flush=True)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
if __name__=="__main__":main()
