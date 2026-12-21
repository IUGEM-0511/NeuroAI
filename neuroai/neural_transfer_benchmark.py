"""v1.2 fixed EEGNet-style cross-person T/E benchmark and 2a-to-2b binary transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,binary_windows,LABELS
from .command_model import concat,sub,fit_hierarchy,predict_hierarchy
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .transfer_model import fit_alignment,align
from .transfer_benchmark import source_ids
from .neural_transfer import (preprocess,fit_reference,transform,fit_net,scores,
                             SOURCE_EPOCHS,PERSONAL_EPOCHS,SOURCE_LR,PERSONAL_LR,FUSION_WEIGHT)

METHODS=("v11_unlabeled_aligned_pool","v11_one_run_aligned_ensemble",
         "neural_unlabeled_one_run","neural_one_labeled_run",
         "fusion_unlabeled_one_run","fusion_one_labeled_run")

def prepare(cache,s):
    parts=[];raw_neural=[];ys=[]
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad)
        f=descriptors(x,ok)
        mask=truth[ok]>=0
        z=preprocess(x[ok])
        if not parts:
            ref=fit_alignment(f);nref=fit_reference(z);reference_count=int(ok.sum())
        parts.append(sub(f,mask));ys.append(truth[ok][mask])
        raw_neural.append(transform(z[mask],nref))
    if len(parts)!=6:raise ValueError("Expected six task runs.")
    print("Prepared T",s,flush=True)
    return dict(subject=s,y=np.concatenate(ys),first_y=ys[0],
                aligned=align(concat(parts),ref),first=align(parts[0],ref),
                ref=ref,nref=nref,reference_count=reference_count,
                x=np.concatenate(raw_neural),first_x=raw_neural[0])

def prob(f,m):return predict_hierarchy(f,m)[0]

def score_fold(cache,rows,target,individual):
    ids=source_ids(rows,target)
    source=[r for r in rows if r["subject"] in ids]
    local=next(r for r in rows if r["subject"]==target)
    y=np.concatenate([r["y"] for r in source])
    pool=fit_hierarchy(concat([r["aligned"] for r in source]),y)
    personal=fit_hierarchy(local["first"],local["first_y"])
    print("Pretraining neural held-out fold",target,flush=True)
    model=fit_net(np.concatenate([r["x"] for r in source]),y,seed=79)
    fine=fit_net(local["first_x"],local["first_y"],model,epochs=PERSONAL_EPOCHS,
                 lr=PERSONAL_LR,seed=79)
    yy=[];pred={k:[] for k in METHODS}
    for _,raw,starts,labels,bad in runs(Path(cache)/"bnci2a"/f"A{target:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad)
        mask=ok&(truth>=0)
        f=align(descriptors(x,mask),local["ref"])
        p0=prob(f,pool)
        p1=.5*np.mean([prob(f,individual[s]) for s in ids],axis=0)+.5*prob(f,personal)
        z=transform(preprocess(x[mask]),local["nref"])
        n0=scores(model,z);n1=scores(fine,z)
        candidates=(p0,p1,n0,n1,(1-FUSION_WEIGHT)*p0+FUSION_WEIGHT*n0,
                    (1-FUSION_WEIGHT)*p1+FUSION_WEIGHT*n1)
        yy.append(truth[mask])
        for key,p in zip(METHODS,candidates):pred[key].append(p.argmax(1))
    print("Scored held-out E",target,flush=True)
    return np.concatenate(yy),{k:np.concatenate(p) for k,p in pred.items()}

def cross_dataset(cache):
    """Separate binary experiment: A T source only, B E evaluation, matched B T calibration.
    One fixed epoch per eligible hand trial, three common electrodes; no evaluation fit.
    """
    source_x=[];source_y=[]
    for s in range(1,10):
        x,y,*_=binary_windows(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a")
        # Source and target are in C3,Cz,C4 order. Source trial windows supply reference.
        z=preprocess(x,3)
        source_x.append(transform(z,fit_reference(z)));source_y.append(y)
    m=fit_net(np.concatenate(source_x),np.concatenate(source_y),epochs=SOURCE_EPOCHS,seed=79)
    # B reference comes from T task epochs selected by labels/annotations; although labels
    # aren't used to fit reference, this is task-segmented calibration, not label-free collection.
    yall=[];groups=[];refpred=[];personalpred=[];ncal=0;annotated=0
    for s in range(1,10):
        x,y,*_=binary_windows(Path(cache)/"bnci2b"/f"B{s:02d}T.mat","b")
        z=preprocess(x,3);ref=fit_reference(z);ncal+=len(y)
        fine=fit_net(transform(z,ref),y,m,epochs=PERSONAL_EPOCHS,lr=PERSONAL_LR,seed=79)
        ex,ey,n,_=binary_windows(Path(cache)/"bnci2b"/f"B{s:02d}E.mat","b")
        zz=transform(preprocess(ex,3),ref)
        yall.append(ey);groups.append(np.full(len(ey),s));annotated+=n
        refpred.append(scores(m,zz).argmax(1));personalpred.append(scores(fine,zz).argmax(1))
    yy=np.concatenate(yall);gg=np.concatenate(groups)
    return {"dataset":"BNCI 2014-004 (BCI Competition IV 2b)",
            "protocol":"Separate two-class A T to B E transfer, with B T task-selected reference or all B T labeled adaptation. Three channels. B E used only for scoring; prior NeuroAI versions used B historically.",
            "source_labeled_trials":sum(len(y) for y in source_y),"target_calibration_trials":ncal,
            "annotated_target_E_trials":annotated,
            "reference_only":metrics(yy,np.concatenate(refpred),gg,2),
            "labeled_adaptation":metrics(yy,np.concatenate(personalpred),gg,2)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v1.2.0/metrics.json")
    p.add_argument("--preloaded",action="store_true");p.add_argument("--threads",type=int,default=3)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if not a.preloaded:
        download_dataset(a.cache,"a");download_dataset(a.cache,"b")
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    individual={r["subject"]:fit_hierarchy(r["aligned"],r["y"]) for r in rows}
    folds=[score_fold(a.cache,rows,s,individual) for s in range(1,10)]
    yy=np.concatenate([r[0] for r in folds]);gg=np.concatenate([np.full(len(r[0]),i) for i,r in enumerate(folds,1)])
    d={"version":"1.2.0","dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "protocol":"Fixed retrospective held-person-out T/E. Source models use eight other participants. Target calibration uses first T task run, with signal-only reference; E samples never enter fitting or reference. All methods evaluated on the same valid labeled windows. Historical dataset, not a blind prospective cohort.",
       "labels":LABELS,"participants":9,"source_participants_per_fold":8,
       "total_target_reference_quality_valid_windows":sum(r["reference_count"] for r in rows),
       "total_target_first_run_labeled_windows":sum(len(r["first_y"]) for r in rows),
       "source_epochs":SOURCE_EPOCHS,"personal_epochs":PERSONAL_EPOCHS,
       "source_lr":SOURCE_LR,"personal_lr":PERSONAL_LR,"fusion_weight":FUSION_WEIGHT,
       "methods":{k:metrics(yy,np.concatenate([r[1][k] for r in folds]),gg,5) for k in METHODS}}
    print("Matched five-state:",[(k,round(100*v["mean_subject_balanced_accuracy"],4)) for k,v in d["methods"].items()],flush=True)
    d["cross_dataset"]=cross_dataset(a.cache)
    print("Cross-dataset:",[(k,round(100*d["cross_dataset"][k]["mean_subject_balanced_accuracy"],4)) for k in ("reference_only","labeled_adaptation")],flush=True)
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);write(dest,d)
if __name__=="__main__":main()
