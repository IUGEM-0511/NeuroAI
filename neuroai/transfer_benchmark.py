"""v1.1 held-person-out transfer: fixed methods, T-only fitting, aggregate E scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .command_data import download_dataset, runs, stream_truth, LABELS
from .command_model import concat, sub, fit_hierarchy, predict_hierarchy
from .command_benchmark import metrics, write
from .reliable_benchmark import full_grid, descriptors
from .transfer_model import fit_alignment, align, PERSONAL_WEIGHT

# All conditions and weights are fixed before E scoring; no selection on E.
METHODS = (
    "v10_zero_target", "v10_one_labeled_run",
    "zero_target_source_ensemble", "zero_target_pooled_ensemble",
    "unlabeled_run_aligned_pool", "unlabeled_run_aligned_ensemble",
    "one_labeled_run_aligned_pool", "one_labeled_run_aligned_ensemble",
    "one_labeled_run_combined",
)

def prepare(cache,s):
    parts,ys=[],[]
    ref=None
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(raw)
        f=descriptors(x,ok)
        truth=stream_truth(ends,starts,y,bad)
        # Reference uses ONLY the first run's signal-quality-valid windows, including
        # transitions; neither labels nor trial/artifact annotations select this reference.
        if ref is None:
            ref=fit_alignment(f)
            nref=int(ok.sum())
        parts.append(sub(f, truth[ok]>=0))
        ys.append(truth[ok][truth[ok]>=0])
    if len(parts)!=6:raise ValueError("Expected six training runs.")
    f=concat(parts);y=np.concatenate(ys)
    row=dict(subject=s,raw=f,y=y,first=parts[0],first_y=ys[0],ref=ref,nref=nref,
             aligned=align(f,ref))
    print("Prepared T",s,flush=True)
    return row

def source_ids(rows,target):
    ids=[r["subject"] for r in rows]
    if sorted(ids)!=list(range(1,10)) or target not in ids:
        raise ValueError("Expected nine distinct participants and one held-out target.")
    return [r["subject"] for r in rows if r["subject"]!=target]

def prob(f,m):
    return predict_hierarchy(f,m)[0]

def score_fold(cache,rows,target,individual):
    ids=source_ids(rows,target)
    source=[r for r in rows if r["subject"] in ids]
    local=next(r for r in rows if r["subject"]==target)
    labels=np.concatenate([r["y"] for r in source])
    pooled=fit_hierarchy(concat([r["raw"] for r in source]),labels)
    aligned_pool=fit_hierarchy(concat([r["aligned"] for r in source]),labels)
    personal=fit_hierarchy(local["first"],local["first_y"])
    aligned_personal=fit_hierarchy(align(local["first"],local["ref"]),local["first_y"])
    truth=[];predictions={k:[] for k in METHODS}
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{target:02d}E.mat","a"):
        ends,x,ok=full_grid(raw)
        y=stream_truth(ends,starts,y,bad)
        # All models receive identical valid labeled E windows. Labels select the
        # scoring subset only; no E features enter fitting, alignment, or model selection.
        mask=ok&(y>=0)
        f=descriptors(x,mask)
        a=align(f,local["ref"])
        p0=prob(f,pooled);p1=prob(f,personal)
        e0=np.mean([prob(f,individual[s][0]) for s in ids],axis=0)
        ap=prob(a,aligned_pool);al=prob(a,aligned_personal)
        ae=np.mean([prob(a,individual[s][1]) for s in ids],axis=0)
        w=PERSONAL_WEIGHT
        raw_one=(1-w)*p0+w*p1
        aligned_one=(1-w)*ap+w*al
        aligned_ensemble_one=(1-w)*ae+w*al
        conditions=(p0,raw_one,e0,.5*(p0+e0),ap,ae,aligned_one,aligned_ensemble_one,
                    .5*(raw_one+aligned_ensemble_one))
        truth.append(y[mask])
        for k,p in zip(METHODS,conditions):predictions[k].append(p.argmax(1))
    print("Scored held-out E",target,flush=True)
    return (np.concatenate(truth),{k:np.concatenate(v) for k,v in predictions.items()},
            len(labels),len(local["first_y"]),local["nref"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.1.0/metrics.json")
    p.add_argument("--preloaded",action="store_true")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if not a.preloaded:download_dataset(a.cache,"a")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    individual={}
    for r in rows:
        individual[r["subject"]]=(fit_hierarchy(r["raw"],r["y"]),
                                   fit_hierarchy(r["aligned"],r["y"]))
        print("Fitted individual source candidates",r["subject"],flush=True)
    with ThreadPoolExecutor(max_workers=min(2,a.workers)) as pool:
        scores=list(pool.map(lambda s:score_fold(a.cache,rows,s,individual),range(1,10)))
    ys=np.concatenate([r[0] for r in scores])
    who=np.concatenate([np.full(len(r[0]),s) for s,r in enumerate(scores,1)])
    d={"version":"1.1.0","dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "protocol":"Retrospective fixed leave-one-participant-out fitting. Eight source T sessions, target T first run for specified calibration only. No E fitting or alignment. E labels score only. Historical cohort, not an independent prospective trial.",
       "labels":LABELS,"participants":9,"source_participants_per_fold":8,
       "target_reference_runs":1,"target_labeled_runs_few_shot":1,
       "fixed_personal_weight":PERSONAL_WEIGHT,"fixed_combination_weight":.5,
       "total_target_reference_quality_valid_windows":sum(r[4] for r in scores),
       "total_target_first_run_labeled_windows":sum(r[3] for r in scores),
       "mean_source_labeled_windows":float(np.mean([r[2] for r in scores])),
       "methods":{k:metrics(ys,np.concatenate([r[1][k] for r in scores]),who,5) for k in METHODS}}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,m in d["methods"].items():print(k,round(100*m["mean_subject_balanced_accuracy"],4),flush=True)
if __name__=="__main__":main()
