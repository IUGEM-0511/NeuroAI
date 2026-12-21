"""v1.4 fixed held-user evaluation: adaptive experts, band attention, selective classification."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,LABELS,quality
from .command_model import concat,sub,fit_hierarchy,geometric_features
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .transfer_model import fit_alignment,align
from .transfer_benchmark import source_ids
from .sample_efficient import aligned_vectors
from .robust_transfer import (fit_adaptive,fit_transformer,temperature_scale,selective,
                              selective_metrics,calibration_metrics,CANDIDATES,THRESHOLDS,EPOCHS)
from .hybrid_benchmark import rest_raw
from .adaptive_benchmark import fetch_rest_set

REST_SUBJECTS=tuple(range(50,60))

def prepare(cache,s):
    parts=[];ys=[];zs=[]
    for _,raw,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(raw);f=descriptors(x,ok);truth=stream_truth(ends,starts,y,bad)[ok]
        mask=truth>=0
        if not parts:
            ref=fit_alignment(f);nref=int(ok.sum())
            trials=(np.searchsorted(starts,ends[ok]-1,side="right")-1)[mask]
        af=sub(align(f,ref),mask)
        parts.append(af);ys.append(truth[mask]);zs.append(geometric_features(af,np.eye(17)).astype(np.float32))
    if len(parts)!=6:raise ValueError("Expected six T runs.")
    print("Prepared T",s,flush=True)
    return dict(subject=s,full=concat(parts),y=np.concatenate(ys),z=np.concatenate(zs),
                first=parts[0],first_y=ys[0],first_z=zs[0],trials=trials,ref=ref,nref=nref)

def clean_or_stress(x,condition,rng):
    if condition=="clean":return x
    # Deterministic synthetic additive noise only; no claim that it reproduces emotion.
    if condition=="noise_10uv":return (x+rng.normal(0,10,x.shape)).astype(np.float32)
    raise ValueError("Unexpected condition.")

def fold(cache,rows,target,individual):
    ids=source_ids(rows,target);src=[r for r in rows if r["subject"] in ids]
    local=next(r for r in rows if r["subject"]==target)
    sx=np.concatenate([r["z"] for r in src]);sy=np.concatenate([r["y"] for r in src])
    net=fit_transformer(sx,sy)
    model=fit_adaptive([individual[s] for s in ids],sx,sy,local["first"],local["first_z"],
                       local["first_y"],local["trials"],net)
    print("Fit & selected from T trial folds",target,flush=True)
    yy=[];methods={k:[] for k in CANDIDATES+("selected",)};rawp=[];calp=[]
    stress_y=[];stress_p=[];stress_total=0
    rng=np.random.default_rng(1400+target)
    for _,raw,starts,labels,bad in runs(Path(cache)/"bnci2a"/f"A{target:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad);mask=ok&(truth>=0)
        y=truth[mask];f=descriptors(x,mask);af=align(f,local["ref"]);z=aligned_vectors(f,local["ref"])
        pp=model.all_scores(af,z);yy.append(y)
        pp["selected"]=pp[model.selected];rawp.append(pp["selected"]);calp.append(temperature_scale(pp["selected"],model.temperature))
        for k,q in pp.items():methods[k].append(q.argmax(1))
        tx=clean_or_stress(x[mask],"noise_10uv",rng);valid=quality(tx);stress_total+=len(tx)
        if valid.any():
            sf=descriptors(tx,valid);sp=model.all_scores(align(sf,local["ref"]),aligned_vectors(sf,local["ref"]))
            stress_y.append(y[valid]);stress_p.append(temperature_scale(sp[model.selected],model.temperature))
    print("Scored clean and perturbed E",target,flush=True)
    return {"y":np.concatenate(yy),"pred":{k:np.concatenate(v) for k,v in methods.items()},
            "p":np.concatenate(calp),"raw":np.concatenate(rawp),"threshold":model.threshold,
            "temperature":model.temperature,"selection":model.selected,
            "sy":np.concatenate(stress_y),"sp":np.concatenate(stress_p),"stress_total":stress_total,
            "model":model,"ref":local["ref"]}

def aggregated_selective(ys,ps,thresholds):
    # Permit distinct per-fold selected thresholds by reconstructing the decisions.
    y=np.concatenate(ys);p=np.concatenate(ps)
    pred=np.concatenate([selective(q,t)[0] for q,t in zip(ps,thresholds)])
    ok=pred>=0;correct=(pred==y)&ok
    cov=[];acc=[]
    for k in range(5):
        m=y==k;n=(m&ok).sum()
        cov.append(float(n/m.sum()) if m.any() else None)
        acc.append(float((correct&m).sum()/n) if n else None)
    return {"n":len(y),"accepted":int(ok.sum()),"coverage":float(ok.mean()),
            "accepted_accuracy":float(correct.sum()/ok.sum()) if ok.any() else None,
            "correct_fraction_all":float(correct.mean()),
            "accepted_macro_class_accuracy":float(np.mean(acc)) if all(v is not None for v in acc) else None,
            "class_coverage":cov,
            "mean_participant_coverage":float(np.mean([(selective(q,t)[1]).mean() for q,t in zip(ps,thresholds)]))}

def rest_stress(paths,folds):
    total={}
    for path in paths:
        x,ok,_=rest_raw(path);f=descriptors(x,ok)
        state="eyes_open" if path.name.endswith("R01.edf") else "eyes_closed"
        r=total.setdefault(state,{"recordings":0,"model_windows":0,"quality_valid":0,"accepted":0,"forced_active":0,"accepted_active":0})
        r["recordings"]+=1
        for fold in folds:
            model=fold["model"];ref=fold["ref"];p=model.all_scores(align(f,ref),aligned_vectors(f,ref))
            p=temperature_scale(p[model.selected],model.temperature);pred,accepted=selective(p,model.threshold)
            r["model_windows"]+=len(ok);r["quality_valid"]+=int(ok.sum());r["accepted"]+=int(accepted.sum())
            r["forced_active"]+=int((p.argmax(1)>0).sum());r["accepted_active"]+=int((pred>0).sum())
    for r in total.values():
        r["accepted_active_fraction_all"]=r["accepted_active"]/r["model_windows"]
        r["forced_active_fraction_all"]=r["forced_active"]/r["model_windows"]
    return total

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.4.0/metrics.json");p.add_argument("--preloaded",action="store_true")
    p.add_argument("--threads",type=int,default=3);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if not a.preloaded:download_dataset(a.cache,"a")
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    individual={r["subject"]:fit_hierarchy(r["full"],r["y"]) for r in rows}
    folds=[fold(a.cache,rows,s,individual) for s in range(1,10)]
    yy=np.concatenate([r["y"] for r in folds]);gg=np.concatenate([np.full(len(r["y"]),s) for s,r in enumerate(folds,1)])
    ps=[r["p"] for r in folds];ys=[r["y"] for r in folds];ts=[r["threshold"] for r in folds]
    methods={k:metrics(yy,np.concatenate([r["pred"][k] for r in folds]),gg,5) for k in CANDIDATES+("selected",)}
    selected=aggregated_selective(ys,ps,ts)
    clean_curve={str(t):selective_metrics(yy,np.concatenate(ps),t) for t in (0.,.3,.4,.5,.6,.7,.8)}
    stress_y=[r["sy"] for r in folds];stress_p=[r["sp"] for r in folds]
    stress=aggregated_selective(stress_y,stress_p,ts)
    stress["pre_quality_windows"]=sum(r["stress_total"] for r in folds)
    sg=np.concatenate([np.full(len(r["sy"]),i) for i,r in enumerate(folds,1)])
    stress["forced_classification"]=metrics(np.concatenate(stress_y),np.concatenate(stress_p).argmax(1),sg,5)
    d={"version":"1.4.0","dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "protocol":"Historical nine held-user-out T/E folds. Source experts/Transformer trained on eight other T sessions; target first T task run for reference and labels. Candidate choice, temperature and threshold from two trial-grouped out-of-fold target calibration passes, then full first-run refit. E scoring only; post-refit confidence approximate, not guaranteed calibration.",
       "labels":LABELS,"participants":9,"target_reference_windows_total":sum(r["nref"] for r in rows),
       "target_labeled_windows_total":sum(len(r["first_y"]) for r in rows),
       "transformer_epochs":EPOCHS,"methods":methods,"selected_counts":dict(Counter(r["selection"] for r in folds)),
       "threshold_counts":dict(Counter(str(t) for t in ts)),"mean_temperature":float(np.mean([r["temperature"] for r in folds])),
       "calibration_before":calibration_metrics(yy,np.concatenate([r["raw"] for r in folds])),
       "calibration_after":calibration_metrics(yy,np.concatenate(ps)),
       "selected_threshold":selected,"fixed_threshold_curve":clean_curve,
       "synthetic_noise_10uv":stress}
    print("Clean methods",[(k,round(100*v["mean_subject_balanced_accuracy"],4)) for k,v in methods.items()],flush=True)
    print("Selected rejection",selected,flush=True)
    paths=[Path(a.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in REST_SUBJECTS for r in (1,2)]
    if not a.preloaded:paths=fetch_rest_set(a.cache,REST_SUBJECTS)
    d["external_rest_stress"]=rest_stress(paths,folds)
    print("External rest",d["external_rest_stress"],flush=True)
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True);write(dest,d)
if __name__=="__main__":main()
