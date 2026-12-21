"""v1.0 research regression and fixed leave-one-person-out calibration experiment."""
import argparse,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .command_data import download_dataset,runs,training_windows,quality,stream_truth
from .command_model import concat,fit_hierarchy,predict_hierarchy,sub
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .adaptive_benchmark import full_components,summary,trial_counts,fetch_rest_set
from .adaptive_model import run_adaptive
from .hybrid_model import mix_intent
from .hybrid_stream import load_hybrid_profile
from .hybrid_benchmark import pred_arrays,rest_raw

# Fixed exploratory blend, specified before scoring E.
FEW_SHOT_WEIGHT=.5


def training_data(cache,s):
    path=Path(cache)/"bnci2a"/f"A{s:02d}T.mat";parts=[];ys=[]
    for _,raw,starts,y,bad in runs(path,"a"):
        x,truth=training_windows(raw,starts,y,bad);ok=quality(x)
        parts.append(descriptors(x,ok));ys.append(truth[ok])
    if len(parts)!=6:raise ValueError("Expected six task runs.")
    print("Prepared labeled T windows",s,flush=True)
    return s,concat(parts),np.concatenate(ys),parts[0],ys[0]


def fit_fold(rows,target):
    """Target excluded entirely from pooled fitting. Only its first T run fits local blend."""
    source=[row for row in rows if row[0]!=target]
    if len(source)!=8:raise ValueError("Require eight source participants.")
    local=next(row for row in rows if row[0]==target)
    ft=concat([row[1] for row in source]);yt=np.concatenate([row[2] for row in source])
    pooled=fit_hierarchy(ft,yt);few=fit_hierarchy(local[3],local[4])
    print("Leave-one-person-out fold trained",target,flush=True)
    return pooled,few,len(yt),len(local[4])


def score_person(cache,s,profile,transfer):
    classical,net,info=profile;m,iw,cw,oldpolicy=classical
    pooled,few,*_=transfer
    out=[];truths=[];zero=[];one=[];cal=[]
    for _,raw,starts,labels,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);y=stream_truth(ends,starts,labels,bad);f=descriptors(x,ok)
        r,b,cl,pi,pred=pred_arrays(x,ok,f,m,net,iw,cw,info)
        # v1 default retains v0.8 command intent/gate, hybrid scores for display.
        cmd,cand=run_adaptive(r,b,cl,ok,oldpolicy)
        exp,expcand=run_adaptive(r,b,pi,ok,info["policy"])
        out.append((y,ok,pred,cmd,cand,pred,exp,expcand,
                    trial_counts(ends,y,cmd,starts),trial_counts(ends,y,exp,starts)))
        mask=(y>=0)&ok;fvalid=sub(f,y[ok]>=0)
        p0,_,_=predict_hierarchy(fvalid,pooled);p1,_,_=predict_hierarchy(fvalid,few)
        truths.append(y[mask]);zero.append(p0.argmax(1))
        one.append(((1-FEW_SHOT_WEIGHT)*p0+FEW_SHOT_WEIGHT*p1).argmax(1));cal.append(pred[mask])
    print("Paired E replay and transfer fold",s,flush=True)
    return s,out,tuple(np.concatenate(item) for item in (truths,zero,one,cal))


def rest_one(path,profiles):
    x,ok,mins=rest_raw(path);f=descriptors(x,ok)
    default=experimental=0
    for s,(classical,net,info) in profiles.items():
        m,iw,cw,oldpolicy=classical
        r,b,t,c=full_components(f,ok,m);cl=iw*t+(1-iw)*c
        # Command weight is zero in v0.9; skip irrelevant neural display work.
        if info["command_neural_weight"]>0:
            from .hybrid_model import neural_probs
            nn=np.zeros_like(cl);nn[ok]=neural_probs(net,x[ok])
            pi=mix_intent(cl,nn,info["command_neural_weight"])
        else:pi=cl
        a,_=run_adaptive(r,b,cl,ok,oldpolicy)
        z,_=run_adaptive(r,b,pi,ok,info["policy"])
        default+=int((a>0).sum());experimental+=int((z>0).sum())
    return ("eyes_open" if path.name.endswith("R01.edf") else "eyes_closed",
        {"recordings":1,"windows":len(ok)*9,"valid":int(ok.sum())*9,"model_minutes":mins*9,
         "v09_events":experimental,"v10_events":default})


def score_rest(paths,profiles,workers):
    totals={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j,(state,r) in enumerate(pool.map(lambda p:rest_one(p,profiles),paths)):
            z=totals.setdefault(state,{k:0 for k in r})
            for k,v in r.items():z[k]+=v
            if (j+1)%10==0:print("Rest evaluated",j+1,"/",len(paths),flush=True)
    for r in totals.values():
        for v in ("v09","v10"):r[v+"_events_per_model_minute"]=r[v+"_events"]/r["model_minutes"]
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.0.0");p.add_argument("--classical",default="reports/v0.8.0/local_profiles.json")
    p.add_argument("--hybrid",default="reports/v0.9.0");p.add_argument("--preloaded",action="store_true")
    p.add_argument("--fresh-rest",action="store_true");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if not a.preloaded:download_dataset(a.cache,"a")
    profiles={s:load_hybrid_profile(a.classical,a.hybrid,s) for s in range(1,10)}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(lambda s:training_data(a.cache,s),range(1,10)))
    # Two concurrent fits bound peak memory.
    with ThreadPoolExecutor(max_workers=min(2,a.workers)) as pool:
        folds=dict(zip(range(1,10),pool.map(lambda s:fit_fold(rows,s),range(1,10))))
    del rows
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        scored=list(pool.map(lambda s:score_person(a.cache,s,profiles[s],folds[s]),range(1,10)))
    paired=[(s,r) for s,r,_ in scored]
    e={"v09":summary(paired,True),"v10":summary(paired)}
    ys=np.concatenate([r[0] for _,_,r in scored]);who=np.concatenate([np.full(len(r[0]),s) for s,_,r in scored])
    transfer={name:metrics(ys,np.concatenate([r[ix] for _,_,r in scored]),who,5)
              for ix,name in ((1,"zero_target_calibration"),(2,"one_target_T_run"),(3,"full_T_hybrid_reference"))}
    transfer.update({"source_participants_per_fold":8,"target_calibration_runs":1,
                     "mean_source_labeled_windows":float(np.mean([f[2] for f in folds.values()])),
                     "total_target_first_run_labeled_windows":sum(f[3] for f in folds.values()),
                     "fixed_personal_blend":FEW_SHOT_WEIGHT})
    print("Paired E aggregate",json.dumps(e),flush=True)
    print("Transfer aggregate",json.dumps(transfer),flush=True)
    cohorts={"matched_60_109":range(60,110)}
    if a.fresh_rest:cohorts["new_50_59"]=range(50,60)
    rest={}
    for name,subjects in cohorts.items():
        paths=[Path(a.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in subjects for r in (1,2)]
        if not a.preloaded:paths=fetch_rest_set(a.cache,subjects)
        if not all(p.exists() for p in paths):raise RuntimeError("Incomplete predeclared resting cohort.")
        rest[name]=score_rest(paths,profiles,a.workers)
    d={"version":"1.0.0","protocol":"Frozen v0.9 hybrid display scores with v0.8 conservative command policy by default, compared with v0.9 experimental policy using matched historical E. Exploratory leave-one-person-out pooled T fit excludes the target; fixed first-T-run personal blend. E labels score only. Earlier development used this historical dataset, not blind subjects.",
       "bnci2a":e,"transfer":transfer,"rest":rest}
    write(out/"metrics.json",d);print(json.dumps(d,indent=2),flush=True)
if __name__=="__main__":main()
