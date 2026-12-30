"""Historical SenseFOG checkpoint: strict temporal and physical support.
Same-session self-selected-stop vs annotated walking-end proxy, not actual
normal termination. Reuses previously evaluated participants; exploratory.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .stop_deconfounding import FIT,HELD,NEW,features,weights
from .gait_motion_validation import concatenate,map_nuisance,contrast,rank
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def support_mask(anchors,physical,scale,caliper,gap=10.):
    """Both bracketing negatives must be close separately, not merely average."""
    g=scale.transform(physical).reshape(len(anchors),3,-1)
    dist=np.sqrt(np.mean((g[:,1:]-g[:,:1])**2,axis=2))
    dt=np.abs(anchors[:,1:]-anchors[:,:1])
    chronological=(anchors[:,1]<anchors[:,0])&(anchors[:,0]<anchors[:,2])
    return chronological&np.all(dt<=gap,axis=1)&np.all(dist<=caliper,axis=1),dist,dt

def audit(root):
    d={s:dict(np.load(root/f"{s}-bracket.npz",allow_pickle=False)) for s in FIT+HELD+NEW}
    x,y=concatenate(d,list(FIT));scale=StandardScaler().fit(x["motion_emg"][y==0])
    ds=[]
    for s in FIT:
        v,_=concatenate(d,[s]);_,dist,_=support_mask(d[s]["anchors"],v["motion_emg"],scale,float("inf"))
        ds.extend(dist.ravel())
    caliper=float(np.median(ds))
    # Cross-fit historical residuals, only physical inputs; no explicit time.
    residual=[]
    for s in FIT:
        v,_=concatenate(d,[s]);m=map_nuisance(d,[a for a in FIT if a!=s],"central","motion_emg")
        residual.append(v["central"]-m.predict(v["motion_emg"]))
    x["physical_residual"]=np.concatenate(residual)
    map_final=map_nuisance(d,list(FIT),"central","motion_emg")
    w=np.concatenate([weights(d[s]["anchors"]).ravel() for s in FIT])
    models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1000)).fit(x[k],y,logisticregression__sample_weight=w)
            for k in ("central","physical_residual","time","imu","emg")}
    out={}
    for s in HELD+NEW:
        v,_=concatenate(d,[s]);a=d[s]["anchors"];v["physical_residual"]=v["central"]-map_final.predict(v["motion_emg"])
        keep,dist,dt=support_mask(a,v["motion_emg"],scale,caliper);ww=weights(a)
        out[s]={"sets":len(a),"strict_sets":int(keep.sum()),"time_only_close":int(np.all(dt<=10,axis=1).sum()),
            "physical_only_close":int(np.all(dist<=caliper,axis=1).sum()),
            "rank":{k:rank(contrast(m.decision_function(v[k]),ww).ravel()[keep]) if keep.any() else None for k,m in models.items()}}
    return {"version":"10.0.0","scope":"historical SenseFOG self-selected stops vs walking-end proxies; no verified normal ending, no new source subjects, not admission",
            "historical_fit":list(FIT),"physical_caliper":caliper,"gap_seconds":10.,"held":out,
            "sets":sum(z["sets"] for z in out.values()),"strict_sets":sum(z["strict_sets"] for z in out.values()),
            "neural_admission":False,"operational_admission":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--features",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=audit(a.features);a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["sets"],r["strict_sets"],flush=True)
