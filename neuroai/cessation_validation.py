"""Retrospective physiological motor cessation audit of Fischer 2017.

Not a voluntary-cancellation dataset. The source contains separate SSMT and
CTMT tasks, and preprocessed recordings. Physical quiescence is estimated
from synchronized EMG, goniometer and pressure, with future information used
ONLY for retrospective labels/QC. No source data or individual features saved.
"""
import argparse,json,zipfile
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from scipy.optimize import linear_sum_assignment
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score
from .termination_validation import verify,valid_trials,duplicate_timing,planned_terminal,EEG,SHA,matched_pairs

def physical_bins(w,t,lo=-1.5,hi=1.5):
    fs=w["sampleRate"]
    if fs!=1000:raise ValueError("source rate")
    a=round((t+lo)*fs);b=round((t+hi)*fs)
    if a<0 or b>len(w["FDI"]):return None
    z=np.stack([w[k][a:b] for k in ("FDI","Goni","Pres")],axis=-1)
    if not np.isfinite(z).all() or len(z)%25:return None
    z=z.reshape(-1,25,3)
    m=np.sqrt(np.mean((z[:,:,0]-np.mean(z[:,:,0],axis=1,keepdims=True))**2,axis=1))
    means=np.mean(z[:,:,1:],axis=1)
    v=np.abs(np.diff(means,axis=0,prepend=means[:1]))
    return np.column_stack((m,v)),lo+np.arange(len(z))*.025

def estimate(w,t):
    """Same fixed event-local QC for both labels; future quiet used as target.
    Estimate at last sustained movement-to-rest boundary after final tap.
    An endpoint is NOT a decision time; 25-ms grid, not calibrated biomechanics.
    """
    r=physical_bins(w,t)
    if r is None:return None
    z,times=r
    active=z[(times>=-1.25)&(times<.075)]
    quiet=z[(times>=1.0)&(times<1.5)]
    rest=np.quantile(quiet,.90,axis=0);moving=np.quantile(active,.90,axis=0)
    ratio=moving/(rest+1e-12)
    if ratio[0]<1.10 or max(ratio[1:])<1.30:return None
    threshold=rest+.20*np.maximum(moving-rest,0)
    low=np.all(z<=threshold,axis=1)
    # Sustained joint quiet at least 200 ms, after demonstrable prior motion;
    # exclude reactivation until 1 s. No event time used in feature regression.
    for j in np.flatnonzero((times>=0)&(times<=.8)):
        if np.sum(low[j:j+8])>=6 and (~low[max(0,j-12):j]).any() and np.mean(low[j:100])>=.80:
            return float(t+times[j]),float(times[j])
    return None

def window(w,t,lo,hi,channels):
    a=round((t+lo)*1000);b=round((t+hi)*1000)
    if a<0 or b>len(w[channels[0]]):return None
    x=np.column_stack([w[k][a:b] for k in channels])
    return x if len(x)>=100 and np.isfinite(x).all() else None

def neural(x):
    f,p=periodogram(x,fs=1000,axis=0,detrend="linear",window="hann")
    band=[np.log(np.mean(p[(f>=lo)&(f<hi)],axis=0)+1e-12) for lo,hi in ((8,14),(14,30),(30,60))]
    erp=np.stack([np.mean(a,axis=0) for a in np.array_split(x,3)])
    return np.vstack([erp,np.stack(band)])

def nuisance(x):
    m=x[:,0]-np.mean(x[:,0]);dv=np.diff(x[:,1:],axis=0)
    return np.log1p(np.r_[np.sqrt(np.mean(m*m)),np.sqrt(np.mean(dv*dv,axis=0)),np.std(x[:,1:],axis=0)])

def features(w,t,cue,tap):
    chans=EEG+("FDI","Goni","Pres")
    ref=window(w,t,-.65,-.35,chans);pre=window(w,t,-.35,-.05,chans);post=window(w,t,.05,.35,chans)
    if any(a is None for a in (ref,pre,post)):return None
    a,b,c=[neural(x[:,:5]) for x in (ref,pre,post)]
    n0,n1,n2=[nuisance(x[:,5:]) for x in (ref,pre,post)]
    return {"central":(b[:,:3]-a[:,:3]).ravel(),"precentral":a[:,:3].ravel(),
        "posterior":(b[:,4]-a[:,4]).ravel(),"frontal":(b[:,3]-a[:,3]).ravel(),
        "postcentral":(c[:,:3]-a[:,:3]).ravel(),
        "motion":np.r_[n0,n1,n1-n0],"postmotion":np.r_[n0,n2,n2-n0],
        "time":np.array([t-cue,t,t-tap])}

def load_rows(path):
    verify(path);people={};inventory={}
    with zipfile.ZipFile(path) as z:
        for i in range(1,10):
            d=loadmat(BytesIO(z.read(f"data/{i:02d}_SN.mat")),simplify_cells=True)
            inventory[str(i)]={};s=d["SSMT"];e=s["evt"]
            if not all(k in s["wvData"] for k in EEG):continue
            rows=[]
            for label,key in ((1,"SSMT"),(0,"CTMT")):
                if key not in d:continue
                v=d[key];ev=v["evt"];w=v["wvData"]
                if not all(k in w for k in EEG):continue
                if key=="CTMT" and duplicate_timing(e["stopSig_times"],ev["stopSig_times"]):
                    inventory[str(i)]["overlap_excluded"]=True;continue
                candidates=0;offset=[];before=0;accepted=0;noquiet=0
                for j in np.flatnonzero(valid_trials(ev)):
                    cue=float(ev["stopSig_times"][j])
                    if label:
                        if ev["succes_Stop"][j]!=1:continue
                        tap=float(ev["lastRegular_tap_time"][j])
                    else:
                        x=planned_terminal(ev,j)
                        if x is None:continue
                        tap=x[0]
                    candidates+=1
                    tt=np.asarray(ev["taps_times"])
                    if np.any((tt>tap+.01)&(tt<tap+1.5)):continue
                    p=estimate(w,tap)
                    if p is None:noquiet+=1;continue
                    t,off=p
                    x=features(w,t,cue,tap)
                    if x is None:continue
                    offset.append(off);before+=int(t<cue);accepted+=1
                    rows.append((label,x))
                inventory[str(i)][key]={"candidates":candidates,"accepted":accepted,"failed_quiescence":noquiet,
                    "before_cue":before,"offset_median_ms":float(np.median(offset)*1000) if offset else None}
            people[i]=rows
            print(i,inventory[str(i)],flush=True)
    return people,inventory

def stack(rows):
    y=np.array([t for t,_ in rows]);x={k:np.stack([z[k] for _,z in rows]) for k in rows[0][1]}
    return y,x

def residualize(train,test,y):
    """Physical nuisance ONLY. No cue phase, time, trial index or block ID.
    Perturbation test checks timing arrays never affect residuals.
    """
    n="motion";k="central"
    m=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(train[n][y==0],train[k][y==0])
    return train[k]-m.predict(train[n]),test[k]-m.predict(test[n])

def compare(people):
    people={i:r for i,r in people.items() if len(set(y for y,_ in r))==2}
    results={}
    for i,rows in people.items():
        train=[r for j,rr in people.items() if j!=i for r in rr]
        if not train:continue
        y,x=stack(train);yy,z=stack(rows)
        x["central_residual"],z["central_residual"]=residualize(x,z,y)
        # Temporal metadata isolated to probe and matching audit, never a
        # classifier input for neural evidence or nuisance residualization.
        clone=dict(z,time=z["time"]+999999)
        assert np.array_equal(z["central_residual"],residualize(x,clone,y)[1])
        models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,class_weight="balanced",max_iter=1000)).fit(a,y) for k,a in x.items()}
        scores={k:m.decision_function(z[k]) for k,m in models.items()}
        def match(kset):
            a=np.column_stack([x[k] for k in kset]);b=np.column_stack([z[k] for k in kset])
            scale=StandardScaler().fit(a[y==0]);_,_,d=matched_pairs(y,scale.transform(a))
            cutoff=float(np.median(d))
            l,r,dist=matched_pairs(yy,scale.transform(b));keep=dist<=cutoff
            rank={}
            for k,s in scores.items():
                delta=s[l[keep]]-s[r[keep]]
                rank[k]=float(np.mean((delta>1e-12)+.5*(np.abs(delta)<=1e-12))) if len(delta) else None
            return {"pairs":int(keep.sum()),"potential_pairs":len(dist),"cutoff":cutoff,"rank":rank}
        results[str(i)]={"n":len(yy),"positive":int(yy.sum()),"train":len(y),
            "auc":{k:float(roc_auc_score(yy,s)) for k,s in scores.items()},
            "motion_match":match(("motion",)),"motion_time_match":match(("motion","time"))}
    return {"held":results,"macro_auc":{k:float(np.mean([a["auc"][k] for a in results.values()]))
        for k in next(iter(results.values()))["auc"]} if results else {},
        "neural_admission":False,"why":"different task blocks, cue timing and retrospective labels; no autonomous stop labels"}

def run(path):
    p,inventory=load_rows(path)
    return {"version":"9.9.0","source":"Fischer 2017 private non-commercial research","sha256":SHA,
            "inventory":inventory,"results":compare(p),"operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=run(a.archive);a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["results"]["macro_auc"],flush=True)
