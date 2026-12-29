"""v9.8 reanalysis of v9.7 SenseFOG private matched features.

Whole-participant cross-fitting and training-only motion/EMG proximity cutoff.
Reused historical held participants, including prior new subject, exploratory.
No new gait recordings; walking annotation boundary not verified normal stop.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from .stop_deconfounding import FIT,HELD,NEW,features,weights

def outcome(z):
    n,k=z["anchors"].shape
    return np.tile([1]+[0]*(k-1),n)

def concatenate(data,ids):
    x={k:np.concatenate([features(data[s])[k] for s in ids]) for k in features(data[ids[0]])}
    x["motion_emg"]=np.column_stack([x["imu"],x["emg"]])
    return x,np.concatenate([outcome(data[s]) for s in ids])

def map_nuisance(data,ids,key,field):
    x,y=concatenate(data,ids)
    return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x[field][y==0],x[key][y==0])

def contrast(v,w):
    v=v.reshape(w.shape[0],w.shape[1],-1)
    return v[:,0]-np.sum(v[:,1:]*w[:,1:,None],axis=1)

def rank(a):
    a=np.asarray(a)
    return float(np.mean((a>1e-9)+.5*(np.abs(a)<=1e-9)))

def evaluate(root):
    d={s:dict(np.load(root/f"{s}-bracket.npz",allow_pickle=False)) for s in FIT+HELD+NEW}
    # Freeze original split; new subject from 9.7 is now a reused sensitivity.
    v,y=concatenate(d,list(FIT));w=np.concatenate([weights(d[s]["anchors"]).ravel() for s in FIT])
    keys=("central","central_delta");nuis=("motion_emg","nuisance")
    final={}
    for k in keys:
        for n in nuis:
            name=k+"_"+n+"_crossfit"
            # A fitting subject's residual is created by a model never fitted
            # on any of that subject's windows.
            oof=[]
            for s in FIT:
                x,_=concatenate(d,[s]);m=map_nuisance(d,[a for a in FIT if a!=s],k,n)
                oof.append(x[k]-m.predict(x[n]))
            v[name]=np.concatenate(oof);final[name]=(k,n,map_nuisance(d,list(FIT),k,n))
    models={name:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1000)).fit(x,y,logisticregression__sample_weight=w) for name,x in v.items()}
    scaler=StandardScaler().fit(v["motion_emg"][y==0])
    def distance(s):
        x,_=concatenate(d,[s]);a=contrast(scaler.transform(x["motion_emg"]),weights(d[s]["anchors"]))
        return np.sqrt(np.mean(a*a,axis=1))
    cutoff=float(np.median(np.concatenate([distance(s) for s in FIT])))
    rows={}
    for s in HELD+NEW:
        x,_=concatenate(d,[s]);ww=weights(d[s]["anchors"]);dd=distance(s)
        for name,(k,n,m) in final.items():x[name]=x[k]-m.predict(x[n])
        close=dd<=cutoff
        rows[s]={"sets":len(dd),"close_sets":int(close.sum()),"mean_distance":float(dd.mean()),"models":{}}
        for name,m in models.items():
            q=contrast(m.decision_function(x[name]),ww).ravel()
            rows[s]["models"][name]={"rank":rank(q),"close_rank":rank(q[close]) if close.any() else None}
    macro={}
    for metric in ("rank","close_rank"):
        macro[metric]={}
        for name in models:
            values=[a["models"][name][metric] for a in rows.values() if a["models"][name][metric] is not None]
            macro[metric][name]=float(np.mean(values)) if values else None
    return {"version":"9.8.0","scope":"exploratory reanalysis of already assessed SenseFOG participants; no causal or authority inference",
        "fit_sets":sum(len(d[s]["anchors"]) for s in FIT),"cutoff":cutoff,"per_subject":rows,"macro":macro}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--features",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();r=evaluate(a.features);a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["macro"],flush=True)
