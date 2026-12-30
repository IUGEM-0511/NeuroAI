"""Frozen historical-to-new participant EEG/EMG expectation audit.

Tatz et al. STOP/IGNORE is externally cued; it cannot label voluntary
cancellation or normal movement termination. No timing variables are supplied
to the neural models or to the nuisance maps. Matching uses outcome only for
retrospective evaluation. Source preprocessing is not proven causal.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from .stop_ignore_validation import extract,stack,IDS

FITTING=IDS
NEW=(109,110,111,112,113,114)

def common_cohort(rows):
    """Same trial cohort at 100 and 175 ms; excludes earlier responses.
    Trial index is used only for selection and timing probe."""
    ids={int(z["time"][1]) for _,z in rows["175"]}
    return {str(ms):[r for r in rows[str(ms)] if int(r[1]["time"][1]) in ids] for ms in (100,175)}

def exact_pairs(y,time,emg,scale):
    """Same side, 10ms stop-signal delay bin, 50-trial block; no replacement.
    EMG distance only ranks candidates inside the exact metadata strata.
    Time information is a selection control, never a prediction feature."""
    if len(y)!=len(time) or len(y)!=len(emg):raise ValueError("rows mismatch")
    strata=np.column_stack((np.rint(time[:,0]/5).astype(int),time[:,3].astype(int),((time[:,1]-1)//50).astype(int)))
    g=scale.transform(emg);left=[];right=[];cost=[]
    for s in np.unique(strata,axis=0):
        ix=np.flatnonzero(np.all(strata==s,axis=1));a=ix[y[ix]==1];b=ix[y[ix]==0]
        if not len(a) or not len(b):continue
        d=np.sqrt(np.mean((g[a,None,:]-g[None,b,:])**2,axis=2))
        i,j=linear_sum_assignment(d)
        left.extend(a[i]);right.extend(b[j]);cost.extend(d[i,j])
    return np.array(left,int),np.array(right,int),np.array(cost,float)

def fit_nuisance(x,y):
    """Fit negative-only physiological predictors; omit task timing.
    precentral adjustment is a sensitivity control; not causal deconfounding."""
    n=x["emg"];np0=np.column_stack((n,x["precentral"]))
    return (make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(n[y==0],x["central"][y==0]),
            make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(np0[y==0],x["central"][y==0]))

def enrich(x,m):
    x=dict(x)
    x["emg_residual"]=x["central"]-m[0].predict(x["emg"])
    x["anticipation_residual"]=x["central"]-m[1].predict(np.column_stack((x["emg"],x["precentral"])))
    return x

def rank(s,l,r):
    if not len(l):return None
    delta=s[l]-s[r]
    return float(np.mean((delta>1e-12)+.5*(np.abs(delta)<=1e-12)))

def evaluate(fit,held,ms,negative):
    y,x=stack([r for p in fit.values() for r in p[str(ms)]],negative)
    # Cross-fit nuisance residuals for fitting participants, not in-sample.
    train_res={k:[] for k in ("emg_residual","anticipation_residual")}
    for i,p in fit.items():
        yy,z=stack(p[str(ms)],negative)
        yt,xt=stack([r for j,q in fit.items() if j!=i for r in q[str(ms)]],negative)
        zz=enrich(z,fit_nuisance(xt,yt))
        for k in train_res:train_res[k].append(zz[k])
    x.update({k:np.concatenate(a) for k,a in train_res.items()})
    m=fit_nuisance(x,y)
    models={k:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=1000,class_weight="balanced")).fit(a,y) for k,a in x.items()}
    # Nuisance matching scale and caliper frozen on historical participants.
    scale=StandardScaler().fit(x["emg"][y==0]);dist=[]
    for p in fit.values():
        yy,z=stack(p[str(ms)],negative)
        _,_,d=exact_pairs(yy,z["time"],z["emg"],scale);dist.extend(d)
    cutoff=float(np.median(dist)) if dist else -1
    per={}
    for i,p in held.items():
        yy,z=stack(p[str(ms)],negative)
        if len(set(yy))<2:continue
        v=enrich(z,m)
        # Perturb all metadata; neural residuals unchanged.
        changed=dict(z,time=z["time"]+1e9)
        assert np.array_equal(v["anticipation_residual"],enrich(changed,m)["anticipation_residual"])
        l,r,d=exact_pairs(yy,z["time"],z["emg"],scale);keep=d<=cutoff
        score={k:model.decision_function(v[k]) for k,model in models.items()}
        per[str(i)]={"n":len(yy),"positive":int(yy.sum()),"exact_pairs":len(d),"emg_close_pairs":int(keep.sum()),
            "auc":{k:float(roc_auc_score(yy,s)) for k,s in score.items()},
            "matched_rank":{k:rank(s,l,r) for k,s in score.items()},
            "close_rank":{k:rank(s,l[keep],r[keep]) for k,s in score.items()}}
    macro={}
    for metric in ("auc","matched_rank","close_rank"):
        macro[metric]={}
        for k in models:
            vs=[a[metric][k] for a in per.values() if a[metric][k] is not None]
            macro[metric][k]=float(np.mean(vs)) if vs else None
    return {"train":len(y),"historical_calibration_pairs":len(dist),"caliper":cutoff,"held":per,"macro":macro}

def run(historical,new):
    a=json.loads((historical/"manifest.json").read_text());b=json.loads((new/"manifest.json").read_text())
    fit={};held={};inventory={}
    for i,root,manifest,target in [(i,historical,a,fit) for i in FITTING]+[(i,new,b,held) for i in NEW]:
        rows,c=extract(root,i,manifest);target[i]=common_cohort(rows);inventory[str(i)]=c;print(i,c,flush=True)
    return {"version":"10.0.0","source":"Tatz et al. OSF b72mp Experiment 2; 6 historical and 6 new complete participants",
        "fit":FITTING,"held":NEW,"inventory":inventory,
        "results":{str(ms):{neg:evaluate(fit,held,ms,neg) for neg in ("failed_stop","ignore")} for ms in (100,175)},
        "limits":"Externally cued outcomes, different STOP/IGNORE colors, same-STOP success/failure not autonomous, no kinematic record; same 175ms eligible cohort; no neural authorization",
        "operational_admission":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--historical",type=Path,required=True);p.add_argument("--new",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();r=run(a.historical,a.new)
    a.output.write_text(json.dumps(r,indent=2)+"\n")
