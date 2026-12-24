"""Separate sensorimotor onset witness and causal fail-closed timing gate.
Witness estimates cued MI compatibility, NOT actual volitional onset.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import effector_rhythm as m, module_synchrony as s
from . import delayed_intent_data as dd

HOP=.25
LAG=4
MIN_REST=30
MIN_QUALITY=.50
THRESHOLDS=(.50,.60,.70,.80,.90,.98)
BANDS=((8,12),(16,24))
CENTERS=(5,6,7,8,9)
FLANKS=(0,1,2,3,4,10,11,12,13,14)

def interval(r,a,b):
    """Complete 1s windows entirely within [a,b); no overlap across partitions."""
    return m.subset(r,(r["tick"]*HOP>=a)&(r["tick"]*HOP+1<=b))

def baseline(rows):
    """Separate robust EO/EC power references; no task or test data."""
    stats=[]
    for r in rows:
        q=r["ok"]
        if q.sum()<MIN_REST or q.mean()<MIN_QUALITY:return None
        v=np.log(np.maximum(m.band_power(r["power"][q],BANDS),1e-8))
        med=np.median(v,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(v-med),axis=0),.25)
        stats.append((med,scale,np.median(r["power"][q],axis=0)))
    if not stats:return None
    return dict(center=np.stack([a[0] for a in stats]),scale=np.stack([a[1] for a in stats]),power=np.mean([a[2] for a in stats],axis=0))

def witness_features(r,base):
    """Only current/past EEG. Absolute suppression relative to both rest
    states, local central-vs-flank contrast, change from nonoverlapping
    1s-earlier window. Missing quality/ticks reset temporal evidence.
    """
    n=len(r["ok"]);out=np.full((n,24),np.nan)
    if base is None:return out
    q=r["ok"]&np.isfinite(r["power"]).all((1,2))
    v=np.full((n,2,15),np.nan)
    v[q]=np.log(np.maximum(m.band_power(r["power"][q],BANDS),1e-8))
    # Conservative suppression: must be distinguishable from either rest state.
    z=np.min((base["center"][None]-v[:,None])/base["scale"][None],axis=1)
    # Left and right hand regions, midline/feet confound, and spatial focality.
    groups=((5,6),(8,9),(7,))
    absz=np.stack([z[:,:,g].mean(2) for g in groups],axis=2)
    flank=z[:,:,FLANKS].mean(2)
    contrast=absz-flank[:,:,None]
    dlt=np.zeros_like(absz);dlt[LAG:]=absz[LAG:]-absz[:-LAG]
    locality=np.stack([absz[:,:,0]-absz[:,:,1],absz[:,:,1]-absz[:,:,0],absz[:,:,2]-(absz[:,:,0]+absz[:,:,1])/2],axis=2)
    good=q.copy()
    cont=np.r_[False,np.diff(r["tick"])==1]
    for k in range(1,LAG+1):good &= s.lag(q,k)&s.lag(cont,k-1)
    out[good]=np.clip(np.concatenate((absz,contrast,dlt,locality),axis=2).reshape(n,24)[good],-8,8)
    return out

class Witness:
    def __init__(self,rows,bases):
        x=[];y=[];w=[]
        for r in rows:
            z=witness_features(r,bases.get(r["person"]))
            q=np.isfinite(z).all(1)&(r["y"]>=0)
            for trial in np.unique(r["trial"][q]):
                hit=q&(r["trial"]==trial)
                if not hit.any():continue
                target=np.isin(r["y"][hit],(1,2))
                for c in (False,True):
                    idx=np.flatnonzero(hit)[target==c]
                    if len(idx):
                        # One effective sample per trial, limited uniform windows.
                        ix=idx[np.linspace(0,len(idx)-1,min(8,len(idx))).astype(int)]
                        x.extend(z[ix]);y.extend([int(c)]*len(ix));w.extend([(r["person"],int(c),1/len(ix))]*len(ix))
        if set(y)!={0,1}:raise ValueError("Witness classes unavailable")
        weight=np.array([v[2] for v in w])
        for p,c in sorted({(a,b) for a,b,_ in w}):
            hit=np.array([a==p and b==c for a,b,_ in w])
            # Use original mass, not repeated renormalization.
            weight[hit]=np.array([v[2] for v in w])[hit]/sum(v[2] for v in w if v[:2]==(p,c))
        weight*=len(weight)/weight.sum()
        self.scale=StandardScaler().fit(x,sample_weight=weight)
        self.est=LogisticRegression(C=.1,max_iter=500).fit(self.scale.transform(x),y,sample_weight=weight)
    def score(self,r,base):
        z=witness_features(r,base);q=np.isfinite(z).all(1);v=np.full(len(q),np.nan)
        if q.any():v[q]=self.est.predict_proba(self.scale.transform(z[q]))[:,1]
        return v

def confirm(r,threshold):
    v=r["witness"];q=r["ok"]&np.isfinite(v)&(v>=threshold)
    return q&s.lag(q,1)&np.r_[False,np.diff(r["tick"])==1]

def gated(r,config,witness_threshold,all_commands=False):
    """Synchronous commands unchanged by recovery-only gate. No asynchronous
    addition unless onset evidence has persisted, with no opposite overwrite.
    All-command ablation removes baseline outputs too; not the default."""
    if config is None:return np.zeros(len(r["ok"]),int)
    mt,dt,h=config
    base=s.synchronize(r,mt,dt,0)
    if h==0 and not all_commands:return base
    candidate=s.synchronize(r,mt,dt,h)
    keep=confirm(r,witness_threshold)
    # An already-confirmed synchronous command is never replaced.
    out=np.where(base>0,base,np.where(keep,candidate,0))
    return np.where(keep,out,0) if all_commands else out

def apply_witness_map(r,params):
    from scipy.special import expit,logit
    q=np.isfinite(r["witness"]);z=np.full(len(q),np.nan)
    a,b=params;z[q]=expit(a*logit(np.clip(r["witness"][q],1e-5,1-1e-5))+b)
    return dict(r,witness=z)
