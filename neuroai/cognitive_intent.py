"""Offline v4.2 motion-evidence gate; never emits an actuator command.

Common central EEG channels C3/Cz/C4, physically present (no imputation).
Independent 1.5 s and 3 s heads; earlier half is never counted as new evidence.
All fits use historical subjects, with disjoint calibration and audit people.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import cross_day as cd

CHANNELS=("C3","Cz","C4")
IDX=tuple(cd.CHANNELS.index(x) for x in CHANNELS)
BANDS=cd.BANDS
HOP=.5
def central(c):
    """Recover the 3-channel regularization from the prior 9-channel matrix."""
    c=np.asarray(c,float)
    if c.shape[-2:]!=(9,9):raise ValueError("Expected nine-channel covariance")
    # v3.9: .85*raw + .15*trace(raw)/9 * I, then total normalization.
    raw=(c-.15*np.trace(c,axis1=-2,axis2=-1)[...,None,None]/9*np.eye(9))/.85
    a=raw[...,IDX,:][...,IDX]
    s=np.maximum(np.trace(a,axis1=-2,axis2=-1)/3,1e-12)
    a=.85*a+.15*s[...,None,None]*np.eye(3)
    return a/np.maximum(np.trace(a,axis1=-2,axis2=-1).sum(-1)[...,None,None,None],1e-12)
def cov(w):
    w=np.asarray(w,float)
    if w.ndim!=3 or w.shape[1:]!=(3,375) or not np.isfinite(w).all():raise ValueError("Invalid central window")
    z=np.fft.rfft((w-w.mean(-1,keepdims=True))*np.hanning(375),axis=-1)
    f=np.fft.rfftfreq(375,1/250)
    a=[]
    for lo,hi in BANDS:
        q=z[...,(f>=lo)&(f<hi)]
        v=np.real(q@q.conj().swapaxes(-1,-2))
        s=np.maximum(np.trace(v,axis1=-2,axis2=-1)/3,1e-12)
        a.append(.85*v+.15*s[:,None,None]*np.eye(3))
    a=np.stack(a,1)
    return a/np.maximum(np.trace(a,axis1=-2,axis2=-1).sum(1),1e-12)[:,None,None,None]
def feat(c):
    """Power ratios, lateralization and signed cross-channel correlations."""
    c=np.asarray(c,float)
    if c.shape[-3:]!=(4,3,3) or not np.isfinite(c).all():raise ValueError("Bad covariance")
    d=np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12)
    ld=np.log(d)
    p=np.log(np.maximum(d.sum(-1),1e-12))
    lat=ld[...,0]-ld[...,2]
    ii,jj=np.triu_indices(3,1)
    corr=(c[...,ii,jj]/np.sqrt(d[...,ii]*d[...,jj])).reshape(*d.shape[:-2],12)
    return np.concatenate([ld.reshape(*d.shape[:-2],12),p,lat,corr],axis=-1)
def window_features(c):
    c=np.asarray(c,float)
    if c.ndim!=5 or c.shape[1:]!=(2,4,3,3):raise ValueError("Expected two half windows")
    f=feat(c)
    return f[:,1],np.concatenate([f.mean(1),f[:,1]-f[:,0]],axis=1)
def short_features(c):
    return feat(c)

class Head:
    def __init__(self,x,y,groups):
        x=np.asarray(x,float);y=np.asarray(y,int);groups=np.asarray(groups)
        if len(x)!=len(y) or len(y)!=len(groups) or set(y)!={0,1} or len(np.unique(groups))<2:raise ValueError("Insufficient grouped fit data")
        weights=np.zeros(len(y))
        for label in (0,1):
            g=np.unique(groups[y==label])
            for k in g:
                q=(groups==k)&(y==label);weights[q]=.5/(len(g)*q.sum())
        weights*=len(y)
        self.scaler=StandardScaler().fit(x,sample_weight=weights)
        self.model=LogisticRegression(C=.2,max_iter=600,random_state=42).fit(self.scaler.transform(x),y,sample_weight=weights)
    def score(self,x):
        x=np.asarray(x,float)
        return self.model.predict_proba(self.scaler.transform(x))[:,1] if len(x) else np.empty(0)

@dataclass(frozen=True)
class Threshold:
    short:float
    long:float
    fast:float
    def __post_init__(self):
        if not 0<=self.short<=self.fast<=1.01 or not 0<=self.long<=1.01:raise ValueError("Threshold order")

def fuse(short,long,ok,end,t):
    """Outputs only research motion evidence, never hand direction.

    A fast route needs two consecutive high short scores and moderate current
    3 s corroboration; the ordinary route needs both heads above threshold.
    A rejected frame, time gap or nonfinite score resets the fast route.
    """
    short,long,ok,end=map(np.asarray,(short,long,ok,end))
    if not (short.ndim==1 and short.shape==long.shape==ok.shape==end.shape):raise ValueError("Bad evidence shape")
    if not np.isfinite(end).all() or np.any(np.diff(end)<=0):raise ValueError("Bad time axis")
    valid=ok.astype(bool)&np.isfinite(short)&np.isfinite(long)&(short>=0)&(short<=1)&(long>=0)&(long<=1)
    cur=valid&(short>=t.fast)
    prev=np.zeros(len(cur),bool)
    if len(cur)>1:prev[1:]=cur[:-1]&np.isclose(np.diff(end),HOP,atol=1e-6)
    ordinary=valid&(short>=t.short)&(long>=t.long)
    fast=cur&prev&(long>=max(.0,t.long-.12))
    return ordinary|fast,ordinary,fast&~ordinary

def episode_count(active,end,mask=None):
    """Mask defines scored exposure; gaps cannot merge episodes."""
    active=np.asarray(active,bool);end=np.asarray(end,float)
    if len(active)!=len(end):raise ValueError("Wrong time shape")
    if mask is not None:active=active&np.asarray(mask,bool)
    if not len(active):return 0
    return int(np.sum(active&np.r_[True,(~active[:-1])|(~np.isclose(np.diff(end),HOP,atol=1e-6))]))

def heads_score(heads,c,ok):
    ok=np.asarray(ok,bool)
    a=np.full(len(ok),np.nan);b=a.copy()
    if ok.any():
        x,z=window_features(c[ok]);a[ok]=heads[0].score(x);b[ok]=heads[1].score(z)
    return a,b
