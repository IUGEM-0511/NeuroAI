"""Offline v8.4 probes: readiness-like slope, Mu/Beta, negative controls.

A predicted execution is not permission to execute. This module is not
connected to the command path and cannot change the existing fallback.
"""
import numpy as np
from .intent_stage import Probe,binary

def rhythms(a):
    a=np.asarray(a);z=a[...,:3,:3]
    return np.concatenate((z.reshape(*z.shape[:-2],9),z[...,0,:]-z[...,2,:],
                           z[...,1,:]-(z[...,0,:]+z[...,2,:])/2),axis=-1)

def slow(a,means):
    a=np.asarray(a);z=a[...,:3,means]
    d=z[...,1:]-z[...,:1]
    return np.concatenate((d.reshape(*d.shape[:-2],-1),d[...,0,:]-d[...,2,:],
                           d[...,1,:]-(d[...,0,:]+d[...,2,:])/2),axis=-1)

def combined(a,means):
    return np.concatenate((rhythms(a),slow(a,means)),axis=-1)

def nuisance(a,means,peripheral):
    z=a[...,peripheral,:3];m=a[...,peripheral,means]
    return np.concatenate((z.reshape(*z.shape[:-2],-1),(m[...,1:]-m[...,:1]).reshape(*m.shape[:-2],-1)),axis=-1)

def artifacts(a):
    return np.concatenate((a[...,3],a[...,-1]),axis=-1)

def evaluate(a,b,y,v,p,q):
    """Predeclared minimums: >= 3 balanced pairs per evaluated participant."""
    p,q,y,v=map(np.asarray,(p,q,y,v))
    if set(p)&set(q):raise ValueError("participant leakage")
    adequate=lambda labels,ids:[i for i in np.unique(ids) if min(((ids==i)&(labels==0)).sum(),((ids==i)&(labels==1)).sum())>=3]
    if len(adequate(y,p))<2 or len(adequate(v,q))<2:
        return dict(auc=None,people=0,reason="insufficient balanced participants"),None
    h=Probe().fit(a,y,p);s=h.score(b,1)
    return binary(v,s,q),s

def permutation(a,b,y,v,p,q,pairs,n=64):
    pairs=np.asarray(pairs);y=np.asarray(y);rng=np.random.default_rng(840)
    groups=[np.flatnonzero(pairs==i) for i in np.unique(pairs)]
    if any(len(g)!=2 or set(y[g])!={0,1} or len(set(np.asarray(p)[g]))!=1 for g in groups):raise ValueError("pair labels")
    if n<1:raise ValueError("permutation count")
    scores=[]
    for _ in range(n):
        yy=y.copy()
        for g in groups:
            if rng.integers(2):yy[g]=yy[g[::-1]]
        m,_=evaluate(a,b,yy,v,p,q)
        if m["auc"] is None:return dict(n=0,q95=None,median=None)
        scores.append(m["auc"])
    return dict(n=n,q95=float(np.quantile(scores,.95)),median=float(np.median(scores)))

def gate(candidate,controls,*,same_stimulus,physical_emg,voluntary_labels,independent_date):
    reasons=[]
    if candidate is None or any(x is None for x in controls):reasons.append("insufficient independent evidence")
    elif candidate<=max(.5,*controls):reasons.append("candidate does not exceed negative controls")
    if not same_stimulus:reasons.append("no identical randomized stimulus comparison")
    if not physical_emg:reasons.append("no physical EMG guard")
    if not voluntary_labels:reasons.append("no voluntary execute/cancel labels")
    if not independent_date:reasons.append("no independent date risk validation")
    # Research admission can never be device authorization.
    return dict(admitted=not reasons,reasons=reasons,operational_promotion=False)
