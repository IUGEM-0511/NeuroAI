"""Independent pre-execution evidence probes. Offline only; no actuation."""
import numpy as np
from .intent_stage import Probe,binary

def central(a):
    """Only central Mu/Beta and slow within-window contrast (no EMG/EOG)."""
    a=np.asarray(a)
    if a.shape[-2:]!=(9,7):raise ValueError("expected native feature shape")
    z=a[...,:3,1:4]
    return np.concatenate((z.reshape(*z.shape[:-2],9),z[...,0,:]-z[...,2,:],
                           z[...,1,:]-(z[...,0,:]+z[...,2,:])/2,
                           a[...,:3,5],(a[...,0,5]-a[...,2,5])[...,None]),axis=-1)

def peripheral(a):
    a=np.asarray(a)
    return np.concatenate((a[...,3:7,1:4].reshape(*a.shape[:-2],12),a[...,3:7,5]),axis=-1)

def artifact(a):
    """High-frequency scalp and physical EOG proxies, never candidate inputs."""
    a=np.asarray(a)
    return np.concatenate((a[...,:7,4],a[...,:7,6],a[...,7:9,:].reshape(*a.shape[:-2],14)),axis=-1)

def evaluate(tr,te,y,v,p,q):
    model=Probe().fit(tr,y,p)
    return binary(v,model.score(te,1),q),model

def matched_permutation(tr,te,y,v,p,q,pair,n=64):
    rng=np.random.default_rng(830)
    if n<1:raise ValueError("permutation count")
    pair=np.asarray(pair)
    groups=[np.flatnonzero(pair==k) for k in np.unique(pair)]
    if any(len(g)!=2 or set(y[g])!={0,1} for g in groups):raise ValueError("pair labels")
    scores=[]
    for _ in range(n):
        z=y.copy()
        for g in groups:
            if rng.integers(2):z[g]=z[g[::-1]]
        scores.append(binary(v,Probe().fit(tr,z,p).score(te,1),q)["auc"])
    return dict(n=n,median=float(np.median(scores)),q95=float(np.quantile(scores,.95)),max=float(np.max(scores)))

def gate(central_auc,controls,physical_emg,identical_stimulus,voluntary_veto):
    reasons=[]
    if central_auc is None or any(z is None for z in controls):reasons.append("insufficient evidence")
    elif central_auc<=max(.5,*controls):reasons.append("does not exceed negative controls")
    if not physical_emg:reasons.append("no physical EMG onset verification")
    if not identical_stimulus:reasons.append("different target tones / block order")
    if not voluntary_veto:reasons.append("no independent voluntary execute/cancel labels")
    return dict(admitted=not reasons,reasons=reasons,operational_promotion=False)
