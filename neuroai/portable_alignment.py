"""v2.8 offline three-channel cross-device covariances and chronological alignment.

The target prefix is unlabeled, never scored, and never refits classifiers.
Reference means are log-Euclidean, not affine-invariant Frechet means.
"""
import numpy as np
from .transfer_risk import THRESHOLDS,upper_binomial
from .command_data import RATE,WINDOW,THREE

BANDS=((4,8),(8,13),(13,20),(20,30))
PREFIX_SECONDS=60
MIN_PREFIX=30
ALPHA=.05/2  # two protected true classes for one preselected audit policy
BUDGET=.10
BASE_THRESHOLD=.70
GRID=(*THRESHOLDS,.99)

def _sym(a):
    return (a+np.swapaxes(a,-1,-2))*.5

def spd_map(c,fn,positive=True):
    c=np.asarray(c,float)
    if c.ndim<2 or c.shape[-2:]!=(3,3) or not np.isfinite(c).all():raise ValueError("Expected finite 3x3 matrices.")
    val,v=np.linalg.eigh(_sym(c))
    if positive:val=np.maximum(val,1e-12)
    return _sym((v*fn(val)[...,None,:])@np.swapaxes(v,-1,-2))

def covariances(w):
    """Band-limited real cross-spectral covariance, SPD shrinkage and
    shared trace normalization across all bands (retain relative band power).
    Expects microvolts in explicit C3,Cz,C4 order."""
    w=np.asarray(w,dtype=float)
    if w.ndim!=3 or w.shape[1:]!=(3,WINDOW) or not np.isfinite(w).all():raise ValueError("Need finite 3-channel 1.5s windows.")
    w=(w-w.mean(-1,keepdims=True))*np.hanning(WINDOW)
    f=np.fft.rfftfreq(WINDOW,1/RATE);z=np.fft.rfft(w,axis=-1)
    out=[]
    for lo,hi in BANDS:
        q=z[..., (f>=lo)&(f<hi)]
        c=np.real(q@np.swapaxes(q.conj(),-1,-2))
        scale=np.maximum(np.trace(c,axis1=-2,axis2=-1),1e-12)/3
        c=.9*c+.1*scale[:,None,None]*np.eye(3)
        out.append(c)
    x=np.stack(out,axis=1)
    return x/np.maximum(np.trace(x,axis1=-2,axis2=-1).sum(1),1e-12)[:,None,None,None]

def reference(prefix):
    """Only completed windows in a fixed, earlier, unlabeled prefix."""
    c=np.asarray(prefix)
    if c.ndim!=4 or c.shape[1:]!=(len(BANDS),3,3) or len(c)<MIN_PREFIX:raise ValueError("Insufficient prefix support.")
    g=spd_map(spd_map(c,np.log).mean(0),np.exp,positive=False)
    return spd_map(g,lambda x:x**(-.5))

def features(c,ref=None):
    c=np.asarray(c,float)
    if c.ndim!=4 or c.shape[1:]!=(len(BANDS),3,3):raise ValueError("Unexpected covariance shape.")
    if ref is not None:
        ref=np.asarray(ref,float)
        if ref.shape!=(len(BANDS),3,3):raise ValueError("Invalid reference.")
        c=ref@c@ref
    z=spd_map(c,np.log)
    ii,jj=np.triu_indices(3);weights=np.where(ii==jj,1.,np.sqrt(2))
    return (z[...,ii,jj]*weights).reshape(len(z),len(BANDS)*6).astype(np.float32)

def prefix_masks(ends,rate,first):
    """Never score windows intersecting the 60s prefix; no future access."""
    ends=np.asarray(ends)
    prefix=ends<=PREFIX_SECONDS*rate if first else np.zeros(len(ends),bool)
    scored=ends-int(1.5*rate)>=PREFIX_SECONDS*rate if first else np.ones(len(ends),bool)
    return prefix,scored

def right_mask(scores,q):
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]!=2 or not np.isfinite(scores).all():raise ValueError("Bad scores.")
    return (scores[:,1]>scores[:,0])&(scores[:,1]>=q)

def evaluate(records,name,q):
    """Only labeled scored windows. Each person contributes one any-error
    indicator for each true negative class; unknowns reported separately."""
    truth=np.concatenate([r["truth"] for r in records])
    hit=np.concatenate([right_mask(r[name],q) for r in records])
    known=truth>=0;classes={}
    for c in (0,1,2,3,4):
        take=truth==c
        people=sorted({r["person"] for r in records if (r["truth"]==c).any()})
        anyhit=sum(any(((r["truth"]==c)&right_mask(r[name],q)).any() for r in records if r["person"]==s) for s in people)
        classes[str(c)]=dict(windows=int(take.sum()),right_outputs=int((take&hit).sum()),people=len(people),people_with_right_output=int(anyhit))
    return dict(threshold=q,by_true=classes,correct_right=classes["2"]["right_outputs"],true_right=classes["2"]["windows"],
                false_right=sum(v["right_outputs"] for c,v in classes.items() if c!="2"),labeled=int(known.sum()),unknown_right=int((~known&hit).sum()))

def paired(records,q):
    """Compare aligned to raw .70. Never infer individual-independent
    windows. Report newly added and removed outcomes by true class/person."""
    out={}
    for c in (0,1,2,3,4):
        a=b=0;people=[]
        for s in sorted({r["person"] for r in records}):
            has=False;added=removed=0
            for r in records:
                if r["person"]!=s:continue
                mask=r["truth"]==c;has|=bool(mask.any())
                base=right_mask(r["raw"],BASE_THRESHOLD);new=right_mask(r["aligned"],q)
                added+=int((mask&new&~base).sum());removed+=int((mask&base&~new).sum())
            if has:people.append((added,removed))
            a+=added;b+=removed
        out[str(c)]=dict(added=a,removed=b,people=len(people),people_new_error=sum(x>0 for x,_ in people),
                         people_net_increase=sum(x>y for x,y in people))
    return out

def select(dev):
    """Freeze one threshold using previously scored development cohort.
    No extra observed negative window counts per true class, positive net right gain."""
    candidates=[]
    for q in GRID:
        z=paired(dev,q);right=z["2"]["added"]-z["2"]["removed"]
        if right>0 and all(v["added"]<=v["removed"] for c,v in z.items() if c!="2"):
            candidates.append((right,q,z))
    if not candidates:return dict(selected=None,development=None)
    _,q,z=max(candidates,key=lambda a:(a[0],a[1]))
    return dict(selected=q,development=z)

def audit(records,frozen):
    """Audit previously frozen candidate. Require no negative increase per
    person/class, positive correct gain, then a simultaneous conservative
    upper bound on people experiencing any newly false right. Missing
    negative support fails closed. This is not a safety certificate."""
    q=frozen["selected"]
    if q is None:return dict(empirical=False,statistical=False,audit=None,bounds=None)
    z=paired(records,q)
    emp=z["2"]["added"]>z["2"]["removed"] and all(v["added"]<=v["removed"] and not v["people_net_increase"] for c,v in z.items() if c!="2")
    bounds={}
    for c in ("0","1"):
        v=z[c];bounds[c]=dict(n=v["people"],events=v["people_new_error"],upper=upper_binomial(v["people_new_error"],v["people"],ALPHA))
    ok=emp and all(v["n"]>0 and v["upper"]<=BUDGET for v in bounds.values())
    return dict(empirical=bool(emp),statistical=bool(ok),audit=z,bounds=bounds)
