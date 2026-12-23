"""Research-only causal rest novelty and persistence guards.

No command transport. Profiles fit earlier annotated rest only; score/novelty
thresholds estimated on disjoint earlier rest. Every guarded frame is a subset
of the same-frame shared evidence, never synthesized from prior frames.
"""
from dataclasses import dataclass
import numpy as np
from . import cross_day as cd
from . import fewshot_personal as f
from . import domain_open as prior

METHODS=("shared","persist2","persist3","score","novelty","score_persist2","joint_persist2")
MIN_FIT=15
Q_SCORE=.95
Q_NOVELTY=.90
MOTION=.70
HAND=.65
TARGET=.50

def slice_record(z,mask):
    return {k:(v[mask] if isinstance(v,np.ndarray) and v.ndim and v.shape[0]==len(mask) else v) for k,v in z.items()}
def reference(records):
    # Each earlier profile record is non-overlapping 3s units, never future data.
    c=[z["c"][z["ok"]].reshape(-1,4,9,9) for z in records]
    pre=np.concatenate(c) if c else np.empty((0,4,9,9))
    valid=len(pre)>=30
    return (cd.reference(pre) if valid else np.broadcast_to(np.eye(9),(4,9,9)).copy()),valid
def adapted(z,ref,ref_ok):
    return dict(z,ref=ref,ref_ok=bool(ref_ok),p=z.get("person",""),day=1,trial=z["trial"])

def features(c,ref):
    """Interpretable log relative band power, central spatial laterality,
    and window changes; no fit to audit subjects' later signals."""
    if not len(c):return np.empty((0,32))
    a=cd.sym(ref@c@ref)
    diag=np.maximum(np.diagonal(a,axis1=-2,axis2=-1),1e-12)
    band=np.log(diag.sum(-1)/np.maximum(diag.sum((-1,-2))[...,None],1e-12))
    lat=np.stack([np.log(diag[...,l])-np.log(diag[...,r]) for l,r in ((0,1),(2,3),(4,6),(7,8))],axis=-1)
    lat=lat.reshape(len(c),2,16)
    # 4 mean band powers, 4 changes, 16 lateralization means, 8 mu/beta changes
    z=np.concatenate([band.mean(1),np.abs(band[:,1]-band[:,0]),lat.mean(1),np.abs(lat[:,1]-lat[:,0])[:,4:12]],axis=1)
    if not np.isfinite(z).all():raise ValueError("Invalid rest feature")
    return z

@dataclass(frozen=True)
class RestCloud:
    center:np.ndarray
    scale:np.ndarray
    radius:float
    threshold:float
    n_fit:int
    n_cal:int
    def ratio(self,x):
        return np.sqrt(np.mean(((x-self.center)/self.scale)**2,axis=1))/self.radius

def cloud(xfit,xcal,score):
    if len(xfit)<MIN_FIT or len(xcal)<MIN_FIT:return None
    if not np.isfinite(xfit).all() or not np.isfinite(xcal).all() or not np.isfinite(score).all():raise ValueError("Invalid rest calibration")
    center=np.median(xfit,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(xfit-center),axis=0),.10)
    distances=np.sqrt(np.mean(((xcal-center)/scale)**2,axis=1))
    radius=max(float(np.quantile(distances,Q_NOVELTY)),.25)
    threshold=max(MOTION,float(np.quantile(score,Q_SCORE)))
    return RestCloud(center,scale,radius,threshold,len(xfit),len(xcal))

class RestProfile:
    def __init__(self,source,fit,cal,ref,ref_ok):
        self.ref=ref;self.ref_ok=bool(ref_ok);self.clouds={}
        if not self.ref_ok:return
        if set(fit)!=set(cal):raise ValueError("Profile state mismatch")
        for state in sorted(fit):
            a,b=fit[state],cal[state]
            u=a["ok"];v=b["ok"]
            if not (np.all(a["y"]==0) and np.all(b["y"]==0)):raise ValueError("Profile requires earlier rest")
            sc=source.score(adapted(b,ref,ref_ok))[v,0]
            cl=cloud(features(a["c"][u],ref),features(b["c"][v],ref),sc)
            if cl is not None:self.clouds[state]=cl
        # A combined dual-state profile must have both valid clouds.
        self.ready=bool(len(self.clouds)==len(fit) and len(fit)>0)
    def score(self,z,s):
        n=len(s);ok=z["ok"]&self.ref_ok
        if not getattr(self,"ready",False):return np.zeros(n,bool),np.zeros(n,bool),np.full(n,np.nan)
        ratio=np.full(n,np.nan)
        if ok.any():
            x=features(z["c"][ok],self.ref)
            ratio[ok]=np.min(np.stack([cl.ratio(x) for cl in self.clouds.values()]),axis=0)
        threshold=max(cl.threshold for cl in self.clouds.values())
        return ok&(s[:,0]>=threshold),ok&(ratio>1.),ratio
    def detail(self):
        return dict(ready=getattr(self,"ready",False),states={k:dict(n_fit=v.n_fit,n_cal=v.n_cal,threshold=v.threshold,radius=v.radius) for k,v in self.clouds.items()})

def persist(raw,k):
    """Consecutive equal nonzero evidence only; gaps and conflicts reset.
    No look-ahead: output at current sample only, never backfill prior frames."""
    if k<1:raise ValueError("Invalid history")
    raw=np.asarray(raw,int)
    if raw.ndim!=1 or not np.isin(raw,(-1,1,2,3)).all():raise ValueError("Invalid evidence code")
    out=np.full(len(raw),-1,int);prev=-1;n=0
    for i,v in enumerate(raw):
        if v<0:prev=-1;n=0;continue
        n=n+1 if v==prev else 1;prev=v
        if n>=k:out[i]=v
    return out

def episode_starts(p):
    p=np.asarray(p,int)
    if not len(p):return np.empty(0,bool)
    return (p>0)&np.r_[True,p[1:]!=p[:-1]]

def guard(base,score_ok,novel_ok):
    """Same-frame subset guarantee. Profile guards fail closed without evidence."""
    base=np.asarray(base,int)
    a=np.where(score_ok,base,-1);b=np.where(novel_ok,base,-1)
    return {"shared":base.copy(),"persist2":persist(base,2),"persist3":persist(base,3),
            "score":a,"novelty":b,"score_persist2":persist(a,2),
            "joint_persist2":persist(np.where(score_ok&novel_ok,base,-1),2)}
def commands(source,z,ref,ref_ok,profile=None):
    sc=source.score(adapted(z,ref,ref_ok));ok=z["ok"]&bool(ref_ok)
    motion=np.where(ok&(sc[:,0]>=MOTION),3,-1)
    hand=prior.direct(sc,ok,MOTION,HAND,TARGET)
    if profile is None:a=b=np.zeros(len(ok),bool);ratio=np.full(len(ok),np.nan)
    else:a,b,ratio=profile.score(z,sc)
    return dict(motion=guard(motion,a,b),hand=guard(hand,a,b),scores=sc,novelty=ratio)
