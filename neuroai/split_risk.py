"""Lightweight split decoder: temporal motion, mean-spatial hand, separate risk.

Two existing trained heads are reused; no new feature encoder or jointly
trained classifier. Earlier chronological blocks calibrate the two scores and
class-specific recovery gates. A recovery never changes an accepted command
or overrides observed-signal quality. Scores are research evidence.
"""
import itertools
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from . import cross_day as cd
from . import spatial_conflict as sc
from . import personal_calibration as pc
from . import temporal_hard as th

GRID=tuple(itertools.product((-.08,0.,.08),(-.06,0.,.06),(.50,.60,.70,.80),("bottleneck","product")))
FIXED=(0.,0.,.60,"bottleneck")
EPS=1e-6

def split_scores(model,c):
    """No computation of unneeded classifier heads in split inference."""
    if not len(c):return np.empty((0,2))
    m=th.descriptors(c,model.filters,True);h=th.descriptors(c,model.filters,False)
    return np.column_stack([model.heads["temporal"][0].predict_proba(m)[:,1],
                            model.heads["mean"][1].predict_proba(h)[:,1]])

def fit_calibration(blocks,stage):
    """Monotone shrunk logit calibration, independently class-balanced."""
    xx=[];yy=[];ww=[]
    for s,y,mass in blocks:
        for k,w,label in th.stage_groups(stage):
            take=y==k
            if not take.any():raise ValueError("Missing calibration stratum")
            xx.append(logit(np.clip(s[take,stage],EPS,1-EPS)))
            yy.append(np.full(take.sum(),label));ww.append(np.full(take.sum(),mass*w/take.sum()))
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww)
    fit=LogisticRegression(C=.20,max_iter=1000,random_state=0).fit(x[:,None],y,sample_weight=w*len(w)/w.sum())
    slope=float(fit.coef_[0,0]);intercept=float(fit.intercept_[0])
    # A reversed calibration fit is unreliable; do not invert the ranking.
    if not np.isfinite(slope+intercept) or slope<=0:return None
    return np.array([.5+.5*np.clip(slope,.15,4.),.5*np.clip(intercept,-3.,3.)])

def calibrate(s,params):
    s=np.asarray(s,float);p=np.asarray(params,float)
    if s.ndim!=2 or s.shape[1]!=2 or p.shape!=(2,2) or not np.isfinite(s).all() or not np.isfinite(p).all() or (p[:,0]<=0).any() or ((s<0)|(s>1)).any():raise ValueError("Invalid calibrated scores")
    return expit(logit(np.clip(s,EPS,1-EPS))*p[:,0]+p[:,1])

def stage_blocks(donors,target,lo,hi):
    source=[th.block(z,lo,hi) for z in donors]
    source=[(c,y) for c,y in source if pc.support(y)]
    if len(source)<2:return []
    if target is None:return [(c,y,1/len(source)) for c,y in source]
    c,y=th.block(target,lo,hi)
    if not pc.support(y):return []
    return [(a,b,.5/len(source)) for a,b in source]+[(c,y,.5)]

def confidence(s,k):
    if k not in (1,2):raise ValueError("Invalid direction")
    return s[:,0], (1-s[:,1] if k==1 else s[:,1])

def evidence(m,h,kind):
    if kind=="bottleneck":return np.minimum(m,h)
    if kind=="product":return m*h
    raise ValueError("Unknown fusion")

def gates(profile,k,params,independent=True):
    """Select three class-specific floors on final earlier calibration.

    Idle false recoveries constrain motion; opposite-hand false recoveries
    constrain direction. Joint evidence constrains residual false recoveries.
    Each enabled class needs supported calibration strata and at least one
    correctly recovered calibration example. No observed negatives is not
    proof of population safety.
    """
    if profile is None or params is None:return None
    dm,dh,q,kind=params;cut=profile["thresholds"];z=profile["cal"];s=z["s"];y=z["y"];ok=z["ok"]
    if not pc.support(y[ok]):return None
    a=float(np.clip(cut[0]+dm,.55,.95));b=float(np.clip(cut[k]+dh,.55,.95))
    m,h=confidence(s,k);e=evidence(m,h,kind)
    base=ok&(z["base"]==-1);candidate=base&(m>=a)&(h>=b)
    if independent:
        idle=candidate&(y==0);opposite=candidate&(y==3-k)
        if idle.any():a=max(a,float(np.nextafter(m[idle].max(),np.inf)))
        if opposite.any():b=max(b,float(np.nextafter(h[opposite].max(),np.inf)))
    candidate=base&(m>=a)&(h>=b)
    neg=candidate&(y!=k)
    f=max(q,float(np.nextafter(e[neg].max(),np.inf))) if neg.any() else q
    if not (candidate&(y==k)&(e>=f)).any():return None
    return dict(motion=a,hand=b,joint=f,kind=kind)

def recover(r,params,independent=True):
    out=r["base"].copy();out[~r["ok"]]=-1
    if r["profile"] is None:return out
    if len(params)!=2:raise ValueError("One parameter tuple per hand")
    s=r["scores"]
    for k,p in enumerate(params,1):
        gate=gates(r["profile"],k,p,independent)
        if gate is None:continue
        m,h=confidence(s,k);e=evidence(m,h,gate["kind"])
        take=r["ok"]&(out==-1)&(m>=gate["motion"])&(h>=gate["hand"])&(e>=gate["joint"])
        out[take]=k
    return out

def select(records,independent=True):
    """Freeze each direction independently, requiring zero new wrong pairs."""
    params=[];eligible=[]
    for k in (1,2):
        accepted=[]
        for p in GRID:
            pair=[None,None];pair[k-1]=p
            d=sc.paired(records,[recover(r,pair,independent) for r in records])
            a=d[f"{k}->{k}"]["added"]
            neg=[d[f"{y}->{k}"] for y in (0,3-k)]
            if a>0 and all(v["people"]>0 and v["added"]==0 for v in neg):accepted.append((a,p))
        eligible.append(len(accepted));params.append(list(max(accepted)[1]) if accepted else None)
    d=sc.paired(records,[recover(r,params,independent) for r in records])
    if any(p is not None for p in params) and not sc.strict(d):raise ValueError("Non-strict combined recovery")
    return dict(params=params,eligible=eligible,development=d if any(p is not None for p in params) else None)

class Learner:
    def __init__(self,old,donors,target=None):
        self.old=old;self.profile=None
        if old.model is None:return
        mid=stage_blocks(donors,target,60,80)
        if not mid:return
        blocks=[(split_scores(old.model,c),y,m) for c,y,m in mid]
        p=[fit_calibration(blocks,k) for k in (0,1)]
        if any(v is None for v in p):return
        p=np.stack(p)
        final=stage_blocks(donors,None,80,100) if target is None else [(*th.block(target,80,100),1.)]
        if not final:return
        c=np.concatenate([v[0] for v in final]);y=np.concatenate([v[1] for v in final])
        if not pc.support(y):return
        s=calibrate(split_scores(old.model,c),p)
        b=cd.predict(cd.scores(old.base_heads,sc.tangent(c)))
        cut=pc.thresholds(s,y)
        if cut is not None:self.profile=dict(calibration=p,thresholds=cut,cal=dict(s=s,y=y,ok=np.ones(len(y),bool),base=b))

    def evaluate(self,z,ref,base,profile=True):
        ok=z["ok"];raw=np.column_stack([np.zeros(len(ok)),np.full(len(ok),.5)])
        pr=self.profile if profile else None
        if self.old.model is not None and ok.any():raw[ok]=split_scores(self.old.model,sc.aligned_cov(z,ref))
        s=raw.copy()
        if pr is not None:s[ok]=calibrate(raw[ok],pr["calibration"])
        return dict(person=z["p"],y=z["y"],ok=ok,base=base,raw=raw,scores=s,profile=pr)
