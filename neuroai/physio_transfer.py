"""Source-only learning with chronological unlabeled affine-invariant alignment.

Covariances are trace-normalized in the verified caches. Electrode features are
relative spectral powers, not absolute ERD amplitudes or neural source estimates.
"""
import numpy as np
from . import cross_day as cd
from . import decoupled as dc
from . import domain_open as prior

N_ADAPT=10
MIN_SEGMENTS=6
SHRINK=.5
MODES=("prefix_control","riemann_prefix","riemann_adapt","physiology","fusion_prefix","fusion_adapt")
CLASSES={0:"no_cue_or_rest",1:"left",2:"right",3:"foot",4:"both_hands",5:"left_hand_right_foot",6:"right_hand_left_foot"}
PAIRS=tuple((cd.CHANNELS.index(a),cd.CHANNELS.index(b)) for a,b in (("C3","C4"),("C1","C2"),("FC3","FC4"),("CP3","CP4")))
CENTRAL=tuple(cd.CHANNELS.index(a) for a in ("C3","Cz","C4","C1","C2"))
MID=cd.CHANNELS.index("Cz")

def split_trials(trial, n=N_ADAPT):
    """Never select using y or quality; an invalid early trial cannot extend budget."""
    t=np.asarray(trial)
    if t.ndim!=1 or n<0 or not np.isfinite(t).all():raise ValueError("Bad trial IDs")
    u=np.unique(t)[:n]
    early=np.isin(t,u)
    return early,~early

def affine_mean(c,max_iter=20,tol=1e-7):
    """Batch AIRM Karcher mean, initialized with log-Euclidean mean."""
    c=np.asarray(c,float)
    if c.ndim!=4 or c.shape[1:]!=(len(cd.BANDS),cd.N,cd.N) or not len(c) or not np.isfinite(c).all():
        raise ValueError("Bad covariance samples")
    if np.any(np.linalg.eigvalsh(cd.sym(c))<=0):raise ValueError("Non-SPD sample")
    m=cd.spd(cd.spd(c,np.log).mean(0),np.exp,False)
    for _ in range(max_iter):
        root=cd.spd(m,np.sqrt);inv=cd.spd(m,lambda v:v**-.5)
        delta=cd.spd(inv@c@inv,np.log).mean(0)
        if np.linalg.norm(delta)<tol:break
        m=cd.sym(root@cd.spd(delta,np.exp,False)@root)
    return m

def prefix_alignment(c,ref,early,ok):
    """Unitless prefix + partial geodesic shift; use only budgeted past segments."""
    take=early&ok
    if take.sum()<MIN_SEGMENTS:return ref.copy(),False
    a=ref@c[take]@ref
    mean=affine_mean(a.reshape(-1,*a.shape[2:]))
    # G^(-alpha/2) maps the early mean toward identity; alpha fixed in advance.
    return cd.spd(mean,lambda v:v**(-SHRINK/2))@ref,True

def summaries(x, hand=False):
    mean=x.mean(1)
    if hand:return mean
    delta=x[:,1]-x[:,0]
    return np.column_stack([mean,delta,np.abs(delta)])

def geometry(c,w):
    z=cd.sym(w@c@np.swapaxes(w,-1,-2))
    # Restrict to mu and beta; symmetrize the motion representation only.
    t=cd.spd(z[:, :,1:],np.log)
    s=dc.symmetric(t)
    ii,jj=np.triu_indices(cd.N);mul=np.where(ii==jj,1.,np.sqrt(2))
    a=(s[...,ii,jj]*mul).reshape(len(c),2,-1)
    b=(t[...,ii,jj]*mul).reshape(len(c),2,-1)
    return summaries(a),summaries(b,True)

def physiology(c,ref):
    """Anatomically fixed sensorimotor rhythms; no channel-mixing transformation.

    Prefix diagonal relative power ratios use normalized covariance, hence proxy
    mu/beta suppression, hemispheric balance and midline contrast, not absolute ERD.
    """
    base=cd.spd(ref,lambda v:v**-2)
    band=np.maximum(np.diagonal(c[:,:,1:],axis1=-2,axis2=-1),1e-12)
    bd=np.maximum(np.diagonal(base[1:],axis1=-2,axis2=-1),1e-12)
    r=np.log(band/bd)
    sym=(r+r[...,dc.MIRROR])*.5
    central=sym[...,CENTRAL].reshape(len(c),2,-1)
    side=np.stack([r[...,l]-r[...,rr] for l,rr in PAIRS],axis=-1)
    mid=r[...,MID]-(r[...,cd.CHANNELS.index("C3")]+r[...,cd.CHANNELS.index("C4")])*.5
    # Frequency-relative coefficients reduce global spectral shifts. The original
    # channel index is preserved for the direction head.
    mu_beta=r[:,:,0]-r[:,:,1:].mean(2)
    motion=np.concatenate([central,np.abs(side).reshape(len(c),2,-1),mid,((mu_beta+mu_beta[...,dc.MIRROR])*.5)[...,CENTRAL]],axis=-1)
    hand=np.concatenate([r.reshape(len(c),2,-1),side.reshape(len(c),2,-1),mid,mu_beta[...,CENTRAL]],axis=-1)
    return summaries(motion),summaries(hand,True)

def features(z):
    """Feature preparation uses no labels. Retain quality and future-only mask."""
    early,later=split_trials(z["trial"])
    ok=np.asarray(z["ok"],bool)&bool(z["ref_ok"])
    idx=later&ok
    count=int((early&ok).sum())
    out=dict(domain=z["domain"],person=z["p"],later=later,ok=idx,early_valid=count,adapted=False,views={})
    if not idx.any():return out
    c=z["c"][idx];ref=z["ref"]
    w,used=prefix_alignment(z["c"],ref,early,ok);out["adapted"]=used
    p=prior.views(ref@c@ref)
    g=geometry(c,ref);a=geometry(c,w);h=physiology(c,ref)
    out["views"]={"prefix_control":p,"riemann_prefix":g,"riemann_adapt":a,"physiology":h,
                  "fusion_prefix":tuple(np.column_stack([x,y]) for x,y in zip(g,h)),
                  "fusion_adapt":tuple(np.column_stack([x,y]) for x,y in zip(a,h))}
    return out

def block(z,f,mode):
    return dict(domain=z["domain"],person=z["p"],y=z["y"][f["ok"]],
                motion=f["views"][mode][0],hand=f["views"][mode][1])

def eligible(z,f):
    return f["ok"].any() and all((f["ok"]&(z["y"]==k)).sum()>=4 for k in (0,1,2))

def subtype_arrays(blocks,k):
    # No domain without labeled class k supplies pseudo-negatives.
    b=[v for v in blocks if (v["y"]==k).any() and (v["y"]==1).any() and (v["y"]==2).any()]
    if not b:return None
    xx=[];yy=[];ww=[]
    for v,m in zip(b,prior.weights(b)):
        y=v["y"];neg=[j for j in sorted(set(y)) if j>0 and j!=k]
        for j,w in [(k,.5)]+[(j,.5/len(neg)) for j in neg]:
            use=y==j;xx.append(v["hand"][use]);yy.append(np.full(use.sum(),j==k));ww.append(np.full(use.sum(),m*w/use.sum()))
    return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)

class Decoder:
    def __init__(self,records,mode):
        self.mode=mode
        b=[block(z,f,mode) for z,f in records if eligible(z,f)]
        self.train_counts={k:sum(v["domain"]==k for v in b) for k in sorted({v["domain"] for v in b})}
        self.train_segments=sum(len(v["y"]) for v in b)
        self.heads={}
        for key in ("motion","hand","target"):
            x,y,w,_=prior.stage_arrays(b,key);self.heads[key]=prior.fit(x,y,w)
        self.subtypes={}
        # A held-out label has no trainable output head. Novel subtype remains unknown.
        for k in (3,4,5,6):
            a=subtype_arrays(b,k)
            if a is not None:self.subtypes[k]=prior.fit(*a)
    def score(self,f):
        n=len(f["ok"]);s=np.zeros((n,3));s[:,1]=.5
        u=np.zeros((n,4));ok=f["ok"]
        if ok.any():
            m,h=f["views"][self.mode]
            for j,key in enumerate(("motion","hand","target")):
                s[ok,j]=self.heads[key].predict_proba(m if key=="motion" else h)[:,1]
            for k,head in self.subtypes.items():u[ok,k-3]=head.predict_proba(h)[:,1]
        return s,u

def confidence(s,k):
    return np.minimum(s[:,0],prior.hand_conf(s,k))

def error_features(s,u,k):
    h=prior.hand_conf(s,k)
    return np.column_stack([s[:,0],h,s[:,2],s[:,0]*h,np.minimum(s[:,0],h),u.max(1),1-u.max(1)-s[:,2],u])

class Verifier:
    """Fit on disjoint source people; no class labels on target data."""
    def __init__(self,records):
        self.heads=[];self.hard=[]
        for k in (1,2):
            xx=[];yy=[];ww=[];hard=0
            for r,m in zip(records,prior.weights(records)):
                y=r["y"];s=r["s"];u=r["u"];ok=r["ok"];x=error_features(s,u,k)
                good=ok&(y==k);bad=ok&(y!=k)
                if not good.any() or not bad.any():continue
                h=confidence(s,k);w=1+4*h[bad]**2
                hard+=int((bad&(h>=.70)).sum())
                xx.extend([x[good],x[bad]]);yy.extend([np.ones(good.sum()),np.zeros(bad.sum())])
                ww.extend([np.full(good.sum(),m*.5/good.sum()),m*.5*w/w.sum()])
            self.heads.append(prior.fit(np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)))
            self.hard.append(hard)
    def score(self,s,u,ok):
        v=np.zeros((len(s),2))
        if ok.any():
            for j,k in enumerate((1,2)):v[ok,j]=self.heads[j].predict_proba(error_features(s,u,k)[ok])[:,1]
        return v

def commands(s,u,ok,params=None,v=None):
    if params is None:return prior.direct(s,ok)
    m,h,t,o,q=params
    safe=ok&(u.max(1)<=o)
    return prior.direct(s,safe,m,h,t,v,q)

def recover(base,s,u,ok,v,params):
    out=base.copy();out[~ok]=-1
    if params is not None:
        p=commands(s,u,ok,params,v);take=(out==-1)&(p>0);out[take]=p[take]
    return out
