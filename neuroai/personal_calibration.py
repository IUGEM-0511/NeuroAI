"""v3.2 personalized two-stage score fusion and conservative recovery.

All weights/thresholds use disjoint, earlier calibration blocks. Scores are
ranking evidence, not externally calibrated probabilities. No direct command
flips, no recovery of failed quality guards. Offline research only.
"""
from itertools import product
import numpy as np
from . import spatial_conflict as sc

MIN_SUPPORT=4
ANCHOR=np.array([.70,.65,.65])
GRID=tuple(product((-.08,0.,.08),(-.06,0.,.06),(.60,.70,.80,.90),(2,3)))
FIXED=(0.,0.,.80,2)

def validate_paths(paths):
    p=np.asarray(paths,float)
    if p.ndim!=3 or p.shape[1:]!=(3,2) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Expected three paths of bounded movement/hand scores")
    return p

def support(y,n=MIN_SUPPORT):
    return all(np.sum(y==k)>=n for k in (0,1,2))

def balanced_loss(errors,y,groups):
    return sum(w*errors[y==k].mean(axis=0) for k,w in groups)

def weights(paths,y):
    """Stage-specific shrunk reliability weights from middle block Brier loss."""
    p=validate_paths(paths);y=np.asarray(y)
    if len(p)!=len(y) or not support(y):return None
    losses=np.stack([
        balanced_loss((p[:,:,0]-(y>0)[:,None])**2,y,((0,.5),(1,.25),(2,.25))),
        balanced_loss((p[:,:,1]-(y==2)[:,None])**2,y,((1,.5),(2,.5)))
    ])
    z=np.exp(-(losses-losses.min(1,keepdims=True))/.08)
    # Half shrinkage toward equal evidence discourages extreme local weights.
    return .5*z/z.sum(1,keepdims=True)+.5/3

def fuse(paths,w):
    p=validate_paths(paths);w=np.asarray(w,float)
    if w.shape!=(2,3) or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(1),1):
        raise ValueError("Invalid weights")
    return np.einsum("nps,sp->ns",p,w)

def choose_threshold(score,y,positive,negative,anchor):
    """Class-balanced asymmetric loss, with support shrinkage toward anchor."""
    n=min(int((y==k).sum()) for k,_ in (*positive,*negative))
    if n<MIN_SUPPORT:return float(anchor)
    cuts=np.unique(np.clip(anchor+np.array([-.15,-.10,-.05,0,.05,.10,.15]),.55,.95))
    def cost(c):
        return (sum(w*np.mean(score[y==k]<c) for k,w in positive)+
                2*sum(w*np.mean(score[y==k]>=c) for k,w in negative),abs(c-anchor),-c)
    best=float(min(cuts,key=cost))
    return float(anchor+n/(n+10)*(best-anchor))

def thresholds(s,y):
    """One movement gate and separate conditional hand confidence cutoffs."""
    if s.shape!=(len(y),2) or not np.isfinite(s).all():raise ValueError("Bad calibration scores")
    if not support(y):return None
    return np.array([
        choose_threshold(s[:,0],y,((1,.5),(2,.5)),((0,1.),),ANCHOR[0]),
        choose_threshold(1-s[:,1],y,((1,1.),),((2,1.),),ANCHOR[1]),
        choose_threshold(s[:,1],y,((2,1.),),((1,1.),),ANCHOR[2])
    ])

def decode(s,cut):
    m,l,r=np.asarray(cut,float)
    if not (.5<=m<=1 and .5<l<=1 and .5<r<=1):raise ValueError("Invalid gates")
    if s.ndim!=2 or s.shape[1]!=2 or not np.isfinite(s).all():raise ValueError("Invalid fused scores")
    return np.where(s[:,0]>=m,np.where(1-s[:,1]>=l,1,np.where(s[:,1]>=r,2,-1)),-1)

def offset(cuts,params):
    dm,dh,_,_=params
    return np.clip(np.asarray(cuts)+[dm,dh,dh],.55,.95)

def eligible(paths,score,cut,consensus):
    """Require fused gates and agreement of at least 2/3 paths on evidence."""
    p=validate_paths(paths)
    if consensus not in (2,3):raise ValueError("Invalid consensus")
    pred=decode(score,cut);m=p[:,:,0]>=.5
    # A path with hand evidence exactly 0.5 abstains from direction voting.
    left=np.sum(m&(p[:,:,1]<.5),axis=1);right=np.sum(m&(p[:,:,1]>.5),axis=1)
    return np.where(((pred==1)&(left>=consensus))|((pred==2)&(right>=consensus)),pred,-1)

def verifier_floors(cal,w,cut,params):
    """Calibrate on final earlier block; reject above largest observed false recovery.

    Require sufficient valid class support and at least one validated correct
    recovery in this block for each hand. A disabled class uses +infinity.
    This is empirical local screening, not a population-level guarantee.
    """
    _,_,q,n=params
    floors=np.full(2,np.inf)
    if cal is None:return floors
    y=cal["y"];ok=cal["ok"]
    if not support(y[ok]):return floors
    cand=eligible(cal["paths"],fuse(cal["paths"],w),cut,n)
    for k in (1,2):
        take=ok&(cal["base"]==-1)&(cand==k)
        neg=take&(y!=k)
        floor=max(q,float(np.nextafter(cal["verifier"][neg,k-1].max(),np.inf))) if neg.any() else q
        if (take&(y==k)&(cal["verifier"][:,k-1]>=floor)).any():floors[k-1]=floor
    return floors

def policy(profile,params):
    if profile is None or params is None:return None
    w=profile["weights"];cut=offset(profile["thresholds"],params)
    floors=verifier_floors(profile["cal"],w,cut,params)
    return dict(weights=w,cut=cut,floors=floors,consensus=params[3])

def recover(base,paths,verifier,ok,p):
    """Only add a command to previously rejected, valid segments."""
    base=np.asarray(base);ok=np.asarray(ok,bool)
    if base.ndim!=1 or ok.shape!=base.shape or not np.isin(base,[-1,1,2]).all():raise ValueError("Bad baseline")
    out=base.copy();out[~ok]=-1
    if p is None:return out
    a=eligible(paths,fuse(paths,p["weights"]),p["cut"],p["consensus"])
    v=np.asarray(verifier,float)
    if v.shape!=(len(base),2) or not np.isfinite(v).all() or ((v<0)|(v>1)).any() or len(a)!=len(base):raise ValueError("Bad verifier")
    for k in (1,2):
        take=ok&(base==-1)&(a==k)&(v[:,k-1]>=p["floors"][k-1])
        out[take]=k
    return out

def propose(r,params):
    return recover(r["base"],r["paths"],r["new_verifier"],r["ok"],policy(r["profile"],params))

def select(records):
    ranked=[]
    for params in GRID:
        d=sc.paired(records,[propose(r,params) for r in records])
        if sc.strict(d):
            gains=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
            ranked.append((sum(gains),min(gains),params,d))
    if not ranked:return dict(params=None,eligible=0,development=None)
    _,_,params,d=max(ranked,key=lambda x:x[:3])
    return dict(params=list(params),eligible=len(ranked),development=d)

def screen(records,params):
    if params is None:return dict(empirical=False,promoted=False,comparison=None,bounds=None,reason="no_development_candidate")
    from . import cross_day as cd
    d=sc.paired(records,[propose(r,params) for r in records])
    bounds={k:dict(people=d[k]["people"],new_error_people=d[k]["people_new"],
        upper=cd.upper_binomial(d[k]["people_new"],d[k]["people"],sc.ALPHA))
        for k in (f"{a}->{b}" for a,b in sc.PAIRS)}
    return dict(empirical=bool(sc.strict(d)),promoted=False,comparison=d,bounds=bounds,
        reason="known_people; recording challenge cannot certify fresh-subject risk")
