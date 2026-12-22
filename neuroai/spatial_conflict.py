"""Personal covariance-space filter bank CSP and symmetric conflict guard.

Research-only cue-segmented motor imagery. Filters use the normalized shrunk
band cross-spectral covariances already cached by v3.0, not raw time-domain CSP.
All fitted transforms and heads use day-one first 60 trial identities; the
verification head uses only the disjoint last 40. Day two supplies no labels
to training or policy execution.
"""
from itertools import product
import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from . import cross_day as cd

B=len(cd.BANDS)
K=4
GRID=tuple(product((.55,.65,.75),(.60,.70,.80),(.65,.80,.90),(0.,.25,.40)))
PAIRS=((0,1),(0,2),(1,2),(2,1))
ALPHA=.05/len(PAIRS)
BUDGET=.10
FIXED=(.65,.70,.80,.25)
M_CUT=.70
H_CUT=.65

def cov_block(day,first):
    mask=day["ok"]&((day["trial"]<60)==first)
    return aligned_cov(day,day["ref"],mask),day["y"][mask]

def aligned_cov(day,ref,mask=None):
    take=day["ok"] if mask is None else day["ok"]&mask
    c=day["c"][take]
    if not len(c):return np.empty((0,2,B,cd.N,cd.N))
    return ref@c@ref

def normalized(c):
    c=np.asarray(c,float)
    if c.ndim!=5 or c.shape[1:]!=(2,B,cd.N,cd.N) or not np.isfinite(c).all():raise ValueError("Invalid band covariances")
    return c/np.maximum(np.trace(c,axis1=-2,axis2=-1),1e-12)[...,None,None]

def class_means(c,y):
    if len(c)!=len(y) or not all((y==k).any() for k in (0,1,2)):raise ValueError("All three classes required")
    z=normalized(c)
    return np.stack([z[y==k].mean((0,1)) for k in (0,1,2)])

def filters(means):
    """Generalized eigensystems for movement vs fixation and right vs left.
    Two largest and two smallest directions per band, with fixed shrinkage.
    """
    if means.shape!=(3,B,cd.N,cd.N) or not np.isfinite(means).all():raise ValueError("Invalid class means")
    out=[]
    for a,b in (((means[1]+means[2])/2,means[0]),(means[2],means[1])):
        band=[]
        for aa,bb in zip(a,b):
            aa=.9*cd.sym(aa)+.1*np.eye(cd.N)/cd.N
            bb=.9*cd.sym(bb)+.1*np.eye(cd.N)/cd.N
            _,w=eigh(aa,aa+bb)
            band.append(w[:,[0,1,-2,-1]])
        out.append(band)
    return np.asarray(out)

def csp_features(c,w):
    if w.shape!=(2,B,cd.N,K):raise ValueError("Invalid spatial filters")
    if not len(c):return np.empty((0,2*B*K))
    z=normalized(c)
    # Project each complete window then average log normalized variances.
    v=np.einsum("tbik,nwbij,tbjk->nwtbk",w,z,w,optimize=True)
    return np.log(np.maximum(v,1e-12)).mean(1).reshape(len(c),-1)

def tangent(c):
    if not len(c):return np.empty((0,B*cd.N*(cd.N+1)//2))
    eye=np.broadcast_to(np.eye(cd.N),(B,cd.N,cd.N))
    return cd.features(c.reshape(-1,B,cd.N,cd.N),eye).reshape(len(c),2,-1).mean(1)

def train_binary(blocks,kind):
    """Equal person mass; movement vs fixation or right vs left.
    Balance positive/negative and left/right movement strata separately.
    """
    xx=[];yy=[];ww=[]
    for x,y,mass in blocks:
        if len(x)!=len(y) or not np.isfinite(x).all() or mass<=0:raise ValueError("Invalid block")
        groups=((0,.5,0),(1,.25,1),(2,.25,1)) if kind=="movement" else ((1,.5,0),(2,.5,1))
        for k,w,label in groups:
            m=y==k
            if not m.any():raise ValueError("Missing binary training class")
            xx.append(x[m]);yy.append(np.full(m.sum(),label));ww.append(np.full(m.sum(),mass*w/m.sum()))
    X=np.concatenate(xx);Y=np.concatenate(yy);W=np.concatenate(ww);W*=len(W)/W.sum()
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000,random_state=0)).fit(X,Y,logisticregression__sample_weight=W)

def fit_two(blocks):
    return train_binary(blocks,"movement"),train_binary(blocks,"hand")

def scores(model,x):
    if not len(x):return np.empty((0,2))
    return np.column_stack([h.predict_proba(x)[:,1] for h in model])

def decode(s,m=M_CUT,h=H_CUT):
    """Movement evidence first, hand-specific evidence second, otherwise reject."""
    if s.ndim!=2 or s.shape[1]!=2 or not np.isfinite(s).all() or not .5<=h<=1 or not 0<=m<=1:raise ValueError("Invalid scores or thresholds")
    return np.where(s[:,0]>=m,np.where(s[:,1]>=h,2,np.where(s[:,1]<=1-h,1,-1)),-1)

def joint_scores(c,t):
    if c.shape!=t.shape or c.ndim!=2 or c.shape[1]!=2:raise ValueError("Evidence shape mismatch")
    return (c+t)/2

def evidence_features(c,t,base):
    if c.shape!=t.shape or base.shape!=(len(c),3):raise ValueError("Evidence shape mismatch")
    # Verifier fits independent, earlier chronological block only.
    return np.column_stack([c,t,base,np.abs(c-t), c[:,0]*c[:,1], c[:,0]*(1-c[:,1]),t[:,0]*t[:,1],t[:,0]*(1-t[:,1])])

def fit_verifiers(blocks):
    heads=[]
    for k in (1,2):
        weighted=[]
        for x,y,mass,c,t in blocks:
            m,h=joint_scores(c,t).T
            difficulty=m*(h if k==2 else 1-h)
            weighted.append((x,y,mass,difficulty))
        heads.append(cd.fit_balanced(weighted,k,hard=True))
    return heads

def verify_scores(heads,x):
    if not len(x):return np.empty((0,2))
    return np.column_stack([h.predict_proba(x)[:,1] for h in heads])

def guard(base,c,t,v,ok,params):
    """Never flip accepted left/right; independent agreement for abstention recovery.
    Veto accepted commands only when conflict and corresponding verifier below floor.
    """
    m,h,q,floor=params
    if c.shape!=t.shape or v.shape!=c.shape or len(base)!=len(c) or ok.shape!=base.shape:raise ValueError("Shape mismatch")
    if not np.isfinite(v).all():raise ValueError("Invalid verifier")
    p=base.copy()
    a=decode(c,m,h);b=decode(t,m,h)
    for k in (1,2):
        # Conflict includes lack of support or opposing motor-class evidence.
        conflict=(a!=k)|(b!=k)
        p[(base==k)&conflict&(v[:,k-1]<floor)]=-1
        p[(base==-1)&(a==k)&(b==k)&(v[:,k-1]>=q)&ok]=k
    p[~ok]=-1
    return p

def paired(records,preds):
    if len(records)!=len(preds) or len({r["person"] for r in records})!=len(records):raise ValueError("One record per person")
    out={}
    for true,pred in [(0,1),(0,2),(1,1),(1,2),(2,1),(2,2)]:
        added=removed=people=people_new=0
        for r,z in zip(records,preds):
            if z.shape!=r["base"].shape:raise ValueError("Shape mismatch")
            take=r["y"]==true
            if take.any():
                a=int((take&(z==pred)&(r["base"]!=pred)).sum())
                b=int((take&(z!=pred)&(r["base"]==pred)).sum())
                added+=a;removed+=b;people+=1;people_new+=int(a>0)
        out[f"{true}->{pred}"]=dict(added=added,removed=removed,people=people,people_new=people_new)
    return out

def strict(d):
    correct=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
    return min(correct)>=0 and sum(correct)>0 and all(d[f"{a}->{b}"]["people"]>0 and d[f"{a}->{b}"]["added"]==0 for a,b in PAIRS)

def propose(r,params):
    if params is None or not r["available"]:return r["base"].copy()
    return guard(r["base"],r["personal"],r["tangent"],r["verifier"],r["ok"],params)

def select(records):
    ranked=[]
    for params in GRID:
        d=paired(records,[propose(r,params) for r in records])
        if strict(d):
            gains=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
            ranked.append((sum(gains),min(gains),params,d))
    if not ranked:return dict(params=None,eligible=0,development=None)
    _,_,params,d=max(ranked,key=lambda x:x[:3])
    return dict(params=list(params),eligible=len(ranked),development=d)

def audit(records,frozen):
    if frozen["params"] is None:return dict(empirical=False,statistical=False,reason="no_candidate",comparison=None,bounds=None)
    d=paired(records,[propose(r,frozen["params"]) for r in records])
    bounds={k:dict(people=d[k]["people"],people_new=d[k]["people_new"],upper=cd.upper_binomial(d[k]["people_new"],d[k]["people"],ALPHA)) for k in (f"{a}->{b}" for a,b in PAIRS)}
    # Participants have already been examined in v3.0. The new online recordings
    # are unseen recordings of known people, not an untouched subject cohort.
    return dict(empirical=bool(strict(d)),statistical=False,reason="previously_evaluated_subjects_and_insufficient_new_recording_support",comparison=d,bounds=bounds)

def auc(y,ok,score):
    use=ok&((y==1)|(y==2));p=y[use]==2
    if not p.any() or p.all():return None
    ranks=rankdata(score[use]);n=int(p.sum())
    return float((ranks[p].sum()-n*(n+1)/2)/(n*(len(p)-n)))
