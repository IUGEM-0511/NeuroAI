"""Offline, chronological day adaptation and class-protected hard negatives.

All scoring units are cue-defined segments with two complete nonoverlapping
windows. No model is fit to day-two labels; no continuous-command claim.
"""
from itertools import product
import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .transfer_risk import upper_binomial

CHANNELS=("FC3","FC4","C1","C2","C3","Cz","C4","CP3","CP4")
BANDS=((4,8),(8,13),(13,20),(20,30))
N=len(CHANNELS)
RATE=250
WINDOW=375
PREFIX=60
TRAIN=(1,2,3,4)
DEV=(5,6,7)
AUDIT=(8,9)
TEST=(10,11,12)
BASE=.70
ALPHA=.025
BUDGET=.10
# Fixed before data evaluation: rescue, hard verifier, retention floor.
GRID=tuple(product((.50,.60,.70,.80,.90),(.50,.65,.80,.90),(0.,.35,.50)))
CLASS_NAMES={0:"fixation_proxy",1:"left",2:"right"}

def sym(a):
    return (a+np.swapaxes(a,-1,-2))*.5

def spd(a,fn,positive=True):
    a=np.asarray(a,float)
    if a.shape[-2:]!=(N,N) or not np.isfinite(a).all(): raise ValueError("Invalid covariance")
    v,u=np.linalg.eigh(sym(a))
    if positive:v=np.maximum(v,1e-12)
    return sym((u*fn(v)[...,None,:])@np.swapaxes(u,-1,-2))

def covariance(w):
    w=np.asarray(w,float)
    if w.ndim!=3 or w.shape[1:]!=(N,WINDOW) or not np.isfinite(w).all():raise ValueError("Invalid EEG windows")
    z=np.fft.rfft((w-w.mean(-1,keepdims=True))*np.hanning(WINDOW),axis=-1)
    f=np.fft.rfftfreq(WINDOW,1/RATE)
    out=[]
    for lo,hi in BANDS:
        q=z[...,(f>=lo)&(f<hi)]
        c=np.real(q@np.swapaxes(q.conj(),-1,-2))
        scale=np.maximum(np.trace(c,axis1=-2,axis2=-1)/N,1e-12)
        out.append(.85*c+.15*scale[:,None,None]*np.eye(N))
    a=np.stack(out,1)
    return a/np.maximum(np.trace(a,axis1=-2,axis2=-1).sum(1),1e-12)[:,None,None,None]

def reference(c):
    if len(c)<30:raise ValueError("Fewer than 30 valid earlier prefix windows")
    return spd(spd(spd(c,np.log).mean(0),np.exp,False),lambda x:x**(-.5))

def features(c,ref):
    z=spd(ref@c@ref,np.log)
    ii,jj=np.triu_indices(N)
    return (z[...,ii,jj]*np.where(ii==jj,1.,np.sqrt(2))).reshape(len(z),-1)

def windows(x,starts):
    """Local polyphase anti-aliasing; each window is complete before use."""
    x=np.asarray(x,float)
    chunks=np.stack([x[:,i:i+1500] for i in starts])
    if chunks.shape[1:]!=(N,1500):raise ValueError("Window outside recording")
    # Check unfiltered samples; missing/flat/extreme electrode rejects whole window.
    good=(np.isfinite(chunks).all((1,2)) &
          (np.ptp(chunks,axis=-1).max(1)<=300.) &
          (np.std(chunks,axis=-1).min(1)>=.1))
    c=np.full((len(chunks),len(BANDS),N,N),np.nan)
    if good.any():c[good]=covariance(resample_poly(chunks[good],1,4,axis=-1))
    return c,good

def segment_starts(sample,previous_end,n):
    """Cue and documented pre-cue fixation, never infer unknown rest labels."""
    if sample<0 or sample+4000>n:raise ValueError("Out-of-range imagery cue")
    # Half-second offset after cue. Fixation ends at cue; no cue sample included.
    imagery=(sample+500,sample+2000)
    fix=(sample-3000,sample-1500) if sample-3000>=max(PREFIX*1000,previous_end) else None
    if imagery[0]<PREFIX*1000:imagery=None
    return imagery,fix

def fit_balanced(blocks,c,hard=False):
    """Each block/person mass supplied by caller; negative strata balanced.
    Hard-negative weights come exclusively from an earlier frozen base head.
    """
    xx=[]; yy=[]; ww=[]
    for x,y,mass,difficulty in blocks:
        x=np.asarray(x);y=np.asarray(y)
        if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all() or mass<=0:raise ValueError("Bad model block")
        for k in CLASS_NAMES:
            use=y==k
            if not use.any():raise ValueError("Missing training class")
            w=np.ones(use.sum())
            if hard and k!=c:
                score=np.asarray(difficulty)[use]
                if not np.isfinite(score).all():raise ValueError("Invalid hard scores")
                w=1.+3.*score**2
            # Each positive class 1/2 mass, each negative class 1/4.
            w=w/w.sum()*mass*(.5 if k==c else .25)
            xx.append(x[use]);yy.append(np.full(use.sum(),int(k==c)));ww.append(w)
    X=np.concatenate(xx);Y=np.concatenate(yy);W=np.concatenate(ww);W*=len(W)/W.sum()
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000,random_state=0)).fit(X,Y,logisticregression__sample_weight=W)

def scores(heads,x):
    return np.column_stack([h.predict_proba(x)[:,1] for h in heads])

def predict(s,threshold=BASE):
    s=np.asarray(s)
    k=s.argmax(1)
    return np.where((k>0)&(s.max(1)>=threshold),k,-1)

def candidate(base,aligned,hard,params):
    """Do not overwrite accepted left; only veto right or recover abstention."""
    q,h,v=params
    out=base.copy()
    out[(base==2)&(hard<v)]=-1
    out[(base==-1)&(predict(aligned,q)==2)&(hard>=h)]=2
    return out

def counts(y,p):
    return {CLASS_NAMES[k]:{"total":int((y==k).sum()),"right":int(((y==k)&(p==2)).sum()),
                           "left":int(((y==k)&(p==1)).sum()),"rejected":int(((y==k)&(p==-1)).sum())}
            for k in CLASS_NAMES}

def compare(records,params):
    out={str(k):{"added":0,"removed":0,"people":0,"people_new":0,"people_net_increase":0} for k in CLASS_NAMES}
    if len({r["person"] for r in records})!=len(records):raise ValueError("One record per independent person required")
    for r in records:
        y=r["y"]; b=r["base"]; p=candidate(b,r["aligned"],r["hard"],params)
        for k in CLASS_NAMES:
            use=y==k
            if not use.any():continue
            a=int((use&(p==2)&(b!=2)).sum());z=int((use&(p!=2)&(b==2)).sum())
            d=out[str(k)];d["added"]+=a;d["removed"]+=z;d["people"]+=1
            d["people_new"]+=int(a>0);d["people_net_increase"]+=int(a>z)
    return out

def empirical(d):
    return d["2"]["added"]>d["2"]["removed"] and all(d[k]["people"]>0 and d[k]["people_net_increase"]==0 for k in ("0","1"))

def select(records):
    eligible=[]
    for p in GRID:
        d=compare(records,p)
        if empirical(d):eligible.append((d["2"]["added"]-d["2"]["removed"],-sum(d[k]["added"] for k in ("0","1")),p,d))
    if not eligible:return {"params":None,"eligible":0,"development":None}
    _,_,p,d=max(eligible,key=lambda z:(z[0],z[1],z[2]))
    return {"params":list(p),"eligible":len(eligible),"development":d}

def audit(records,frozen):
    if frozen["params"] is None:return {"empirical":False,"statistical":False,"comparison":None,"bounds":None}
    d=compare(records,frozen["params"])
    bounds={k:{"people":d[k]["people"],"people_new":d[k]["people_new"],"upper":upper_binomial(d[k]["people_new"],d[k]["people"],ALPHA)} for k in ("0","1")}
    return {"empirical":bool(empirical(d)),"statistical":bool(empirical(d) and all(v["upper"]<=BUDGET for v in bounds.values())),
            "comparison":d,"bounds":bounds}
