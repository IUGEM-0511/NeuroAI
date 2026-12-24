"""State-conditioned, direction-specific causal EEG trajectory witnesses.

Offline research. State labels are calibration metadata only. Every score
uses actual power spectra at or before its output time, not cue labels.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import effector_rhythm as rhythm, module_synchrony as sync
from . import state_trajectory_data as data
from . import effector_rhythm_data as spectral

BANDS=((8,12),(16,24))
CHANNELS=data.CHANNELS
IDX=tuple(spectral.CHANNELS.index(c) for c in CHANNELS)
LAGS=(4,8)
MIN_WINDOWS=30
MIN_FRACTION=.50
GROUPS=(("C3","C1"),("C2","C4"),("Cz",),
        ("FC3","FC1","CP3","CP1"),("FC2","FC4","CP2","CP4"),("CPz",))
REGIONS=tuple(tuple(CHANNELS.index(c) for c in g) for g in GROUPS)

def logpower(r):
    p=np.asarray(r["power"],float)
    # 15-channel stored spectra were CAR referenced before feature extraction;
    # for cross-device comparison drop FCz AFTER extraction, never invent a
    # missing electrode or pretend this equals 14-channel CAR.
    if p.shape[-1]==15:p=p[...,IDX]
    if p.shape[1:]!=(12,14):raise ValueError("Unsupported physical montage")
    q=np.asarray(r["ok"],bool)&np.isfinite(p).all((1,2))&(p>0).all((1,2))
    v=np.full((len(q),2,14),np.nan)
    if q.any():v[q]=np.log(np.maximum(rhythm.band_power(p[q],BANDS),1e-8))
    return v,q

def nuisance(v):
    """Noncentral flank power used only to route the previous rest context."""
    left=v[...,REGIONS[3]].mean(-1);right=v[...,REGIONS[4]].mean(-1)
    center=v[...,REGIONS[5]].mean(-1)
    average=(left+right)/2
    return np.stack((average[...,0]-average[...,1],average[...,0],average[...,1],
                     center[...,0]-average[...,0],center[...,1]-average[...,1]),axis=-1)

def robust(v):
    med=np.median(v,axis=0);mad=np.maximum(1.4826*np.median(np.abs(v-med),axis=0),.25)
    return med,mad

def profile(states):
    """Separate state medians/MADs; enough valid reference windows individually.
    No state borrowed from a different person, no unobserved state invented."""
    out={}
    for state,rows in sorted(states.items()):
        good=[];length=0
        for r in rows:
            v,q=logpower(r);length+=len(q)
            if q.any():good.append(v[q])
        if not good:continue
        v=np.concatenate(good)
        if len(v)<MIN_WINDOWS or len(v)<MIN_FRACTION*length:continue
        a,b=robust(v);c,d=robust(nuisance(v))
        out[state]=dict(center=a,scale=b,ctx=c,ctxscale=d,count=len(v))
    return out

def route(v,profiles,pooled=False):
    """Soft mixture using ONLY supplied context window. Caller uses t-1s.
    Bounded distances and uniform fallback when only one state is known."""
    if not profiles:raise ValueError("No state profile")
    context=nuisance(v)
    names=tuple(sorted(profiles))
    a=np.stack([profiles[k]["center"] for k in names])
    b=np.stack([profiles[k]["scale"] for k in names])
    c=np.stack([profiles[k]["ctx"] for k in names])
    d=np.stack([profiles[k]["ctxscale"] for k in names])
    dis=np.mean(np.clip((context[:,None]-c)/d,-8,8)**2,axis=2)
    if pooled:weights=np.full_like(dis,1/len(names))
    else:
        z=-.5*dis;z-=z.max(1,keepdims=True);weights=np.exp(z);weights/=weights.sum(1,keepdims=True)
    center=np.einsum("ns,sbc->nbc",weights,a)
    # Include between-state variation, avoiding overconfidence from a mixture.
    scale=np.sqrt(np.einsum("ns,sbc->nbc",weights,b*b)+np.einsum("ns,nsbc->nbc",weights,(a[None]-center[:,None])**2))
    return center,np.maximum(scale,.25),weights,names

def consecutive(q,tick,lag):
    q=np.asarray(q,bool);tick=np.asarray(tick)
    out=q.copy();cont=np.r_[False,np.diff(tick)==1]
    for k in range(1,lag+1):out&=sync.lag(q,k)&sync.lag(cont,k-1)
    return out

def local(z):
    l,r,mid,lf,rf,mf=[z[...,g].mean(-1) for g in REGIONS]
    return np.stack((l,r,mid,l-lf,r-rf,mid-mf,l-r,mid-(l+r)/2,lf-rf),axis=-1)

def features(r,profiles,mode="state"):
    """Current 1s Mu/Beta, differences to 1s/2s nonoverlap, lateral & local
    suppression. Route from the 1s-earlier context, not present evidence.
    For matched ablations all modes require identical contiguous 2s history.
    Returns (features, inferred state, eligibility); gaps or artifacts reset."""
    if mode not in ("static","pooled","state"):raise ValueError("Unknown feature mode")
    n=len(r["ok"]);d=18 if mode=="static" else 54
    out=np.full((n,d),np.nan);states=np.full(n,"",dtype="U20")
    if not profiles:return out,states
    v,q=logpower(r);valid=consecutive(q,r["tick"],LAGS[-1]);ix=np.flatnonzero(valid)
    if not len(ix):return out,states
    center,scale,w,names=route(v[ix-4],profiles,mode!="state")
    now=(center-v[ix])/scale
    # Signed ERD/ERS changes from nonoverlapping actual historical windows.
    z=[local(now)]
    if mode!="static":
        z.extend(local((v[ix-k]-v[ix])/scale) for k in LAGS)
    out[ix]=np.clip(np.concatenate(z,axis=-1).reshape(len(ix),-1),-8,8)
    states[ix]=np.asarray(names)[np.argmax(w,axis=1)]
    return out,states

def samples(rows,profiles,mode,side):
    x=[];y=[];group=[];mass=[]
    for r in rows:
        v,_=features(r,profiles.get(r["person"],{}),mode)
        q=np.isfinite(v).all(1)&(r["y"]>=0)
        for k in np.unique(r["trial"][q]):
            for target in (0,1):
                ix=np.flatnonzero(q&(r["trial"]==k)&((r["y"]==side)==bool(target)))
                if not len(ix):continue
                ix=ix[np.linspace(0,len(ix)-1,min(6,len(ix))).astype(int)]
                x.extend(v[ix]);y.extend([target]*len(ix));group.extend([(r["person"],target)]*len(ix));mass.extend([1/len(ix)]*len(ix))
    if set(y)!={0,1}:raise ValueError("No independent positive/negative trials")
    x=np.asarray(x);y=np.asarray(y);w=np.asarray(mass,float);sums={}
    for k,m in zip(group,mass):sums[k]=sums.get(k,0)+m
    w=np.asarray([m/sums[k] for k,m in zip(group,mass)]);w*=len(w)/w.sum()
    return x,y,w

class Witness:
    def __init__(self,rows,profiles,mode):
        self.mode=mode;self.heads={}
        for side in (1,2):
            try:x,y,w=samples(rows,profiles,mode,side)
            except ValueError:continue
            scaler=StandardScaler().fit(x,sample_weight=w)
            model=LogisticRegression(C=.1,max_iter=500).fit(scaler.transform(x),y,sample_weight=w)
            self.heads[side]=(scaler,model)

    def score(self,r,profile):
        v,state=features(r,profile,self.mode);q=np.isfinite(v).all(1);p=np.full((len(v),2),np.nan)
        for side,(scaler,model) in self.heads.items():
            if q.any():p[q,side-1]=model.predict_proba(scaler.transform(v[q]))[:,1]
        return p,state

def combine(shared,personal,r,p):
    a,state=shared.score(r,p)
    if personal is None:return a,state
    b,_=personal.score(r,p)
    q=np.isfinite(a)&np.isfinite(b);a[q]=.5*a[q]+.5*b[q]
    return a,state

def commands(r,p,threshold=.60):
    """Research-only same-time two-window directional corroboration.
    Two heads must be finite and mutually exclusive; no temporal rescue."""
    if p.shape!=(len(r["ok"]),2) or not .5<=threshold<=1:raise ValueError("Invalid score/threshold")
    q=r["ok"]&np.isfinite(p).all(1)
    left=q&(p[:,0]>=threshold)&(p[:,0]>p[:,1])&(p[:,1]<threshold)
    right=q&(p[:,1]>=threshold)&(p[:,1]>p[:,0])&(p[:,0]<threshold)
    contiguous=np.r_[False,np.diff(r["tick"])==1]
    l=left&sync.lag(left,1)&contiguous;rgt=right&sync.lag(right,1)&contiguous
    return np.where(l,1,np.where(rgt,2,0))

def veto(r,p,base,threshold=.60):
    cmd=commands(r,p,threshold)
    return np.where((base>0)&(cmd==base),base,0)
