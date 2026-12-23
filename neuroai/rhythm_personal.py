"""Lightweight shared vs individual sensorimotor rhythm decoding."""
import numpy as np
from . import cross_day as cd
from . import domain_open as prior
from . import decoupled as dc
from . import physio_transfer as pt
from .rhythm_features import FREQ

BUDGET=20
MIN=12
DEFAULT=(10,20)
WIDTH=(2,4)
RANGES=((7,13),(16,27))
MODES=("fixed_power","fixed_residual","personal_residual","shared_personal","conflict_aware")
CLASSES=dict(pt.CLASSES)
CLASSES[7]="tongue"
ANCHOR=(FREQ<=6)|(FREQ>=30)
CENTRAL=np.array([cd.CHANNELS.index(k) for k in ("C3","Cz","C4","C1","C2")])
PAIR=[(cd.CHANNELS.index(l),cd.CHANNELS.index(r)) for l,r in (("C3","C4"),("C1","C2"),("FC3","FC4"),("CP3","CP4"))]
DESIGN=np.column_stack([np.ones(len(FREQ)),np.log(FREQ)])
FIT=np.linalg.pinv(DESIGN[ANCHOR])

def log_power(psd):
    return np.log(np.maximum(np.asarray(psd,float),1e-18))
def residual(log):
    """Remove a fitted linear log-frequency background per channel/window.

    This is a transparent approximate aperiodic detrending, not separation of
    physical independent sources. Fixed anchor bins exclude candidate rhythms.
    """
    coef=log[...,ANCHOR]@FIT.T
    return log-coef@DESIGN.T

def peak_for(curve,lo,hi,default):
    cand=np.flatnonzero((FREQ>=lo)&(FREQ<=hi))
    # Smooth adjacent bins; boundaries are not reliable peaks without both neighbors.
    sm=np.convolve(curve,[.25,.5,.25],mode="same")
    i=cand[np.argmax(sm[cand])]
    b=max(sm[cand[0]],sm[cand[-1]])
    good=bool(i not in (cand[0],cand[-1]) and sm[i]-b>=.12 and sm[i]>=.12)
    return int(FREQ[i]) if good else default,good
def calibrate(psd):
    """Silently fallback when insufficient or inconsistent early spectra."""
    if len(psd)<MIN:return None
    log=log_power(psd);r=residual(log)
    flat=lambda a:np.median(a[:,:,CENTRAL,:],axis=(0,1,2))
    curve=flat(r);a=flat(r[:len(r)//2]);b=flat(r[len(r)//2:])
    peaks=[];reliable=[]
    for (lo,hi),d in zip(RANGES,DEFAULT):
        p,g=peak_for(curve,lo,hi,d);p1,g1=peak_for(a,lo,hi,d);p2,g2=peak_for(b,lo,hi,d)
        ok=bool(g and g1 and g2 and abs(p1-p2)<=2 and abs(p-p1)<=2 and abs(p-p2)<=2)
        peaks.append(p if ok else d);reliable.append(ok)
    return dict(peaks=peaks,reliable=reliable,background=np.median(log,axis=(0,1)),oscillatory=np.median(r,axis=(0,1)))

def band_feats(log,ref,peaks):
    v=log-ref
    a=np.stack([v[...,np.abs(FREQ-p)<=w].mean(-1) for p,w in zip(peaks,WIDTH)],axis=-2)
    # a: trial, complete windows, two bands, electrode. Preserve anatomy.
    sym=(a+a[...,dc.MIRROR])*.5
    lat=np.stack([a[...,l]-a[...,r] for l,r in PAIR],axis=-1)
    mid=a[...,cd.CHANNELS.index("Cz")]-(a[...,cd.CHANNELS.index("C3")]+a[...,cd.CHANNELS.index("C4")])*.5
    mv=np.concatenate([sym[...,CENTRAL].reshape(len(a),2,-1),np.abs(lat).reshape(len(a),2,-1),mid],axis=-1)
    hv=np.concatenate([a.reshape(len(a),2,-1),lat.reshape(len(a),2,-1),mid],axis=-1)
    return pt.summaries(mv),pt.summaries(hv,True)
def features(z,relative=False):
    early,later=pt.split_trials(z["trial"],BUDGET)
    mask=np.asarray(z["relative" if relative else "physical"],bool)
    good=early&mask
    pp=calibrate(z["psd"][good]);ok=later&mask&bool(pp is not None)
    out=dict(domain=z["domain"],person=z["p"],later=later,ok=ok,profile=pp,n_early=int(good.sum()),views={})
    if not ok.any():return out
    log=log_power(z["psd"][ok]);r=residual(log)
    fixed=band_feats(log,pp["background"],DEFAULT)
    corrected=band_feats(r,pp["oscillatory"],DEFAULT)
    personal=band_feats(r,pp["oscillatory"],pp["peaks"])
    out["views"]=dict(fixed_power=fixed,fixed_residual=corrected,personal_residual=personal,
        shared_personal=tuple(np.column_stack([x,y]) for x,y in zip(corrected,personal)))
    return out
def eligible(z,f):
    return f["ok"].any() and all((f["ok"]&(z["y"]==k)).sum()>=4 for k in (0,1,2))
def block(z,f,mode):
    m,h=f["views"][mode]
    return dict(domain=z["domain"],person=z["p"],y=z["y"][f["ok"]],motion=m,hand=h)
class Decoder:
    def __init__(self,records,mode):
        self.mode=mode;b=[block(z,f,mode) for z,f in records if eligible(z,f)]
        self.train_counts={d:sum(v["domain"]==d for v in b) for d in sorted({v["domain"] for v in b})}
        self.segments=sum(len(v["y"]) for v in b)
        if len(self.train_counts)<2:raise ValueError("Need two training domains")
        self.heads={}
        for k in ("motion","hand","target"):
            x,y,w,_=prior.stage_arrays(b,k);self.heads[k]=prior.fit(x,y,w)
        self.subtypes={}
        for k in (3,4,5,6):
            a=pt.subtype_arrays(b,k)
            if a is not None:self.subtypes[k]=prior.fit(*a)
    def score(self,f):
        ok=f["ok"];s=np.zeros((len(ok),3));s[:,1]=.5;u=np.zeros((len(ok),4))
        if ok.any():
            m,h=f["views"][self.mode]
            for j,k in enumerate(("motion","hand","target")):s[ok,j]=self.heads[k].predict_proba(m if k=="motion" else h)[:,1]
            for k,v in self.subtypes.items():u[ok,k-3]=v.predict_proba(h)[:,1]
        return s,u

def resolve(shared,personal,profile):
    """Only reliable individual bands can affect shared prediction; conflicts
    pull confidence toward neutral (never independently issue a command)."""
    a=.25*sum(profile["reliable"]) if profile is not None else 0.
    s,u=shared;p,v=personal
    blend=(1-a)*s+a*p;other=(1-a)*u+a*v
    conflict=np.abs(s-p)>.20
    if a>0:
        blend=np.where(conflict,.5+(blend-.5)*.5,blend)
        other=np.maximum(other,np.where(np.abs(u-v)>.20,np.maximum(u,v),0))
    return blend,other

def source_stability(records,mode="fixed_residual"):
    """Exploratory source-only class contrast audit, not a target-tuned mask.

    Report cross-person and per-domain signs. Non-stable does not prove a
    feature must be individualized; it may be noisy or protocol-confounded.
    """
    out={}
    b=[block(z,f,mode) for z,f in records if eligible(z,f)]
    for stage in ("motion","hand"):
        e=[];ds=[]
        for r in b:
            y=r["y"];x=r[stage]
            if stage=="motion":a=x[y>0];q=x[y==0]
            else:a=x[y==2];q=x[y==1]
            std=np.sqrt((a.var(0)+q.var(0))*.5)
            e.append((a.mean(0)-q.mean(0))/np.maximum(std,1e-8));ds.append(r["domain"])
        a=np.stack(e);ds=np.array(ds);sign=np.sign(a)
        means=np.stack([a[ds==d].mean(0) for d in np.unique(ds)])
        consensus=np.abs(sign.mean(0));mag=np.abs(a.mean(0))
        agree=(np.abs(np.sign(means).mean(0))==1)
        # 75% matching signs corresponds to signed consensus >= .5.
        shared=(consensus>=.5)&(mag>=.1)&agree
        out[stage]=dict(features=a.shape[1],shared_count=int(shared.sum()),domain_conflict_count=int((~agree).sum()),
                        median_abs_effect=float(np.median(mag)),mean_sign_consensus=float(consensus.mean()))
    return out

def profile_consistency(pairs):
    out={k:dict(both_reliable=0,within_1hz=0,within_2hz=0,abs_differences=[]) for k in ("mu","beta")}
    for a,b in pairs:
        if a is None or b is None:continue
        for j,k in enumerate(out):
            if not (a["reliable"][j] and b["reliable"][j]):continue
            d=abs(a["peaks"][j]-b["peaks"][j]);v=out[k]
            v["both_reliable"]+=1;v["within_1hz"]+=int(d<=1);v["within_2hz"]+=int(d<=2);v["abs_differences"].append(d)
    return out
