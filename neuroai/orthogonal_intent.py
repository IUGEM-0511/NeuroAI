"""v7.3 offline motor evidence residualization and early whole-trial calibration.

A statistical projection of measured EEG features is not source localization or
causal isolation of neural generators. Missing physical channels fail closed.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import independent_intent as ii

MODES=("shape","shape_erd","orth_shape","orth_erd","orth_erd_half")
ORTH=("orth_shape","orth_erd","orth_erd_half")
BUDGETS=(0,5,10,20)  # per class, whole trials
SEEDS=(73001,73002,73003)
RIDGE=.10
PRIOR=8.0

def spectral_shape(x):
    """Per-channel log-band contrasts remove constant multiplicative gain.

    These are relative spectral shapes, not event-related desynchronization.
    """
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[2]!=5:raise ValueError("expected five log-band powers")
    return x-x.mean(axis=-1,keepdims=True)

def sensor_features(r,mode):
    p=np.asarray(r["power"],float)
    if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("physical seven-channel schema")
    c=p[:,:3]
    shape=ii.central(spectral_shape(c))
    if mode in ("shape","orth_shape"):return shape
    if mode in ("shape_erd","orth_erd","orth_erd_half"):
        return np.c_[shape,ii.central(c-r["reference"][:,:3])]
    if mode=="nuisance_shape":return spectral_shape(p[:,3:]).reshape(len(p),20)
    return ii.features(r,mode)

def within_center(r,x,n,q,w):
    """Within recorded run/phase, with matched negative training support."""
    a=[];b=[];weights=[]
    for g in ii.groups(r,q):
        if g.sum()<3:continue
        wg=w[g]
        if wg.sum()<=0:continue
        a.append(x[g]-np.average(x[g],axis=0,weights=wg))
        b.append(n[g]-np.average(n[g],axis=0,weights=wg))
        weights.append(wg)
    if not a:raise ValueError("no recorded negative strata")
    return np.concatenate(a),np.concatenate(b),np.concatenate(weights)

class Projector:
    """Fit only nonmotor windows from shared-training participants.

    Regularized within-run nuisance association removal. Ridge and half
    strength are deliberately approximate, unlike an exact null-space claim.
    """
    def __init__(self,mode):
        if mode not in ORTH:raise ValueError("orthogonal mode")
        self.mode=mode
        self.strength=.5 if mode=="orth_erd_half" else 1.
    def fit(self,r,labels=None):
        y=r["y"] if labels is None else np.asarray(labels)
        x=sensor_features(r,self.mode);n=sensor_features(r,"nuisance_shape")
        finite=np.isfinite(x).all(1)&np.isfinite(n).all(1)
        w=ii.weights(r,finite,y);q=(y==0)&(w>0)
        if q.sum()<20:raise ValueError("not enough matched negative support")
        xc,nc,v=within_center(r,x,n,q,w);v=v/v.sum()
        self.xmean=np.average(x[q],axis=0,weights=w[q])
        self.nmean=np.average(n[q],axis=0,weights=w[q])
        self.xscale=np.maximum(np.sqrt(np.einsum("i,ij,ij->j",v,xc,xc)),.05)
        self.nscale=np.maximum(np.sqrt(np.einsum("i,ij,ij->j",v,nc,nc)),.05)
        X=xc/self.xscale;N=nc/self.nscale
        self.B=np.linalg.solve((N.T*v)@N+RIDGE*np.eye(N.shape[1]),(N.T*v)@X)
        return self
    def raw(self,r):
        return (sensor_features(r,self.mode)-self.xmean)/self.xscale
    def transform(self,r):
        x=self.raw(r)
        n=(sensor_features(r,"nuisance_shape")-self.nmean)/self.nscale
        return x-self.strength*n@self.B
    def dump(self):
        return dict(mode=self.mode,strength=self.strength,ridge=RIDGE,xmean=self.xmean.tolist(),nmean=self.nmean.tolist(),
                    xscale=self.xscale.tolist(),nscale=self.nscale.tolist(),coef=self.B.tolist())

def trial_means(r,x,labels,budget):
    """First budget annotated trials per class; invalid trials count toward budget."""
    y=np.asarray(labels);valid=np.isfinite(x).all(1)
    values=[];targets=[];counts=[]
    for c in (0,1):
        seen=set();n=0
        for i in np.flatnonzero(y==c):
            k=(r["record"][i],r["trial"][i])
            if k in seen:continue
            if len(seen)>=budget:break
            seen.add(k)
            z=(r["record"]==k[0])&(r["trial"]==k[1])
            if np.unique(y[z]).size!=1:raise ValueError("mixed whole-trial label")
            q=z&valid
            if q.any():
                values.append(x[q].mean(axis=0));targets.append(c);n+=1
        counts.append(n)
    return np.asarray(values),np.asarray(targets),counts

class Detector:
    def __init__(self,mode):self.mode=mode;self.projector=None
    def raw(self,r):
        return self.projector.transform(r) if self.projector is not None else sensor_features(r,self.mode)
    def fit(self,r,labels=None):
        y=r["y"] if labels is None else np.asarray(labels)
        if self.mode in ORTH:self.projector=Projector(self.mode).fit(r,y)
        x=self.raw(r);w=ii.weights(r,np.isfinite(x).all(1),y);q=w>0
        if len(np.unique(y[q]))!=2:raise ValueError("missing shared training classes")
        self.scaler=StandardScaler().fit(x[q],sample_weight=w[q])
        clf=LogisticRegression(C=.025,max_iter=500,random_state=73).fit(self.scaler.transform(x[q]),y[q],sample_weight=w[q]*q.sum()/w[q].sum())
        self.coef=clf.coef_[0].copy();self.bias=float(clf.intercept_[0])
        return self
    def vectors(self,r):
        x=self.raw(r);q=np.isfinite(x).all(1);z=np.full_like(x,np.nan)
        if q.any():z[q]=self.scaler.transform(x[q])
        return z
    def adapt(self,r,budget,labels=None,local=False):
        if budget not in BUDGETS:raise ValueError("predeclared calibration budget")
        if budget==0:return None,[0,0]
        y=r["y"] if labels is None else np.asarray(labels)
        x,t,counts=trial_means(r,self.vectors(r),y,budget)
        if min(counts)<max(3,int(np.ceil(.6*budget))):
            return None,counts  # shared fallback, never silently use more trials
        x=np.c_[x,np.ones(len(x))]
        prior=np.r_[self.coef,self.bias] if not local else np.zeros(x.shape[1])
        # Balanced whole-trial loss, L2 prior anchored at the frozen shared head.
        w=np.array([budget/counts[c] for c in t])
        penalty=np.r_[np.full(x.shape[1]-1,PRIOR),2.]
        def obj(b):
            z=x@b;d=b-prior
            return float(np.sum(w*(np.logaddexp(0,z)-t*z))+.5*np.sum(penalty*d*d)),x.T@(w*(expit(z)-t))+penalty*d
        res=minimize(obj,prior,jac=True,method="L-BFGS-B",options={"maxiter":150})
        return (res.x if res.success and np.isfinite(res.x).all() else None),counts
    def score(self,r,profile=None):
        z=self.vectors(r);q=np.isfinite(z).all(1);out=np.full(len(z),np.nan)
        b=np.r_[self.coef,self.bias] if profile is None else np.asarray(profile)
        if q.any():out[q]=expit(z[q]@b[:-1]+b[-1])
        return out
    def dump(self):
        return dict(mode=self.mode,mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),coef=self.coef.tolist(),
                    bias=self.bias,projector=None if self.projector is None else self.projector.dump())

def nuisance_dependence(r,projector):
    """Descriptive held negative-only cross-correlation, fixed training scales.

    Report matched-stratum correlations before/after; this audit performs no fitting.
    """
    x=projector.raw(r);z=projector.transform(r);n=sensor_features(r,"nuisance_shape")
    q=(r["y"]==0)&np.isfinite(x).all(1)&np.isfinite(z).all(1)&np.isfinite(n).all(1)
    people={}
    for g in ii.groups(r,q):
        if g.sum()<5:continue
        def corr(a,b):
            a=a-a.mean(0);b=b-b.mean(0)
            aa=np.linalg.norm(a,axis=0);bb=np.linalg.norm(b,axis=0)
            den=aa[:,None]*bb[None,:];c=np.divide(a.T@b,den,out=np.zeros_like(den),where=den>1e-10)
            return float(np.sqrt(np.mean(c*c)))
        k=f'{r["domain"][g][0]}:{r["person"][g][0]}'
        people.setdefault(k,[]).append((corr(x[g],n[g]),corr(z[g],n[g])))
    if not people:return dict(before=None,after=None,people=0,reduced=0)
    p=np.array([np.mean(a,axis=0) for a in people.values()])
    return dict(before=float(p[:,0].mean()),after=float(p[:,1].mean()),people=len(p),reduced=int((p[:,1]<p[:,0]).sum()))

def erd_preservation(r,projector):
    """Matched motor/nonmotor difference of central common-mode log-ratios.
    Convert projected standardized features back to the original log scale.
    Observational effect, not proof of cortical ERD source or wanted intention.
    """
    if projector.mode=="orth_shape":return dict(available=False,reason="no event reference")
    x=projector.raw(r)[:,15:20]*projector.xscale[15:20]
    z=projector.transform(r)[:,15:20]*projector.xscale[15:20]
    q=np.isfinite(x).all(1)&np.isfinite(z).all(1)
    people={}
    for g in ii.groups(r,q):
        a=g&(r["y"]==1);b=g&(r["y"]==0)
        if min(a.sum(),b.sum())<3:continue
        k=f'{r["domain"][g][0]}:{r["person"][g][0]}'
        people.setdefault(k,[]).append(np.stack([x[a].mean(0)-x[b].mean(0),z[a].mean(0)-z[b].mean(0)]))
    if not people:return dict(available=False,reason="no matched support")
    v=np.stack([np.mean(a,axis=0) for a in people.values()])
    return dict(available=True,people=len(v),bands=["6-8","8-12","12-16","16-24","24-30"],
                before=v[:,0].mean(0).tolist(),after=v[:,1].mean(0).tolist(),
                absolute_effect_before=np.abs(v[:,0]).mean(0).tolist(),absolute_effect_after=np.abs(v[:,1]).mean(0).tolist(),
                sign_agree=(np.sign(v[:,0])==np.sign(v[:,1])).sum(0).tolist())

def paired_effect(metrics,a,b,reverse=False):
    """Paired person bootstrap, descriptive on small replay cohorts."""
    x=metrics[a]["person_auc"];y=metrics[b]["person_auc"]
    if set(x)!=set(y) or not x:return dict(mean=None,ci95=None,people=0,positive=0)
    d=np.asarray([x[k]-(max(y[k],1-y[k]) if reverse else y[k]) for k in sorted(x)])
    rng=np.random.default_rng(7304);boot=rng.choice(d,(4000,len(d)),replace=True).mean(1)
    return dict(mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),people=len(d),positive=int((d>0).sum()))

def gate(metrics,actual,controls,dependence,independent_identical_randomized=False):
    """No hardware risk evaluation based on discrimination alone."""
    contrast=ii.qualify(metrics,actual,controls,2)
    effects={k:paired_effect(metrics,actual,k,True) for k in controls if k in metrics and actual in metrics}
    stable=bool(contrast and all(v["ci95"] is not None and v["ci95"][0]>0 and v["positive"]>=2*v["people"]/3 for v in effects.values()))
    dep=bool(dependence["before"] is not None and dependence["after"]<dependence["before"] and dependence["reduced"]>=2*dependence["people"]/3)
    return dict(discrimination=stable,nuisance_reduced=dep,identical_randomized=independent_identical_randomized is True,
                qualified=bool(stable and dep and independent_identical_randomized is True),paired_controls=effects)
