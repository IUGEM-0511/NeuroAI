"""Offline v7.7 relative EEG support, distinct from device attribution.

Additive log-band offsets model multiplicative power changes only. They do
not model montage, artifacts, nonlinear responses, or prove device causality.
Relative support does not authorize a motor command. Physical screening remains
upstream; missing channels are never imputed.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import independent_intent as ii,coexistence as co

MODES=("shape","double")
ALL_MODES=("absolute",*MODES)
BUDGETS=(5,10,20)
MAX_DISAGREEMENT=1.5
MAX_SHIFT=2.0
PRIOR=20.

def relative_power(r,mode):
    p=np.asarray(r["power"],float)
    if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("seven physical channels; five bands")
    # Reject incomplete vectors for both arms: double-centering must not
    # create apparently observed channels by nanmean imputation.
    q=np.isfinite(p).all((1,2));z=np.full_like(p,np.nan)
    if mode=="absolute":
        z[q]=p[q];return z
    v=p[q]-p[q].mean(2,keepdims=True)
    if mode=="double":v=v-v.mean(1,keepdims=True)
    elif mode!="shape":raise ValueError("relative mode")
    z[q]=v
    return z

def features(r,mode,kind="state"):
    p=relative_power(r,mode);c=p[:,:3]
    if kind=="state":return np.c_[ii.central(c),p[:,3:].reshape(len(p),20)]
    if kind=="motor":
        # Mu and Beta selective central, lateral, midline and central-vs-rest
        # contrasts. Relative spectral shapes, NOT task-baseline ERD/ERS.
        a=np.c_[ii.central(c),c.mean(1)-p[:,3:].mean(1)].reshape(len(p),4,5)
        return a[:,:,1:].reshape(len(p),16)
    if kind=="nuisance":return p[:,3:].reshape(len(p),20)
    raise ValueError("kind")

def weighted_binary(r,x,forenzo=False,annotation=None):
    if forenzo:
        y,w,groups=co.balanced(r,x)
        w=w.copy();w[y==0]*=2
        return (y!=0).astype(int),w,groups
    y=np.asarray(r["y"] if annotation is None else annotation,int)
    if not np.isin(y,[0,1]).all():raise ValueError("binary label")
    w=ii.weights(r,np.isfinite(x).all(1),y)
    return y,w,[]

def trial_rows(r,z,y,budget,classes):
    """First whole annotated trials in earlier partition only; invalid consumes budget."""
    if budget not in BUDGETS:raise ValueError("budget")
    if len(np.unique(r["person"]))!=1 or len(np.unique(r["domain"]))!=1:raise ValueError("one calibration participant/domain")
    y=np.asarray(y);z=np.asarray(z);v=[];c=[];counts=[]
    if not np.isin(y,np.arange(classes)).all() or y.shape!=(len(z),):raise ValueError("calibration labels")
    for k in range(classes):
        seen=set();n=0
        for i in np.flatnonzero(y==k):
            key=(r["record"][i],r["trial"][i])
            if key in seen:continue
            if len(seen)>=budget:break
            seen.add(key)
            a=(r["record"]==key[0])&(r["trial"]==key[1])
            if np.unique(y[a]).size!=1:raise ValueError("mixed whole-trial labels")
            a&=np.isfinite(z).all(1)
            if a.any():v.append(z[a].mean(0));c.append(k);n+=1
        counts.append(n)
    return np.asarray(v).reshape(-1,z.shape[1]),np.asarray(c,int),counts

class RelativeSupport:
    """EEG-only state/motor probability and independent empirical support guard.

    Two arms: per-channel spectral shape and double-centered shape. Binary arm
    uses equal source-domain weight and optional matched MI-vs-MIOSA penalty.
    No exact device-invariant or causal source-separation claim.
    """
    def __init__(self,mode="shape",kind="state",strength=0.):
        if mode not in ALL_MODES or kind not in ("state","motor","nuisance") or strength not in (0.,1.,4.):raise ValueError("arm")
        if kind!="motor" and strength:raise ValueError("invariance is a motor-head ablation only")
        self.mode=mode;self.kind=kind;self.strength=float(strength);self.classes=3 if kind=="state" else 2;self.cut=None
    def fit(self,forenzo,historical=()):
        x=features(forenzo,self.mode,self.kind)
        if self.kind=="state":
            y,w,g=co.balanced(forenzo,x)
            if historical:raise ValueError("do not relabel foreign tasks as OSA/MIOSA")
        else:y,w,g=weighted_binary(forenzo,x,True)
        parts=[(x,y,w)];fit_people={(str(d),int(p)) for d,p in zip(forenzo["domain"],forenzo["person"])}
        for r in historical:
            if np.unique(r["domain"]).size!=1:raise ValueError("one domain per source")
            h=features(r,self.mode,self.kind);a,b,_=weighted_binary(r,h)
            parts.append((h,a,b));fit_people.update((str(d),int(p)) for d,p in zip(r["domain"],r["person"]))
        self.fit_people=frozenset(fit_people);self.cut=None
        if any(w.sum()<=0 for _,_,w in parts):raise ValueError("no valid source support")
        X=np.concatenate([a[b>0] for a,_,b in parts]);Y=np.concatenate([a[b>0] for _,a,b in parts])
        W=np.concatenate([b[b>0]/b.sum()/len(parts) for _,_,b in parts]);W*=len(W)
        if len(np.unique(Y))!=self.classes:raise ValueError("missing source class")
        self.scaler=StandardScaler().fit(X,sample_weight=W);z=self.scaler.transform(X)
        self.center=np.asarray([np.average(z[Y==k],axis=0,weights=W[Y==k]) for k in range(self.classes)])
        self.var=np.asarray([np.maximum(np.average((z[Y==k]-self.center[k])**2,axis=0,weights=W[Y==k]),.15) for k in range(self.classes)])
        if self.kind=="state":
            self.clf=LogisticRegression(C=.025,max_iter=500,random_state=77).fit(z,Y,sample_weight=W)
        else:
            D=[];pids=[]
            for a in g:
                v=self.scaler.transform(x[a&(forenzo["task"]=="MIOSA")]).mean(0)-self.scaler.transform(x[a&(forenzo["task"]=="MI")]).mean(0)
                D.append(v);pids.append(int(forenzo["person"][np.flatnonzero(a)[0]]))
            D=np.asarray(D);pids=np.asarray(pids)
            M=np.mean([D[pids==p].T@D[pids==p]/(pids==p).sum() for p in np.unique(pids)],axis=0)
            Z=np.c_[z,np.ones(len(z))];P=np.eye(Z.shape[1])*8;P[-1,-1]=2
            P[:-1,:-1]+=self.strength*len(Y)*M
            def obj(b):
                v=Z@b
                return float(np.sum(W*(np.logaddexp(0,v)-Y*v))+.5*b@P@b),Z.T@(W*(expit(v)-Y))+P@b
            res=minimize(obj,np.zeros(Z.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500})
            if not res.success or not np.isfinite(res.x).all():raise ValueError("binary optimization")
            self.coef=res.x
        return self
    def vectors(self,r):return (features(r,self.mode,self.kind)-self.scaler.mean_)/self.scaler.scale_
    def raw(self,r,profile=None):
        z=self.vectors(r);q=np.isfinite(z).all(1);prob=np.full((len(z),self.classes),np.nan);dist=prob.copy()
        if profile is not None:
            shift=np.asarray(profile["shift"],float)
            if shift.shape!=(z.shape[1],) or not np.isfinite(shift).all() or (np.abs(shift)>MAX_SHIFT).any():raise ValueError("invalid profile")
            z=z-shift
        if q.any():
            if self.kind=="state":prob[q]=self.clf.predict_proba(z[q])
            else:
                b=self.coef if profile is None or profile.get("coef") is None else np.asarray(profile["coef"],float)
                if b.shape!=self.coef.shape or not np.isfinite(b).all():raise ValueError("invalid local coefficients")
                a=expit(z[q]@b[:-1]+b[-1]);prob[q]=np.c_[1-a,a]
            dist[q]=np.mean((z[q,None,:]-self.center[None,:,:])**2/self.var[None,:,:],axis=2)
        return prob,dist
    def calibrate(self,collections):
        """Frozen distance thresholds from disjoint people; no coverage guarantee.
        Empirical worst-person 90th distance; fixed confidence floors.
        """
        self.cut=None;values=[[] for _ in range(self.classes)];seen=set()
        for r,y in collections:
            y=np.asarray(y)
            if y.shape!=(len(r["power"]),) or not np.isin(y,np.arange(self.classes)).all():raise ValueError("calibration labels")
            prob,dist=self.raw(r)
            for d in np.unique(r["domain"]):
                for p in np.unique(r["person"][r["domain"]==d]):
                    key=(str(d),int(p))
                    if key in self.fit_people or key in seen:raise ValueError("overlapping calibration participant")
                    seen.add(key)
                    for k in range(self.classes):
                        a=(r["domain"]==d)&(r["person"]==p)&(y==k)&np.isfinite(dist[:,k])&np.isfinite(prob[:,k])
                        if a.sum()<8:return False
                        values[k].append(float(np.quantile(dist[a,k],.90)))
        if len(seen)<2 or not all(values):return False
        self.cut=np.array([max(v) for v in values])
        return True
    def route(self,r,profile=None):
        prob,dist=self.raw(r,profile);supported=np.zeros_like(prob,dtype=bool)
        if self.cut is not None:
            supported=(dist<=self.cut[None,:])&(prob>=(.34 if self.classes==3 else .55))
        out=np.full(len(prob),-1,int);q=supported.sum(1)==1;out[q]=supported[q].argmax(1)
        return out,prob,dist
    def profile(self,r,y,budget,local_motor=False):
        """Separate earlier labeled trial calibration; all states required.
        Estimate common translation only when class shifts agree. Single
        positive-anchor profile is a coverage probe, never a route profile.
        """
        v,t,counts=trial_rows(r,self.vectors(r),y,budget,self.classes)
        min_count=max(3,int(np.ceil(.6*budget)))
        info=dict(counts=counts,accepted=False,disagreement=None,shift_rms=None,reason="insufficient distinct classes")
        if min(counts)<min_count:return None,info
        delta=np.asarray([v[t==k].mean(0)-self.center[k] for k in range(self.classes)])
        disagreement=max(float(np.sqrt(np.mean((a-b)**2))) for a in delta for b in delta)
        info["disagreement"]=disagreement
        if disagreement>MAX_DISAGREEMENT:
            info["reason"]="class-specific offset disagreement";return None,info
        shift=np.clip(delta.mean(0),-MAX_SHIFT,MAX_SHIFT)*min(counts)/(min(counts)+PRIOR)
        info.update(accepted=True,shift_rms=float(np.sqrt(np.mean(shift**2))),reason="common shift only")
        profile=dict(shift=shift,coef=None)
        if local_motor and self.kind=="motor":
            Z=np.c_[v-shift,np.ones(len(v))];prior=self.coef;w=np.array([budget/counts[k] for k in t]);P=np.r_[np.full(len(prior)-1,16.),4.]
            def obj(b):
                a=Z@b;d=b-prior
                return float(np.sum(w*(np.logaddexp(0,a)-t*a))+.5*np.sum(P*d*d)),Z.T@(w*(expit(a)-t))+P*d
            res=minimize(obj,prior,jac=True,method="L-BFGS-B")
            if res.success and np.isfinite(res.x).all():profile["coef"]=res.x;info["reason"]="common shift and anchored motor head"
        return profile,info
    def positive_probe(self,earlier,held,budget):
        """Single-class anchor: distances only, no profile exposed for routing."""
        if self.classes!=2 or self.kind!="motor":raise ValueError("binary motor probe")
        if not (np.asarray(earlier["y"])==1).all():raise ValueError("positive-only input")
        if np.intersect1d(earlier["record"],held["record"]).size or len(np.unique(earlier["person"]))!=1 or not np.array_equal(np.unique(earlier["person"]),np.unique(held["person"])) or not np.array_equal(np.unique(earlier["domain"]),np.unique(held["domain"])):raise ValueError("positive probe requires independent records from one person/domain")
        v,t,counts=trial_rows(earlier,self.vectors(earlier),earlier["y"],budget,2)
        if counts[1]<max(3,int(np.ceil(.6*budget))) or self.cut is None:return None,counts
        shift=np.clip(v[t==1].mean(0)-self.center[1],-MAX_SHIFT,MAX_SHIFT)*counts[1]/(counts[1]+PRIOR)
        _,dist=self.raw(held,dict(shift=shift))
        return np.isfinite(dist[:,1])&(dist[:,1]<=self.cut[1]),counts
    def dump(self):
        return dict(mode=self.mode,kind=self.kind,strength=self.strength,mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),
            center=self.center.tolist(),var=self.var.tolist(),cut=None if self.cut is None else self.cut.tolist(),
            coef=self.clf.coef_.tolist() if self.kind=="state" else self.coef.tolist(),intercept=self.clf.intercept_.tolist() if self.kind=="state" else None)

def discordance(absolute_dist,absolute_cut,relative_dist,relative_cut):
    """Evidence diagnostics, not device-ID/unknown-cognition ground truth."""
    a=np.asarray(absolute_dist,float);r=np.asarray(relative_dist,float)
    ac=np.asarray(absolute_cut,float);rc=np.asarray(relative_cut,float)
    if a.shape!=r.shape or a.ndim!=2 or ac.shape!=(a.shape[1],) or rc.shape!=ac.shape:raise ValueError("support shapes")
    valid=np.isfinite(a).all(1)&np.isfinite(r).all(1)
    a_ok=(a<=ac).any(1);r_ok=(r<=rc).any(1)
    d=np.full(len(a),"invalid",dtype="<U24")
    d[valid&a_ok&r_ok]="both_supported"
    d[valid&~a_ok&r_ok]="offset_compatible"
    d[valid&a_ok&~r_ok]="relative_disagreement"
    d[valid&~a_ok&~r_ok]="both_unsupported"
    return d
