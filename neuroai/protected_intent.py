"""Selective residualization with independent band witnesses (offline only).

Protect measured central ERD contrasts, not an inferred causal neural source.
Training and personalization use historical / earlier whole trials only.
"""
from copy import copy
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import independent_intent as ii, orthogonal_intent as oi

STRENGTHS=(0.,.25,.5,.75,1.)
BANDS={"mu": np.array([16,21,26]), "beta": np.array([17,18,19,22,23,24,27,28,29])}
# All common-mode Mu/Beta log ratios are exactly preserved, including their signs.
ANCHORS={"mu":(16,), "beta":(17,18,19)}
BUDGET=20

def basis(columns):
    a=np.asarray(columns,float).reshape(-1,30).T
    if not a.shape[1]:return np.empty((30,0))
    u,s,_=np.linalg.svd(a,full_matrices=False)
    return u[:,s>1e-9*max(1.,s[0])]

def trial_partition(r,labels,first=10,limit=20):
    """Chronological annotated trials, invalid samples still consume the budget."""
    y=np.asarray(labels);a=np.zeros(len(y),bool);b=a.copy()
    for c in (0,1):
        seen=set()
        for i in np.flatnonzero(y==c):
            k=(r["record"][i],r["trial"][i])
            if k in seen:continue
            if len(seen)>=limit:break
            seen.add(k)
            q=(r["record"]==k[0])&(r["trial"]==k[1])
            if np.unique(y[q]).size!=1:raise ValueError("mixed trial labels")
            (a if len(seen)<=first else b)[q]=True
    return a,b

class Witness:
    """Independent band-only discriminant on standardized raw ERD coordinates."""
    def __init__(self,band):self.band=band;self.idx=BANDS[band]
    def fit(self,r,x,y):
        v=x[:,self.idx];w=ii.weights(r,np.isfinite(v).all(1),y);q=w>0
        if len(np.unique(y[q]))!=2:raise ValueError("no witness support")
        h=LogisticRegression(C=.025,max_iter=500,random_state=74).fit(v[q],y[q],sample_weight=w[q]*q.sum()/w[q].sum())
        self.direction=np.zeros(30);self.direction[self.idx]=h.coef_[0]
        self.bias=float(h.intercept_[0])
        return self
    def score(self,x):return x[:,self.idx]@self.direction[self.idx]+self.bias
    def dump(self):return dict(band=self.band,direction=self.direction.tolist(),bias=self.bias)

class ProtectedProjection(oi.Projector):
    def __init__(self):super().__init__("orth_erd")
    def fit(self,r,labels=None):
        super().fit(r,labels);y=r["y"] if labels is None else np.asarray(labels)
        x=self.raw(r)
        self.witnesses={k:Witness(k).fit(r,x,y) for k in BANDS}
        cols=[np.eye(30)[i] for inds in ANCHORS.values() for i in inds]
        cols.extend(h.direction for h in self.witnesses.values())
        self.U=basis(cols)
        return self
    def personal(self,r,y):
        """Additional directions only if independent early trial halves agree."""
        a,b=trial_partition(r,y);x=self.raw(r);valid=np.isfinite(x).all(1)
        cols=[v for v in self.U.T];accepted={}
        for band,idx in BANDS.items():
            def contrast(q):
                z=ii.subset(r,q);v,t,counts=oi.trial_means(z,x[q],y[q],10)
                if min(counts)<5:return None
                return v[t==1][:,idx].mean(0)-v[t==0][:,idx].mean(0)
            d,e=contrast(a&valid),contrast(b&valid)
            # Evaluate only residual directions not already protected.
            if d is not None and e is not None:
                u=np.zeros(30);v=np.zeros(30);u[idx]=d;v[idx]=e
                u-=self.U@(self.U.T@u);v-=self.U@(self.U.T@v)
                accept=np.linalg.norm(u)>1e-6 and np.linalg.norm(v)>1e-6 and u@v>=.5*np.linalg.norm(u)*np.linalg.norm(v)
                if accept:cols.append(u/np.linalg.norm(u))
                accepted[band]=bool(accept)
            else:accepted[band]=False
        p=copy(self);p.U=basis(cols)
        return p,accepted
    def transform(self,r):
        x=self.raw(r);n=(oi.sensor_features(r,"nuisance_shape")-self.nmean)/self.nscale
        delta=n@self.B
        safe=delta-(delta@self.U)@self.U.T
        return x-self.strength*safe
    def dump(self):
        return dict(**super().dump(),protected_basis=self.U.tolist(),
                    witnesses={k:v.dump() for k,v in self.witnesses.items()})

class ProtectedDetector(oi.Detector):
    def __init__(self,strength):
        if strength not in STRENGTHS:raise ValueError("unknown strength")
        super().__init__("protected");self.strength=strength
    def fit(self,r,labels=None,projection=None):
        y=r["y"] if labels is None else np.asarray(labels)
        self.projector=copy(projection) if projection is not None else ProtectedProjection().fit(r,y)
        self.projector.strength=self.strength
        x=self.raw(r);w=ii.weights(r,np.isfinite(x).all(1),y);q=w>0
        if len(np.unique(y[q]))!=2:raise ValueError("missing classes")
        self.scaler=StandardScaler().fit(x[q],sample_weight=w[q])
        h=LogisticRegression(C=.025,max_iter=500,random_state=74).fit(self.scaler.transform(x[q]),y[q],sample_weight=w[q]*q.sum()/w[q].sum())
        self.coef=h.coef_[0].copy();self.bias=float(h.intercept_[0])
        return self
    def personal(self,r,y):
        h=copy(self);h.projector,accepted=self.projector.personal(r,y);return h,accepted

def train_grid(r,labels=None):
    p=ProtectedProjection().fit(r,labels)
    return {s:ProtectedDetector(s).fit(r,labels,p) for s in STRENGTHS}

def choose(grid,cal,labels=None):
    """Use ONLY 10+10 earliest annotated trials/class; never later evaluation.

    Compare frozen shared heads adapted on first half on held calibration half.
    Select the largest strength with nondecreasing matched AUC and lower
    nuisance correlation on validation negatives; otherwise abstain from removal.
    Personal witness directions are added only after this selection.
    """
    y=cal["y"] if labels is None else np.asarray(labels)
    a,b=trial_partition(cal,y)
    fit=ii.subset(cal,a);valid=ii.subset(cal,b);valid["y"]=y[b]
    vals={};chosen=0.
    for s,h in grid.items():
        prof,counts=h.adapt(fit,10,y[a])
        score=h.score(valid,prof)
        auc=ii.matched_auc(valid,score)
        _,_,val_counts=oi.trial_means(valid,h.vectors(valid),y[b],10)
        dep=oi.nuisance_dependence(valid,h.projector)
        vals[str(s)]=dict(auc=auc["auc"],coverage=auc["coverage"],counts=counts,validation_counts=val_counts,adapted=prof is not None,dependence=dep)
    base=vals["0.0"]
    for s in STRENGTHS[1:]:
        v=vals[str(s)];d=v["dependence"]
        if (base["adapted"] and v["adapted"] and base["auc"] is not None and v["auc"] is not None
            and min(v["validation_counts"])>=6 and min(base["validation_counts"])>=6
            and v["coverage"]>=.75 and base["coverage"]>=.75 and v["auc"]>=base["auc"]
            and d["before"] is not None and d["after"]<d["before"]):
            chosen=s
    h=grid[chosen]
    # Directions use the two early halves as a stability check. They may
    # change the projection, so report them as a distinct exploratory arm.
    return h,dict(strength=chosen,validation=vals)

def invariant(r,p):
    x=p.raw(r);z=p.transform(r);q=np.isfinite(x).all(1)&np.isfinite(z).all(1)
    if not q.any():return dict(windows=0,max_anchor_error=None,max_witness_error={})
    idx=[i for v in ANCHORS.values() for i in v]
    err={k:float(np.max(np.abs(h.score(x[q])-h.score(z[q])))) for k,h in p.witnesses.items()}
    return dict(windows=int(q.sum()),max_anchor_error=float(np.max(np.abs(x[q][:,idx]-z[q][:,idx]))),max_witness_error=err)
