"""v7.6 offline motor/cognition coexistence research.

MI, OSA, and MIOSA are annotations, not causal source labels. Training contrasts
involve separate task runs. Neither this model nor an empirical support score
authorizes a device command. Inference consumes physical EEG features only.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import independent_intent as ii, orthogonal_intent as oi

STATES=("OSA","MI","MIOSA")
MODES=("specific","shape","relative","mu_beta")
STRENGTHS=(0.,1.,4.)
BUDGET=10

def features(r,mode):
    if mode=="mu_beta":
        # Independent physical Mu/Beta anchors, not a source reconstruction.
        p=np.asarray(r["power"],float)
        if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("physical seven-channel schema")
        return ii.central(p[:,:3]).reshape(len(p),3,5)[:,:,1:5].reshape(len(p),12)
    if mode=="specific":
        p=np.asarray(r["power"],float)
        if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("physical seven-channel schema")
        c=p[:,:3]
        return np.c_[ii.central(c),c.mean(1)-p[:,3:].mean(1)]
    if mode=="shape":return oi.sensor_features(r,mode)
    if mode=="relative":
        p=np.asarray(r["power"],float);ref=np.asarray(r.get("reference",np.full_like(p,np.nan)),float)
        if p.ndim!=3 or p.shape[1:]!=(7,5) or ref.shape!=p.shape:raise ValueError("physical seven-channel schema")
        return ii.central(p[:,:3]-ref[:,:3])
    if mode=="state":
        p=np.asarray(r["power"],float)
        if p.ndim!=3 or p.shape[1:]!=(7,5):raise ValueError("physical seven-channel schema")
        return np.c_[ii.central(p[:,:3]),oi.spectral_shape(p[:,3:]).reshape(len(p),20)]
    raise ValueError("feature mode")

def labels(r):
    task=np.asarray(r["task"])
    if not np.isin(task,STATES).all():raise ValueError("unknown training annotation")
    y=np.array([STATES.index(k) for k in task])
    if not np.array_equal(y!=0,np.asarray(r["y"])==1):raise ValueError("annotation mismatch")
    return y

def cells(r,q):
    """Complete person/date/target cells with all three annotated states."""
    for p in np.unique(r["person"][q]):
        for s in np.unique(r["session"][q&(r["person"]==p)]):
            for t in np.unique(r["target"][q&(r["person"]==p)&(r["session"]==s)]):
                a=q&(r["person"]==p)&(r["session"]==s)&(r["target"]==t)
                if all((a&(r["task"]==k)).sum()>=3 for k in STATES):yield a

def balanced(r,x):
    y=labels(r);q=np.isfinite(x).all(1);w=np.zeros(len(y));groups=list(cells(r,q))
    if not groups:raise ValueError("no complete condition cells")
    people={int(r["person"][np.flatnonzero(a)[0]]) for a in groups}
    if len(people)<2:raise ValueError("at least two independent training people")
    for p in people:
        g=[a for a in groups if np.all(r["person"][a]==p)]
        for a in g:
            for c in range(3):
                z=a&(y==c);w[z]=1/(len(people)*len(g)*3*z.sum())
    return y,w,groups

class Motor:
    """Shrinkage logistic head with optional paired MI/MIOSA invariance penalty.

    Penalty on projected within-person/day/target condition mean differences
    is a statistical ablation. Strong invariance may remove real physiology.
    """
    def __init__(self,mode="specific",strength=0.):
        if mode not in MODES or strength not in STRENGTHS:raise ValueError("predeclared motor arm")
        self.mode=mode;self.strength=strength
    def fit(self,r):
        x=features(r,self.mode);y,w,groups=balanced(r,x);q=w>0
        self.scaler=StandardScaler().fit(x[q],sample_weight=w[q])
        z=self.scaler.transform(x[q]);X=np.c_[z,np.ones(len(z))]
        wt=w[q]*q.sum();wt[y[q]==0]*=2;wt/=wt.sum()/q.sum()
        contrast=[];pids=[]
        for a in groups:
            contrast.append(self.scaler.transform(x[a&(y==2)]).mean(0)-self.scaler.transform(x[a&(y==1)]).mean(0))
            pids.append(int(r["person"][np.flatnonzero(a)[0]]))
        delta=np.asarray(contrast);pids=np.asarray(pids)
        # equal participant weighting, normalized to the average loss scale.
        M=np.mean([delta[pids==p].T@delta[pids==p]/(pids==p).sum() for p in np.unique(pids)],axis=0)
        penalty=np.eye(X.shape[1])*8.;penalty[-1,-1]=2.
        penalty[:-1,:-1]+=self.strength*q.sum()*M
        def objective(b):
            v=X@b;target=y[q]!=0
            return float(np.sum(wt*(np.logaddexp(0,v)-target*v))+.5*b@penalty@b),X.T@(wt*(expit(v)-target))+penalty@b
        res=minimize(objective,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        if not res.success or not np.isfinite(res.x).all():raise ValueError("motor optimization")
        self.coef=res.x;return self
    def vectors(self,r):return (features(r,self.mode)-self.scaler.mean_)/self.scaler.scale_
    def adapt(self,r,budget=BUDGET):
        """Historical user date only: first ten annotated trials per state.
        Missing trials consume the budget. Adapt the motor head, not the gate.
        """
        if budget not in (5,10,20):raise ValueError("budget")
        if len(np.unique(r["person"]))!=1:raise ValueError("one calibration person")
        x=self.vectors(r);y=labels(r);v=[];c=[];counts=[]
        for k in range(3):
            seen=set();n=0
            for i in np.flatnonzero(y==k):
                key=(r["record"][i],r["trial"][i])
                if key in seen:continue
                if len(seen)>=budget:break
                seen.add(key)
                a=(r["record"]==key[0])&(r["trial"]==key[1])
                if np.unique(y[a]).size!=1:raise ValueError("inconsistent whole trial")
                a&=np.isfinite(x).all(1)
                if a.any():v.append(x[a].mean(0));c.append(k);n+=1
            counts.append(n)
        if min(counts)<max(3,int(np.ceil(.6*budget))):return None,counts
        X=np.c_[v,np.ones(len(v))];c=np.asarray(c);prior=self.coef
        wt=np.array([(2 if k==0 else 1)*budget/counts[k] for k in c])
        penalty=np.r_[np.full(X.shape[1]-1,16.),4.]
        def obj(b):
            z=X@b;d=b-prior
            return float(np.sum(wt*(np.logaddexp(0,z)-(c!=0)*z))+.5*np.sum(penalty*d*d)),X.T@(wt*(expit(z)-(c!=0)))+penalty*d
        res=minimize(obj,prior,jac=True,method="L-BFGS-B")
        return (res.x if res.success and np.isfinite(res.x).all() else None),counts
    def score(self,r,profile=None):
        z=self.vectors(r);q=np.isfinite(z).all(1);out=np.full(len(z),np.nan)
        b=self.coef if profile is None else np.asarray(profile)
        if b.shape!=self.coef.shape or not np.isfinite(b).all():raise ValueError("profile")
        out[q]=expit(z[q]@b[:-1]+b[-1]);return out
    def dump(self):
        return dict(mode=self.mode,strength=self.strength,mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),coef=self.coef.tolist())

class StateSupport:
    """Independent three-state EEG classifier + empirical held-person support.

    Per-state distance and probability cutoffs are calibrated on other people,
    not test labels. Not conformal coverage: trials within runs are dependent.
    Empty or ambiguous accepted state sets mean UNKNOWN (return -1).
    """
    def fit(self,r):
        x=features(r,"state");y,w,_=balanced(r,x);q=w>0
        self.people=frozenset(map(int,r["person"][q]))
        self.scaler=StandardScaler().fit(x[q],sample_weight=w[q])
        z=self.scaler.transform(x[q]);self.clf=LogisticRegression(C=.025,max_iter=500,random_state=76).fit(z,y[q],sample_weight=w[q]*q.sum())
        self.center=[];self.var=[]
        for k in range(3):
            a=y[q]==k;mean=np.average(z[a],axis=0,weights=w[q][a])
            self.center.append(mean);self.var.append(np.maximum(np.average((z[a]-mean)**2,axis=0,weights=w[q][a]),.15))
        self.center=np.asarray(self.center);self.var=np.asarray(self.var);self.cut=None
        return self
    def raw(self,r):
        x=features(r,"state");q=np.isfinite(x).all(1);prob=np.full((len(x),3),np.nan);dist=prob.copy()
        if q.any():
            z=self.scaler.transform(x[q]);prob[q]=self.clf.predict_proba(z)
            dist[q]=np.mean((z[:,None,:]-self.center[None,:,:])**2/self.var[None,:,:],axis=2)
        return prob,dist
    def calibrate(self,r):
        self.cut=None
        persons=set(map(int,np.unique(r["person"])))
        if self.people&persons:raise ValueError("calibration person overlaps fit")
        y=labels(r);prob,dist=self.raw(r);rows=[]
        if len(persons)<2:return False
        for k in range(3):
            by_person=[]
            for p in sorted(persons):
                a=(r["person"]==p)&(y==k)&np.isfinite(prob[:,k])&np.isfinite(dist[:,k])
                if a.sum()<12:return False
                # empirical conservative worst-person 90th distance and lower
                # 10th confidence quantile, with floor to avoid admitting all states
                by_person.append((np.quantile(dist[a,k],.90),np.quantile(prob[a,k],.10)))
            rows.append((max(v[0] for v in by_person),max(.34,min(v[1] for v in by_person))))
        self.cut=np.asarray(rows);return True
    def route(self,r):
        prob,dist=self.raw(r);accepted=np.zeros_like(prob,dtype=bool)
        if self.cut is not None:accepted=(dist<=self.cut[:,0])&(prob>=self.cut[:,1])
        out=np.full(len(prob),-1,int);q=accepted.sum(1)==1;out[q]=accepted[q].argmax(1)
        return out,prob,dist
    def dump(self):
        return dict(mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),coef=self.clf.coef_.tolist(),intercept=self.clf.intercept_.tolist(),center=self.center.tolist(),var=self.var.tolist(),cut=None if self.cut is None else self.cut.tolist())

def fallback(motor,state,original):
    """Offline conservative candidate: known motor state required for witness.
    Return original score unchanged for OSA, UNKNOWN, or missing candidate.
    Not an operational safety rule; no authority to issue new commands.
    """
    motor=np.asarray(motor,float);original=np.asarray(original,float);state=np.asarray(state)
    if not motor.shape==state.shape==original.shape or not np.isin(state,[-1,0,1,2]).all():raise ValueError("state alignment")
    return np.where(np.isin(state,[1,2])&np.isfinite(motor)&np.isfinite(original),.75*original+.25*motor,original)
