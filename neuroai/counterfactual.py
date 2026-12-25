"""Label-free subtraction protection and grouped calibration sufficiency.

A low-ocular-load template is a reference, not the unobserved clean source.
No EEG activity is generated, no test class is used to correct a waveform.
All thresholds below are predeclared research criteria, not device safety.
"""
import math
import numpy as np
from scipy.stats import beta
from . import ocular_correction as oc, identifiable_ocular as io
from . import spatial_ocular as so, typed_ocular as typed

LADDER=(8,16,32,64)
TYPES=(1,2,3)
def upper(errors,n,alpha=.05):
    if not 0<=errors<=n or not 0<alpha<1:raise ValueError("Invalid binomial inputs")
    return 1. if n==0 or errors==n else float(beta.ppf(1-alpha,errors+1,n-errors))
def minimum_zero_errors(risk=.1,alpha=.05):
    if not 0<risk<1 or not 0<alpha<1:raise ValueError("Invalid risk")
    return math.ceil(math.log(alpha)/math.log1p(-risk))
def load(e,fs):
    return np.sqrt(np.mean(oc.predictor(e,fs)**2,(1,2)))
def group_first(mask,ids):
    """Only one representative per distinct calibration group, chronological."""
    q=np.flatnonzero(mask);_,first=np.unique(ids[q],return_index=True)
    return q[np.sort(first)]
def group_success(mask,ids,values):
    """All observations in a group must pass; groups are not assumed IID."""
    a=np.unique(ids[mask])
    return np.array([np.all(values[mask&(ids==k)]) for k in a],bool)
def covariance(x,fs,band):
    z=np.fft.rfft(oc.center(x)*np.hanning(fs),axis=-1)
    hz=np.fft.rfftfreq(fs,1/fs);z=z[:,:,(hz>=band[0])&(hz<band[1])]
    c=np.real(z@z.conj().transpose(0,2,1))
    return c/np.maximum(np.trace(c,axis1=1,axis2=2)[:,None,None],1e-12)
class MotorProtection:
    def __init__(self,names,fs):
        self.names=tuple(names);self.fs=fs;self.axes={};self.meta={}
        self.lap=so.laplacian(self.names);self.basis=io.rhythm_basis(fs)
    def fit(self,r,optical=False):
        x,e,y,g=(r[k] for k in ("x","e","y","trial"))
        q=oc.valid(x,e);l=load(e,self.fs)
        baseline=q&(y==0)&(r["opt"]==0 if optical else True)
        self.cutoff=float(np.quantile(l[baseline],.6)) if baseline.any() else 0.
        quiet=q&(l<=self.cutoff)&(r["opt"]==0 if optical else True)
        self.axes={};self.meta=dict(cutoff=self.cutoff,reference="optical-clean and low EOG" if optical else "low EOG only",bands={})
        if not quiet.any():return self
        # One averaged covariance per trial; no pseudoreplication by windows.
        for band in ((8,13),(13,30)):
            cov=np.zeros((len(x),len(self.names),len(self.names)))
            cov[quiet]=covariance(x[quiet],self.fs,band)
            means={j:np.stack([cov[quiet&(y==j)&(g==k)].mean(0) for k in np.unique(g[quiet&(y==j)])]) if (quiet&(y==j)).any() else np.empty((0,len(self.names),len(self.names))) for j in (0,1,2)}
            n={j:len(a) for j,a in means.items()};meta=dict(trials=n,stable={},rank=0)
            kept=[]
            if min(n.values())>=6:
                for j in (1,2):
                    # Two independent chronology halves, compare class-specific
                    # contrasts; normalize eigenvectors and ignore arbitrary sign.
                    contrasts=[a.mean(0)-b.mean(0) for a,b in zip(np.array_split(means[j],2),np.array_split(means[0],2))]
                    def axis(a):
                        w,v=np.linalg.eigh(a)
                        return v[:,np.argmax(np.abs(w))]
                    a,b=map(axis,contrasts);agreement=float(abs(a@b))
                    meta["stable"][j]=agreement
                    if agreement>=.60:kept.append(axis(means[j].mean(0)-means[0].mean(0)))
            if kept:
                u,s,_=np.linalg.svd(np.stack(kept,1),full_matrices=False)
                self.axes[band]=u[:,s>.1];meta["rank"]=self.axes[band].shape[1]
            self.meta["bands"][str(band)]=meta
        self.meta["ready"]=bool(self.axes)
        return self
    def protect(self,x,candidate,e):
        """Remove only the proposed subtraction along stable rhythm axes.

        Preserve both hands' axes jointly, independent of current direction.
        A missing template reverts to raw; always repeat physiological bounds.
        """
        if x.shape!=candidate.shape:raise ValueError("Mismatched waveform")
        out=x.copy();q=oc.valid(x,e)&np.isfinite(candidate).all((1,2))
        if not self.axes or not q.any():return out
        d=oc.center(x[q]-candidate[q]);z=np.fft.rfft(d,axis=-1)
        hz=np.fft.rfftfreq(self.fs,1/self.fs)
        for band,u in self.axes.items():
            k=(hz>=band[0])&(hz<band[1])
            z[:,:,k]-=np.einsum("cr,dr,ndt->nct",u,u,z[:,:,k])
        d=np.fft.irfft(z,n=self.fs,axis=-1)
        d,_=io.bounded(x[q],d,self.fs,self.lap,self.basis)
        # Bounded may rescale the protected rhythm component; repeat the
        # projection and independently verify the final physiological bounds.
        z=np.fft.rfft(d,axis=-1)
        for band,u in self.axes.items():
            k=(hz>=band[0])&(hz<band[1])
            z[:,:,k]-=np.einsum("cr,dr,ndt->nct",u,u,z[:,:,k])
        d=np.fft.irfft(z,n=self.fs,axis=-1)
        bounded,_=io.bounded(x[q],d,self.fs,self.lap,self.basis)
        # If bounding would alter the protected projection, fail closed.
        delta=np.linalg.norm((bounded-d).reshape(len(d),-1),axis=1)
        good=(delta<=1e-7*np.maximum(np.linalg.norm(d.reshape(len(d),-1),axis=1),1))&oc.valid(x[q]-d,e[q])
        ids=np.flatnonzero(q);out[ids[good]]=x[ids[good]]-d[good]
        return out

class CalibrationLadder:
    """One event/window per disjoint historical group, independent tune/check.

    Estimate ocular-associated EEG on fit only; test transfer benefit on both
    historical partitions. This linear diagnostic determines a sufficient proxy
    budget, not the minimum sample requirement of the full temporal expert.
    Mixed EOG blocks are not type or causal truth.
    """
    def __init__(self,fs):self.fs=fs;self.meta={}
    def fit(self,f,t,c,kind):
        def take(r,pos):
            q=oc.valid(r["x"],r["e"])&(r["opt"]==(kind if pos else 0))
            ids=group_first(q,r["group"])
            return oc.predictor(r["x"][ids],self.fs),oc.predictor(r["e"][ids],self.fs)
        a,b=take(f,True);v,w=take(t,True);h,j=take(c,True)
        rn,re=take(t,False);cn,ce=take(c,False)
        counts=[len(x) for x in (a,v,h,rn,cn)]
        meta=dict(counts=counts,chosen=None,ladder=[],ready=False)
        if min(counts)<8:self.meta[kind]=meta;return self
        def improvement(x,e,coef):
            p=np.einsum("net,ec->nct",e,coef)
            norm=np.maximum(np.sum(x*x,(1,2)),1e-12)
            return (np.sum(x*x-(x-p)**2,(1,2))/norm,np.sum(p*p,(1,2))/norm)
        for n in LADDER:
            if len(a)<n:continue
            z=b[:n].transpose(0,2,1).reshape(-1,b.shape[1]);y=a[:n].transpose(0,2,1).reshape(-1,a.shape[1])
            s=np.maximum(np.sqrt((z*z).mean(0)),.01);u=z/s
            coef=np.linalg.solve(u.T@u/len(u)+.15*np.eye(u.shape[1]),u.T@y/len(u))/s[:,None]
            v1,_=improvement(v,w,coef);h1,_=improvement(h,j,coef)
            _,v0=improvement(rn,re,coef);_,h0=improvement(cn,ce,coef)
            # Independent data must show benefit without large quiet changes.
            def assess(p,n):return dict(median_gain=float(np.median(p)),positive_fraction=float(np.mean(p>0)),quiet_cost=float(np.median(n)))
            tune,check=assess(v1,v0),assess(h1,h0)
            passed=lambda x:x["median_gain"]>=.02 and x["positive_fraction"]>=.75 and x["quiet_cost"]<=.10
            # Confirmation used only once, after selecting first passing
            # historic tune budget; no shopping over confirmation.
            meta["ladder"].append(dict(budget=n,tune=tune))
            if passed(tune):
                meta.update(chosen=n,confirmation=check,ready=bool(passed(check)));break
        self.meta[kind]=meta;return self

class CompetitiveConfidence:
    """Take a competitive type margin and require independent trial evidence.

    Confidence scores are not calibrated probabilities. The exact binomial
    upper bound is descriptive conditional on independent trial groups.
    """
    def __init__(self,margin=.20,risk=.10,alpha=.05):
        self.margin=margin;self.risk=risk;self.alpha=alpha;self.conf=typed.TypeConfidence();self.meta={}
    def _competitive(self,f):
        s=self.conf.scores(f);a=np.nan_to_num(s,nan=-1.)
        p,_=self.conf.choose(f);j=np.argmax(a,1);v=np.sort(a,axis=1)
        return np.where((p==j+1)&(v[:,-1]-v[:,-2]>=self.margin),p,0)
    def fit(self,f,t,c):
        self.conf.fit(*[(r[0],r[1]) for r in (f,t,c)])
        x,y,g=c;p=self._competitive(x);self.meta={}
        for k in TYPES:
            # Every competing type must independently support safe rejection.
            strata={}
            for j in range(4):
                if j==k:continue
                good=group_success(y==j,g,p!=k);n=len(good);err=int((~good).sum())
                strata[j]=dict(groups=n,errors=err,upper=upper(err,n,self.alpha/9))
            positives=group_success(y==k,g,p==k)
            self.meta[k]=dict(negative=strata,positive_groups=len(positives),all_windows_correct_groups=int(positives.sum()),
                minimum_zero_error_groups=minimum_zero_errors(self.risk,self.alpha/9),
                ready=bool(len(positives)>=8 and positives.mean()>=.20 and all(v["upper"]<=self.risk for v in strata.values())))
        return self
    def choose(self,f,strict=True):
        p=self._competitive(f)
        if strict:
            for k in TYPES:
                if not self.meta.get(k,{}).get("ready"):p[p==k]=0
        return p
