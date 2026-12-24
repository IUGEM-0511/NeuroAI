"""Offline identifiable ocular transfer with held calibration and rhythm budgets.

The confidence score discriminates labeled calibration conditions, not neural
source truth. No motor labels enter the correction fit. Full one-second windows.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from . import ocular_correction as oc, physio_ocular as po, spatial_ocular as so

ARMS=(*so.ARMS,"learned","identifiable")
GRID=(0.,.25,.50,.75)
KEYS=("mu","beta","lap_mu","lap_beta","energy")
def eye_features(e,fs):
    e=np.asarray(e,float)
    if e.ndim!=3 or e.shape[-1]!=fs or not e.shape[1]:raise ValueError("Eye feature shape")
    q=np.isfinite(e).all((1,2))&(np.ptp(e,axis=2).max(1)<=2200)&(e.std(2).min(1)>=.01)
    f=np.full((len(e),4*e.shape[1]),np.nan)
    if q.any():
        z=oc.center(e[q]);u=oc.predictor(z,fs)
        rms=lambda a:np.sqrt(np.mean(a*a,axis=-1))
        f[q]=np.concatenate([np.log(np.maximum(a,.01)) for a in (rms(u),np.ptp(z,axis=2),rms(np.diff(z,axis=2)),rms(u)/np.maximum(rms(z),.01))],axis=1)
    return f
class EyeConfidence:
    """Fit, operating point selection and confirmation must be disjoint."""
    def __init__(self):self.model=None;self.threshold=None;self.selected=None
    def fit(self,x,y):
        x,y=np.asarray(x,float),np.asarray(y,int);self.model=None;self.threshold=None;self.selected=None
        q=np.isfinite(x).all(1)&np.isin(y,[0,1]);x=x[q];y=y[q]
        if min((y==0).sum(),(y==1).sum())>=8:
            s=StandardScaler().fit(x);m=LogisticRegression(C=.3,class_weight="balanced",max_iter=500,random_state=0).fit(s.transform(x),y);self.model=(s,m)
        return self
    def score(self,x):
        x=np.asarray(x,float);q=np.isfinite(x).all(1);p=np.full(len(x),np.nan)
        if self.model is not None and q.any():
            s,m=self.model;p[q]=m.predict_proba(s.transform(x[q]))[:,1]
        return p
    @staticmethod
    def rates(p,y,t):
        q=np.isfinite(p);a=q&(y==0);b=q&(y==1)
        return dict(negative=int(a.sum()),positive=int(b.sum()),false_positive=int((a&(p>=t)).sum()),true_positive=int((b&(p>=t)).sum()))
    def tune(self,x,y):
        self.threshold=None;self.selected=None;p=self.score(x);y=np.asarray(y)
        choices=[]
        for t in np.r_[np.arange(.5,.96,.05),.99]:
            m=self.rates(p,y,t)
            if min(m["negative"],m["positive"])>=8 and m["false_positive"]<=.10*m["negative"] and m["true_positive"]>=.20*m["positive"]:
                choices.append((float(t),m))
        if choices:self.threshold,self.selected=max(choices,key=lambda a:(a[1]["true_positive"],-a[1]["false_positive"],a[0]))
        return self
    def confirm(self,x,y):
        if self.threshold is None:return None
        m=self.rates(self.score(x),np.asarray(y),self.threshold)
        m["pass"]=bool(min(m["negative"],m["positive"])>=8 and m["false_positive"]<=.20*m["negative"] and m["true_positive"]>=.20*m["positive"])
        return m
def rhythm_basis(fs):
    """Orthogonal projection nulls centered Hann-tapered Mu/Beta coefficients."""
    t=np.arange(fs);w=np.hanning(fs);a=np.stack([w*g(2*np.pi*k*t/fs) for k in range(8,30) for g in (np.cos,np.sin)],axis=1)
    return np.linalg.qr(a-a.mean(0),mode="reduced")[0]
def bounded(x,d,fs,lap,basis):
    """Keep the subspace orthogonal to protected coefficients; budget the rest."""
    d=oc.center(d);band=(d@basis)@basis.T;outside=d-band
    def measures(z):
        l=np.einsum("lc,nct->nlt",lap,x);ld=np.einsum("lc,nct->nlt",lap,z)
        return [po.band_delta(x,z,fs,8,13,True),po.band_delta(x,z,fs,13,30,True),po.band_delta(l,ld,fs,8,13,False),po.band_delta(l,ld,fs,13,30,False)]
    caps=(.10,.075,.10,.075);v=measures(band)
    lim=np.minimum.reduce([np.ones(len(x)),*[c/np.maximum(a,1e-12) for c,a in zip(caps,v)]])
    z=outside+band*lim[:,None,None]
    en=so.centered_energy(x);z*=np.minimum(1,np.sqrt(.25*en/np.maximum(np.sum(z*z,(1,2)),1e-12)))[:,None,None]
    # Explicitly certify the actual applied correction, including precision.
    v=measures(z);lim=np.minimum.reduce([np.ones(len(x)),*[c/np.maximum(a,1e-12) for c,a in zip(caps,v)]])
    z*=lim[:,None,None]
    actual=x-(x-z);v=measures(actual);energy=np.sum(actual*actual,(1,2))/np.maximum(en,1e-12)
    fail=np.logical_or.reduce([a>c+1e-9 for a,c in zip([*v,energy],[*caps,.25])])|~np.isfinite(actual).all((1,2))
    actual[fail]=0
    return actual,dict(zip(KEYS,[*(np.where(fail,0,a) for a in v),np.where(fail,0,energy)]))
def joint(a,b,fs):
    x=np.concatenate([eye_features(a[1],fs),eye_features(b[1],fs)])
    return x,np.r_[np.ones(len(a[1]),int),np.zeros(len(b[1]),int)]
class IdentifiableOcular:
    def __init__(self,names,fs):
        self.names=tuple(names);self.fs=int(fs);self.lap=so.laplacian(self.names);self.basis=rhythm_basis(fs)
        self.conf=EyeConfidence();self.coef=None;self.gains=np.zeros(len(names));self.meta={}
    def fit(self,fit,rest,tune,tune_rest,check,check_rest):
        # Tuples of aligned EEG, physical EOG. Source partition owned by caller.
        self.gains[:]=0;self.coef=None
        def clean(a):
            x,e=a;q=oc.valid(x,e);return x[q],e[q]
        fit,rest,tune,tune_rest,check,check_rest=map(clean,(fit,rest,tune,tune_rest,check,check_rest))
        counts=[len(a[0]) for a in (fit,rest,tune,tune_rest,check,check_rest)]
        self.conf=EyeConfidence().fit(*joint(fit,rest,self.fs)).tune(*joint(tune,tune_rest,self.fs))
        m=self.conf.confirm(*joint(check,check_rest,self.fs))
        self.meta=dict(counts=counts,threshold=self.conf.threshold,tune=self.conf.selected,confirmation=m,ready=False)
        if min(counts)<8 or m is None or not m["pass"]:return self
        u=oc.predictor(fit[1],self.fs).transpose(0,2,1).reshape(-1,fit[1].shape[1])
        singular=np.linalg.svd(u,compute_uv=False);self.meta["effective_rank"]=int((singular>max(singular[0]*.02,.01)).sum())
        if not self.meta["effective_rank"]:return self
        model=po.AdaptiveOcular.fit_regression(*fit,self.fs,True)
        if model.coef is None:return self
        self.coef=model.coef
        def effects(a):
            x,e=a;z=oc.predictor(x,self.fs);pred=np.einsum("net,ec->nct",oc.predictor(e,self.fs),self.coef)
            return z,pred
        def improvement(z,p,g):
            # Normalized per-window low-band residual reduction; bounded
            # denominator avoids rewarding extremely quiet electrodes.
            return (np.sum(z*z-(z-p*g)**2,2)/np.maximum(np.sum(z*z,2),1.))
        z,p=effects(tune);rz,rp=effects(tune_rest);cz,cp=effects(check);dz,dp=effects(check_rest)
        values=np.stack([np.median(improvement(z,p,g),0)-.5*np.median(np.sum((rp*g)**2,2)/np.maximum(np.sum(rz*rz,2),1.),0) for g in GRID])
        g=np.array(GRID)[np.argmax(values,axis=0)]
        v=improvement(cz,cp,g[None,:,None]);rest_cost=np.median(np.sum((dp*g[None,:,None])**2,2)/np.maximum(np.sum(dz*dz,2),1.),0)
        blocks=np.array([np.median(v[i:i+4],axis=0) for i in range(0,len(v)-3,4)])
        stability=(blocks>0).mean(0) if len(blocks)>=2 else np.zeros(len(g))
        self.gains=np.where((np.median(v,0)-.5*rest_cost>.02)&(stability>=.6),g,0)
        self.meta.update(ready=bool(self.gains.any()),gains=self.gains.tolist(),confirmed_stability=stability.tolist())
        return self
    def apply(self,x,e):
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or x.shape[1:]!=(len(self.names),self.fs) or e.ndim!=3 or len(e)!=len(x) or e.shape[-1]!=self.fs:raise ValueError("Window or montage")
        q=oc.valid(x,e);p=self.conf.score(eye_features(e,self.fs));active=q&np.isfinite(p)&(p>=self.conf.threshold) if self.conf.threshold is not None and self.meta.get("ready") else np.zeros(len(x),bool)
        a=x.copy();b=x.copy();stats={k:np.zeros(len(x)) for k in KEYS};stats.update(confidence=p,load=np.where(q,active.astype(float),np.nan),active=active)
        if active.any():
            z=oc.center(x[active]);pred=np.einsum("net,ec->nct",oc.predictor(e[active],self.fs),self.coef)
            # Admit only electrode-specific positive current agreement.
            agree=np.sum(z*pred,2)/np.sqrt(np.maximum(np.sum(z*z,2)*np.sum(pred*pred,2),1e-12))
            d=pred*self.gains[None,:,None]*(agree>.05)[:,:,None]
            en=so.centered_energy(x[active]);d*=np.minimum(1,np.sqrt(.25*en/np.maximum(np.sum(d*d,(1,2)),1e-12)))[:,None,None]
            a[active]-=d;delta,m=bounded(x[active],d,self.fs,self.lap,self.basis);b[active]-=delta
            for k,v in m.items():stats[k][active]=v
        return dict(learned=a,identifiable=b),q,stats
