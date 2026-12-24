"""Offline physiological constraints for ocular nuisance regression.

The complete current 1 s observation window is available at decision time;
no subsequent samples or held-session labels are used. Spectral budgets are
bounds on the removed waveform, not proof of preserved neural sources.
"""
import numpy as np
from . import ocular_correction as oc

MU_CAP=.10
BETA_CAP=.075
MAX_GAIN=.75
MAX_ENERGY=.25

def rms_log(e,fs):
    z=oc.predictor(e,fs)
    return np.log(np.maximum(np.sqrt(np.mean(z*z,axis=(1,2))),.01))

def car(x,enabled):
    return x-x.mean(1,keepdims=True) if enabled else x

def band_delta(x,d,fs,lo,hi,car_on):
    """Per-channel tapered spectral L2 norm of subtraction / original."""
    t=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    sel=(freq>=lo)&(freq<hi)
    a=np.fft.rfft(oc.center(car(x,car_on))*t,axis=-1)[...,sel]
    b=np.fft.rfft(oc.center(car(d,car_on))*t,axis=-1)[...,sel]
    num=np.linalg.norm(b,axis=-1);den=np.linalg.norm(a,axis=-1)
    return np.max(num/np.maximum(den,1e-12),axis=1)

class AdaptiveOcular:
    def __init__(self,coef,fs=250,car_on=False):
        self.coef=None if coef is None else np.asarray(coef,float)
        self.fs=fs;self.car_on=car_on;self.low=None;self.high=None
    @classmethod
    def fit_regression(cls,x,e,fs=250,car_on=False):
        """One or more physical EOG channels. Fit on supplied historical
        artifact windows; caller owns provenance/partition."""
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or e.ndim!=3 or len(x)!=len(e) or x.shape[-1]!=fs or e.shape[-1]!=fs or not e.shape[1]:
            raise ValueError("Historical EEG/EOG shape")
        q=oc.valid(x,e)
        if q.sum()<8:return cls(None,fs,car_on)
        u=oc.predictor(e[q],fs).transpose(0,2,1).reshape(-1,e.shape[1])
        y=oc.center(x[q]).transpose(0,2,1).reshape(-1,x.shape[1])
        scale=np.maximum(np.sqrt(np.mean(u*u,axis=0)),.01);z=u/scale
        coef=np.linalg.solve(z.T@z/len(z)+.15*np.eye(z.shape[1]),z.T@y/len(z))/scale[:,None]
        return cls(coef,fs,car_on)
    def calibrate(self,rest_e,ocular_e):
        """Only historical reference EOG windows; no EEG or motor labels."""
        def clean(e):
            e=np.asarray(e,float)
            if e.ndim!=3 or e.shape[-1]!=self.fs:return np.array([])
            q=np.isfinite(e).all((1,2))&(np.ptp(e,axis=-1).max(1)<=2200)&(e.std(-1).min(1)>=.01)
            return rms_log(e[q],self.fs) if q.any() else np.array([])
        a,b=clean(rest_e),clean(ocular_e)
        if len(a)<8 or len(b)<8:self.low=self.high=None;return self
        self.low=float(np.quantile(a,.90));self.high=float(max(self.low+.25,np.quantile(b,.75)))
        return self
    def apply(self,x,e):
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or e.ndim!=3 or len(x)!=len(e) or x.shape[-1]!=self.fs or e.shape[-1]!=self.fs:
            raise ValueError("Current EEG/EOG shape")
        raw=x.copy();dynamic=x.copy();protected=x.copy()
        n=len(x);stats={k:np.full(n,np.nan) for k in ("load","gain","protected_gain","mu_delta","beta_delta","subtracted","dynamic_subtracted")}
        ok=np.zeros(n,bool)
        if self.coef is None or self.low is None:return dynamic,protected,ok,stats
        if self.coef.shape!=(e.shape[1],x.shape[1]):raise ValueError("Montage mismatch")
        q=oc.valid(x,e)
        if not q.any():return dynamic,protected,ok,stats
        u=oc.predictor(e[q],self.fs)
        pred=np.einsum("net,ec->nct",u,self.coef)
        a=oc.center(x[q]);size=np.sum(a*a,axis=(1,2));pe=np.sum(pred*pred,axis=(1,2))
        # Agreement with measured EEG is required: an opposite/orthogonal
        # predicted nuisance cannot authorize subtraction.
        agree=np.sum(a*pred,axis=(1,2))/np.sqrt(np.maximum(size*pe,1e-12))
        load=np.clip((np.log(np.maximum(np.sqrt(np.mean(u*u,axis=(1,2))),.01))-self.low)/(self.high-self.low),0,1)
        gain=MAX_GAIN*load*np.clip((agree-.05)/.45,0,1)
        gain=np.minimum(gain,np.sqrt(MAX_ENERGY*size/np.maximum(pe,1e-12)))
        d=pred*gain[:,None,None];dynamic[q]=x[q]-d
        # Attenuate the nuisance estimate in protected physiological bands;
        # then separately certify its tapered per-channel spectral distance.
        freq=np.fft.rfftfreq(self.fs,1/self.fs);f=np.fft.rfft(d,axis=-1)
        f[...,(freq>=8)&(freq<13)]*=.25
        f[...,(freq>=13)&(freq<30)]*=.10
        b=np.fft.irfft(f,n=self.fs,axis=-1)
        mu=band_delta(x[q],b,self.fs,8,13,self.car_on)
        beta=band_delta(x[q],b,self.fs,13,30,self.car_on)
        energy=np.sum(b*b,axis=(1,2))
        limit=np.minimum.reduce([np.ones(len(b)),MU_CAP/np.maximum(mu,1e-12),
            BETA_CAP/np.maximum(beta,1e-12),np.sqrt(MAX_ENERGY*size/np.maximum(energy,1e-12))])
        b*=limit[:,None,None];protected[q]=x[q]-b
        ok[q]=True
        vals=dict(load=load,gain=gain,protected_gain=gain*limit,mu_delta=mu*limit,beta_delta=beta*limit,
                  subtracted=np.sum(b*b,axis=(1,2))/size,dynamic_subtracted=np.sum(d*d,axis=(1,2))/size)
        for k,v in vals.items():stats[k][q]=v
        return dynamic,protected,ok,stats

WEIGHTS=np.array([0.,.25,.50,.75,1.])
class RhythmSelector:
    """Historical out-of-fold Brier selection by EOG load and EEG scale drift.
    Routing uses signal quality only, never predicts a direction from EOG.
    """
    def __init__(self):
        self.center=None;self.cut=None;self.global_weight=.5;self.weights={};self.support={}
    @staticmethod
    def scale(r):
        a=r["raw_power"];return np.log(np.maximum(a.sum((1,2)),1e-12))
    def fit(self,examples):
        # Examples are disjoint whole-run/session OOF outputs.
        xs=[];rs=[];aa=[];bb=[];yy=[]
        for row,a,b in examples:
            s=self.scale(row);e=row["load"];y=row["y"]
            q=(row["tick"]%4==0)&(y>=0)&np.isfinite(s)&np.isfinite(e)&np.isfinite(a).all(1)&np.isfinite(b).all(1)
            if q.any():
                xs.extend(s[q]);rs.extend(e[q]);aa.extend(a[q]);bb.extend(b[q]);yy.extend(y[q])
        s,e,a,b,y=map(np.asarray,(xs,rs,aa,bb,yy))
        if len(y)<30 or len(set(y))<2:return self
        self.center=float(np.median(s));dev=np.abs(s-self.center);self.cut=float(np.quantile(dev,.80))
        cat=(e>=.5).astype(int)+2*(dev>=self.cut).astype(int)
        truth=np.stack([y==1,y==2],1)
        # Macro by true class, not raw class frequency.
        def loss(w,q):
            z=(w*a+(1-w)*b-truth)**2
            return np.mean([z[q&(y==k)].mean() for k in np.unique(y[q])])
        allq=np.ones(len(y),bool)
        self.global_weight=float(min(WEIGHTS,key=lambda w:(loss(w,allq),abs(w-.5))))
        for k in range(4):
            q=cat==k;self.support[k]=int(q.sum())
            if q.sum()<40 or len(np.unique(y[q]))<2:
                self.weights[k]=self.global_weight;continue
            self.weights[k]=float(min(WEIGHTS,key=lambda w:(loss(w,q)+.02*(w-self.global_weight)**2,abs(w-self.global_weight))))
        return self
    def route(self,row):
        s=self.scale(row);e=row["load"];out=np.full(len(s),self.global_weight)
        if self.center is not None:
            q=np.isfinite(s)&np.isfinite(e);cat=(e[q]>=.5).astype(int)+2*(np.abs(s[q]-self.center)>=self.cut).astype(int)
            out[q]=[self.weights[int(k)] for k in cat]
        return out
    def score(self,row,a,b):
        w=self.route(row)[:,None];return w*a+(1-w)*b
    def metadata(self):
        return dict(center=self.center,cut=self.cut,global_weight=self.global_weight,weights=self.weights,support=self.support)
