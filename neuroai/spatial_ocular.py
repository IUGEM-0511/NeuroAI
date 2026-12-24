"""Physiology-constrained electrode-wise ocular demixing (offline research).

Spatial weights are priors, not source-localization estimates. The fitted
ocular transfer and its held-calibration reliability are independent of
motor-class labels. No live policy changes.
"""
import numpy as np
from . import ocular_correction as oc, physio_ocular as po

ARMS=("raw","fixed","dynamic","protected","spatial")
MOTOR=("FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6","CP3","CP1","CPz","CP2","CP4")
NEIGHBORS=(("C3",("FC3","C5","C1","CP3")),("C4",("FC4","C2","C6","CP4")))

def topology(names):
    """Prior attenuation at central electrodes; avoid invented sites."""
    if len(set(names))!=len(names) or not all(c in names for c in ("C3","C4","Cz")):
        raise ValueError("Physical sensorimotor montage required")
    def weight(c):
        c=c.upper()
        if c.startswith(("FP","AF")) or (c.startswith("F") and not c.startswith("FC")):return 1.
        if c.startswith("FC"):return .55
        if c.startswith("C") and not c.startswith("CP"):return .25
        if c.startswith("CP"):return .40
        return .50
    return np.array([weight(c) for c in names])

def laplacian(names):
    """Reference-invariant local contrasts, independent of the EOG transfer."""
    a=np.zeros((2,len(names)))
    for i,(center,neighbors) in enumerate(NEIGHBORS):
        if center not in names or any(c not in names for c in neighbors):
            raise ValueError("Complete neighboring electrodes required")
        a[i,names.index(center)]=1
        for c in neighbors:a[i,names.index(c)]=-1/len(neighbors)
    return a

def centered_energy(x):return np.sum(oc.center(x)**2,axis=(1,2))

def fixed(model,x,e):
    out=x.copy();q=oc.valid(x,e)
    if model.coef is None:return out
    if q.any():
        pred=.75*np.einsum("net,ec->nct",oc.predictor(e[q],model.fs),model.coef)
        en=centered_energy(x[q]);pe=np.sum(pred**2,axis=(1,2))
        pred*=np.minimum(1,np.sqrt(.25*en/np.maximum(pe,1e-12)))[:,None,None]
        out[q]-=pred
    return out

class SpatialOcular:
    def __init__(self,names,fs):
        self.names=tuple(names);self.fs=int(fs);self.prior=topology(self.names)
        self.lap=laplacian(self.names);self.base=po.AdaptiveOcular(None,fs,True)
        self.reliability=np.zeros(len(names));self.fit_n=0;self.validation_n=0
    def fit(self,x,e,vx,ve,rest_e):
        """Fit historical artifact windows, validate on disjoint calibration
        windows, and estimate reliability per electrode (positive held R²)."""
        self.base=po.AdaptiveOcular.fit_regression(x,e,self.fs,True).calibrate(rest_e,ve)
        self.fit_n=int(oc.valid(x,e).sum());q=oc.valid(vx,ve);self.validation_n=int(q.sum())
        self.reliability[:]=0
        if self.base.coef is not None and self.validation_n>=8:
            z=oc.center(vx[q]);u=oc.predictor(ve[q],self.fs)
            pred=np.einsum("net,ec->nct",u,self.base.coef)
            den=np.sum(z*z,axis=(0,2));err=np.sum((z-pred)**2,axis=(0,2))
            self.reliability=np.clip(1-err/np.maximum(den,1e-12),0,1)
        return self
    def apply(self,x,e):
        x,e=np.asarray(x,float),np.asarray(e,float)
        if x.ndim!=3 or x.shape[1]!=len(self.names) or x.shape[-1]!=self.fs or e.ndim!=3 or len(e)!=len(x) or e.shape[-1]!=self.fs:raise ValueError("Window or montage mismatch")
        raw=x.copy();f=fixed(self.base,x,e);dy,pr,q,old=self.base.apply(x,e);out=x.copy()
        n=len(x);stats={k:np.full(n,np.nan) for k in ("mu","beta","lap_mu","lap_beta","energy","anterior_gain","central_gain","load")}
        if not q.any():return dict(raw=raw,fixed=f,dynamic=dy,protected=pr,spatial=out),q,stats
        z=oc.center(x[q]);u=oc.predictor(e[q],self.fs);pred=np.einsum("net,ec->nct",u,self.base.coef)
        # Per-channel current waveform agreement, not a single global gain.
        agree=np.sum(z*pred,axis=2)/np.sqrt(np.maximum(np.sum(z*z,2)*np.sum(pred*pred,2),1e-12))
        gain=.75*old["load"][q,None]*self.prior[None,:]*np.sqrt(self.reliability[None,:])*np.clip((agree-.05)/.45,0,1)
        d=pred*gain[:,:,None]
        freq=np.fft.rfftfreq(self.fs,1/self.fs);s=np.fft.rfft(d,axis=2)
        s[...,(freq>=8)&(freq<13)]*=.25;s[...,(freq>=13)&(freq<30)]*=.10
        d=np.fft.irfft(s,n=self.fs,axis=2)
        lx=np.einsum("lc,nct->nlt",self.lap,x[q]);ld=np.einsum("lc,nct->nlt",self.lap,d)
        # Protect global CAR and actual reference-invariant local motor contrast.
        mu=po.band_delta(x[q],d,self.fs,8,13,True);beta=po.band_delta(x[q],d,self.fs,13,30,True)
        lm=po.band_delta(lx,ld,self.fs,8,13,False);lb=po.band_delta(lx,ld,self.fs,13,30,False)
        en=centered_energy(x[q]);de=np.sum(d*d,axis=(1,2))
        limit=np.minimum.reduce((np.ones(len(d)),.10/np.maximum(mu,1e-12),.075/np.maximum(beta,1e-12),.10/np.maximum(lm,1e-12),.075/np.maximum(lb,1e-12),np.sqrt(.25*en/np.maximum(de,1e-12))))
        d*=limit[:,None,None];out[q]-=d
        gain*=limit[:,None]
        ant=self.prior==1;central=self.prior<=.40
        values=dict(mu=mu*limit,beta=beta*limit,lap_mu=lm*limit,lap_beta=lb*limit,energy=np.sum(d*d,axis=(1,2))/en,
                    anterior_gain=gain[:,ant].mean(1) if ant.any() else np.full(len(d),np.nan),central_gain=gain[:,central].mean(1),load=old["load"][q])
        for k,v in values.items():stats[k][q]=v
        return dict(raw=raw,fixed=f,dynamic=dy,protected=pr,spatial=out),q,stats

def local_log_power(x,names,fs):
    """Two hemisphere, two band log power; no eye channel features."""
    z=np.einsum("lc,nct->nlt",laplacian(names),x)
    w=np.hanning(fs);f=np.fft.rfftfreq(fs,1/fs)
    a=np.abs(np.fft.rfft(oc.center(z)*w,axis=2))**2/(w@w)
    return np.log(np.maximum(np.stack([a[...,(f>=l)&(f<h)].mean(2) for l,h in ((8,13),(13,30))],axis=2),1e-12))

def eeg_features(x,names,fs):
    """Matched EEG-only absolute and relative power, fixed motor montage."""
    ids=[names.index(c) for c in MOTOR if c in names]
    z=oc.power(x[:,ids],fs,True);p=np.log(np.maximum(z,1e-12))
    rel=p-np.log(np.maximum(z.sum(1,keepdims=True),1e-12))
    return np.concatenate((p.reshape(len(z),-1),rel.reshape(len(z),-1)),axis=1)

def coupling(x,e,fs,mask):
    """Median across electrodes of their strongest abs EOG correlation.
    A mechanical coupling proxy; not proof of ocular/neural causality."""
    z=oc.center(x[:,mask]);u=oc.predictor(e,fs)
    num=np.einsum("nct,net->nce",z,u)
    den=np.sqrt(np.maximum(np.sum(z*z,2)[:,:,None]*np.sum(u*u,2)[:,None,:],1e-12))
    return np.median(np.max(np.abs(num/den),2),1)
