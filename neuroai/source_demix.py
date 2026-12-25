"""Offline optical-instrumented personal ocular demixing.

An optical event is external evidence of eye motion, not an instrument with a
proven exclusion restriction (eye movements also evoke neural activity).
No motor labels, no extrapolation, no operational command-policy changes.
"""
import numpy as np
from . import ocular_correction as oc, identifiable_ocular as io, spatial_ocular as so

LAGS_MS=(-60,-40,-20,0,20,40,60)
CAPS=(.10,.075,.10,.075,.25)

def shift(x,k):
    """Zero fill, never wrap or use a neighboring window."""
    a=np.zeros_like(x)
    if k==0:return x.copy()
    if abs(k)>=x.shape[-1]:return a
    if k>0:a[...,k:]=x[...,:-k]
    else:a[...,:k]=x[...,-k:]
    return a

def lagbank(x,fs):
    return np.stack([shift(x,int(round(ms*fs/1000))) for ms in LAGS_MS],axis=-2)

def correlation(a,b,axis=-1):
    a,b=oc.center(a),oc.center(b)
    return np.sum(a*b,axis=axis)/np.sqrt(np.maximum(np.sum(a*a,axis=axis)*np.sum(b*b,axis=axis),1e-12))

def benefit(x,d):
    x,d=oc.center(x),oc.center(d)
    return np.sum(x*x-(x-d)**2,axis=-1)/np.maximum(np.sum(x*x,axis=-1),1.)

def ocular_trace(fs,begin,end,kind,amplitude=1.):
    """Measured event interval relative to the window; signed displacement for
    saccades, unsigned tapered eyelid-loss/annotation pulse for blink.
    This is an optical proxy, not ground truth EOG."""
    t=np.arange(fs)/fs
    if not np.isfinite([begin,end,amplitude]).all() or not 0<=begin<end<=1 or kind not in (1,2,3):return np.zeros(fs)
    if kind==1:
        mid=(begin+end)/2;w=max((end-begin)/2,.035)
        return np.exp(-.5*((t-mid)/w)**2)
    return np.clip((t-begin)/max(end-begin,1/fs),0,1)*np.clip(amplitude/100,-5,5)

def mask_from_row(r):
    return oc.valid(r["x"],r["e"])&np.isfinite(r["trace"]).all(1)

def _ridge(z,y,penalty=.15):
    z=z.reshape(-1,z.shape[-1]);y=y.reshape(-1,y.shape[-1])
    scale=np.maximum(np.sqrt(np.mean(z*z,0)),.01);a=z/scale
    return np.linalg.solve(a.T@a/len(a)+penalty*np.eye(a.shape[1]),a.T@y/len(a))/scale[:,None]

class TemporalTemplate:
    """One personal contamination type. Optical first-stage prediction is
    compared with a fixed time-reversed temporal placebo on BOTH historical
    validation sets. Physical-only mode is an explicit, weaker ablation."""
    def __init__(self,names,fs,kind,mode="joint",lap=None):
        if mode not in ("joint","physical"):raise ValueError("mode")
        self.names=tuple(names);self.fs=int(fs);self.kind=int(kind);self.mode=mode
        self.lap=so.laplacian(self.names) if lap is None else np.asarray(lap,float)
        self.basis=io.rhythm_basis(fs);self.stage=None;self.source=None
        self.lag=np.zeros(len(names),int);self.weight=np.zeros(len(names));self.meta={}
    def _opt_design(self,r):
        return lagbank(oc.predictor(r["trace"][:,None,:],self.fs)[:,0],self.fs)
    def _project(self,r):
        if self.stage is None:raise ValueError("unfitted stage")
        return np.einsum("nlt,le->net",self._opt_design(r),self.stage)
    def _part(self,r,k):
        q=mask_from_row(r)&(r["opt"]==k)
        if self.mode=="joint" and k>0:q&=np.std(r["trace"],1)>.005
        return {j:v[q] for j,v in r.items()}
    @staticmethod
    def _counts(a):return len(a["opt"])
    def fit(self,fit,tune,check):
        self.stage=None;self.source=None;self.weight[:]=0;self.lag[:]=0
        a,b,c=[self._part(r,self.kind) for r in (fit,tune,check)]
        restb,restc=[self._part(r,0) for r in (tune,check)]
        counts=list(map(self._counts,(a,b,c,restb,restc)))
        self.meta=dict(mode=self.mode,counts=counts,ready=False,reason="insufficient historical events")
        if min(counts)<8:return self
        def e(r):return oc.predictor(r["e"],self.fs)
        ea,eb,ec=map(e,(a,b,c))
        if self.mode=="joint":
            self.stage=_ridge(self._opt_design(a).transpose(0,2,1),ea.transpose(0,2,1))
            pa,pb,pc=map(self._project,(a,b,c))
            # Rank and timing validation on optical data only, separate from EEG.
            cb=np.median(correlation(eb,pb),0);cc=np.median(correlation(ec,pc),0)
            sb=np.median(correlation(eb,shift(pb,self.fs//3)),0)
            sc=np.median(correlation(ec,shift(pc,self.fs//3)),0)
            source=int(np.argmax(cb-sb))
            self.meta.update(first_stage_tune=cb.tolist(),first_stage_check=cc.tolist(),sham_tune=sb.tolist(),sham_check=sc.tolist(),source_candidate=source)
            if not (cb[source]>=.25 and cc[source]>=.25 and cb[source]-sb[source]>=.10 and cc[source]-sc[source]>=.10):
                self.meta["reason"]="optical timing/relevance not independently confirmed";return self
            fa=pa[:,source]
        else:
            # No optical observation: use physical EOG calibration only. The
            # most discriminative physical channel is picked before confirmation.
            amp=lambda u:np.sqrt(np.mean(u*u,2))
            ratio=np.median(amp(eb),0)/np.maximum(np.median(amp(e(restb)),0),.01)
            source=int(np.argmax(ratio));self.meta["physical_load_ratio"]=ratio.tolist()
            if ratio[source]<1.5 or np.median(amp(ec)[:,source])/max(np.median(amp(e(restc))[:,source]),.01)<1.5:
                self.meta["reason"]="physical calibration load not stable";return self
            fa=ea[:,source]
        self.source=source
        # Use independent low-band optical-predicted EOG for the transfer fit
        # (or the explicit physical-only ablation). EEG never defines type.
        za=lagbank(fa,self.fs);xa=oc.predictor(a["x"],self.fs)
        scale=np.maximum(np.sum(za*za,axis=(0,2)),1.)
        slope=np.einsum("nlt,nct->lc",za,xa)/(scale[:,None]*1.15)
        def evals(r,eye):
            x=oc.predictor(r["x"],self.fs);l=lagbank(eye[:,source],self.fs)
            return x,l
        xb,lb=evals(b,eb);xc,lc=evals(c,ec)
        rb,bl=evals(restb,e(restb));rc,cl=evals(restc,e(restc))
        # Learn one lag and one gain per electrode. Penalize a quiet-window
        # subtraction and fixed shifted-placebo fit; independent check below.
        options=[];params=[]
        for j in range(len(LAGS_MS)):
            for gain in (.25,.5,.75):
                w=slope[j]*gain
                d=lb[:,j,None,:]*w[None,:,None]
                quiet=bl[:,j,None,:]*w[None,:,None]
                sham=shift(d,self.fs//3)
                cost=np.median(np.sum(quiet*quiet,2)/np.maximum(np.sum(rb*rb,2),1),0)
                good=np.median(benefit(xb,d),0)
                placebo=np.maximum(np.median(benefit(xb,sham),0),0)
                options.append(good-.5*cost-.5*placebo);params.append((j,w))
        opt=np.argmax(np.stack(options+[np.zeros(len(self.names))]),0)
        for i,j in enumerate(opt):
            if j==len(options):continue
            k,w=params[j];d=lc[:,k]*w[i];quiet=cl[:,k]*w[i]
            v=benefit(xc[:,i],d);sham=benefit(xc[:,i],shift(d,self.fs//3))
            loss=np.median(np.sum(quiet*quiet,1)/np.maximum(np.sum(rc[:,i]**2,1),1))
            if np.median(v)-.5*loss>.02 and np.median(v)-np.median(sham)>.02 and np.mean(v>0)>=.60:
                self.lag[i]=k;self.weight[i]=w[i]
        # Activity threshold frozen from independent tuning clean condition;
        # reject a corrected quiet window instead of extrapolating.
        self.floor=float(max(np.quantile(np.sqrt(np.mean(e(restb)[:,source]**2,1)),.9),.01))
        ampcheck=np.sqrt(np.mean(ec[:,source]**2,1))
        cleancheck=np.sqrt(np.mean(e(restc)[:,source]**2,1))
        if np.mean(ampcheck>=self.floor)<.2 or np.mean(cleancheck>=self.floor)>.2:
            self.weight[:]=0;self.meta["reason"]="physical activity gate not independently confirmed"
        elif not self.weight.any():self.meta["reason"]="no electrode-specific lag confirmed"
        else:self.meta["reason"]="confirmed"
        self.meta.update(source=source,ready=bool(self.weight.any()),lags_ms=[LAGS_MS[k] if w!=0 else None for k,w in zip(self.lag,self.weight)],weights=self.weight.tolist(),activity_floor=self.floor)
        return self
    def apply(self,r):
        x,e=r["x"],r["e"];out=x.copy();stats={k:np.zeros(len(x)) for k in io.KEYS};stats["active"]=np.zeros(len(x),bool)
        if not self.meta.get("ready"):return out,stats
        q=oc.valid(x,e);u=oc.predictor(e,self.fs)
        q&=np.sqrt(np.mean(u[:,self.source]**2,1))>=self.floor
        if self.mode=="joint":
            q&=(r["opt"]==self.kind)&np.isfinite(r["trace"]).all(1)&(np.std(r["trace"],1)>.005)
            if q.any():
                ix=np.flatnonzero(q);v={k:a[q] for k,a in r.items()};p=self._project(v)[:,self.source]
                real=u[q,self.source];co=correlation(real,p);sham=correlation(real,shift(p,self.fs//3))
                q[ix]&=(co>=.25)&(co-sham>=.10)
        if not q.any():return out,stats
        bank=lagbank(u[q,self.source],self.fs);d=bank[:,self.lag,:]*self.weight[None,:,None]
        agree=correlation(oc.predictor(x[q],self.fs),d)
        d*=np.clip((agree-.05)/.4,0,1)[:,:,None]
        d,s=io.bounded(x[q],d,self.fs,self.lap,self.basis)
        good=oc.valid(x[q]-d,e[q]);d[~good]=0;out[q]-=d
        stats["active"][q]=np.any(d!=0,axis=(1,2))
        for k,v in s.items():stats[k][q]=np.where(good,v,0)
        return out,stats

class PersonalDemix:
    def __init__(self,names,fs,lap=None):
        self.names=tuple(names);self.fs=fs;self.lap=lap;self.joint={};self.physical={}
    def fit(self,fit,tune,check,kinds=(1,2,3),physical=True):
        self.joint={k:TemporalTemplate(self.names,self.fs,k,lap=self.lap).fit(fit,tune,check) for k in kinds}
        self.physical={k:TemporalTemplate(self.names,self.fs,k,"physical",self.lap).fit(fit,tune,check) for k in kinds} if physical else {}
        return self
    def metadata(self):return dict(joint={k:v.meta for k,v in self.joint.items()},physical={k:v.meta for k,v in self.physical.items()})
    def apply(self,r,mode="joint",known=True):
        x=r["x"];z=x.copy();stats={k:np.zeros(len(x)) for k in io.KEYS};stats["active"]=np.zeros(len(x),bool)
        m=self.joint if mode=="joint" else self.physical
        if mode=="physical" and not known and len(m)!=1:raise ValueError("Unlabeled physical type ambiguous")
        for k,expert in m.items():
            q=r["opt"]==k if known or mode=="joint" else np.ones(len(x),bool)
            if not q.any():continue
            v,s=expert.apply({j:a[q] for j,a in r.items()});z[q]=v
            for j,a in s.items():stats[j][q]=a
        return z,stats
