"""Type-specific EOG confidence and spatial nuisance estimates, offline only.

Optical types are calibration labels and an optional independent current
window gate. They are never motor-direction inputs. Unknown/multiple labels
or conflicting confidence abstain. One physical HEO cannot guarantee full
three-type identifiability.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from . import identifiable_ocular as io, ocular_correction as oc, physio_ocular as po, spatial_ocular as so
from .ocular_events import CLASSES
TYPES=(1,2,3)
ARMS=("raw","fixed","pooled","typed_eog","typed_joint")
def features(e,fs):
    f=io.eye_features(e,fs);q=np.isfinite(f).all(1);out=np.full((len(e),f.shape[1]+4*e.shape[1]),np.nan)
    if q.any():
        z=oc.predictor(e[q],fs);a=np.sqrt(np.mean(z*z,2));peak=np.max(abs(z),axis=2)
        # Morphology (physical EOG only; positive/negative peaks, transient
        # duration and relative derivative), independent of movement labels.
        out[q]=np.concatenate([f[q],np.max(z,2)/np.maximum(peak,.01),np.min(z,2)/np.maximum(peak,.01),
            np.mean(abs(z)>=.5*peak[:,:,None],2),np.log(np.maximum(peak/np.maximum(a,.01),.01))],axis=1)
    return out
class TypeConfidence:
    def __init__(self):self.models={};self.metadata={}
    def fit(self,fit,tune,check):
        self.models={};self.metadata={}
        for k in TYPES:
            ff,fy=fit;tf,ty=tune;cf,cy=check
            def binary(y):return np.where(y<0,-1,(y==k).astype(int))
            # Balanced one-vs-rest, includes the other two eye types as negatives.
            m=io.EyeConfidence().fit(ff,binary(fy)).tune(tf,binary(ty));conf=m.confirm(cf,binary(cy))
            # Separately inspect type-specific confusion; a supported competing
            # class cannot have >20% false accept on confirmation.
            by={}
            p=m.score(cf);ok=m.threshold is not None
            for j in range(4):
                q=(cy==j)&np.isfinite(p);by[CLASSES[j]]=dict(n=int(q.sum()),accepted=int((q&(p>=m.threshold)).sum()) if ok else None)
            ready=bool(conf and conf["pass"] and all(v["n"]<8 or v["accepted"]<=.20*v["n"] for j,v in by.items() if j!=CLASSES[k]))
            self.models[k]=m;self.metadata[k]=dict(ready=ready,threshold=m.threshold,tune=m.selected,confirmation=conf,confirmation_by_type=by)
        return self
    def scores(self,f):return np.stack([self.models[k].score(f) if k in self.models else np.full(len(f),np.nan) for k in TYPES],axis=1)
    def choose(self,f):
        s=self.scores(f);a=np.zeros_like(s,bool)
        for j,k in enumerate(TYPES):
            if self.metadata.get(k,{}).get("ready"):a[:,j]=np.isfinite(s[:,j])&(s[:,j]>=self.models[k].threshold)
        return np.where(a.sum(1)==1,np.argmax(a,1)+1,0),s
    def audit(self,f,y):
        r={};p=self.scores(f);pred,_=self.choose(f)
        for j,k in enumerate(TYPES):
            a=(y>=0)&np.isfinite(p[:,j]);yn=(y[a]==k)
            r[CLASSES[k]]=dict(auc=float(roc_auc_score(yn,p[a,j])) if len(np.unique(yn))==2 else None,positive=int(yn.sum()),negative=int((~yn).sum()),accepted=int(((y==k)&(pred==k)).sum()),false_accept=int(((y>=0)&(y!=k)&(pred==k)).sum()),ready=bool(self.metadata.get(k,{}).get("ready")))
        return r
def lagged(e,fs):
    z=oc.predictor(e,fs);d=max(1,int(round(.02*fs)));a=np.zeros_like(z);b=np.zeros_like(z);a[...,d:]=z[...,:-d];b[...,:-d]=z[...,d:]
    return np.concatenate([a,z,b],axis=1)
def eog_mask(e,fs):
    u=oc.predictor(e,fs);a=np.sqrt(np.mean(u*u,axis=1));p=a.max(1,keepdims=True)
    return np.clip((a/np.maximum(p,.01)-.15)/.55,0,1)
class Transfer:
    def __init__(self,fs,names):
        self.fs=fs;self.names=tuple(names);self.coef=None;self.gains=np.zeros(len(names));self.meta={}
    def fit(self,fit,tune,check,kind):
        def part(r,positive):
            q=oc.valid(r["x"],r["e"])&(r["y"]==0)&((r["opt"]==kind) if positive and kind>0 else (r["opt"]>0) if positive else (r["opt"]==0))
            return r["x"][q],r["e"][q],r["mask"][q]
        f,t,c=[part(r,True) for r in (fit,tune,check)];rt,rc=[part(r,False) for r in (tune,check)]
        self.gains[:]=0;self.coef=None
        counts=[len(a[0]) for a in (f,t,c,rt,rc)]
        self.meta=dict(counts=counts,ready=False)
        if min(counts)<8:return self
        def u(a,mask=True):return lagged(a[1],self.fs)*(a[2][:,None,:] if mask else 1)
        xx,ee,mask=f;z=u(f).transpose(0,2,1).reshape(-1,u(f).shape[1]);y=oc.center(xx).transpose(0,2,1).reshape(-1,xx.shape[1]);scale=np.maximum(np.sqrt(np.mean(z*z,0)),.01);w=z/scale
        self.coef=np.linalg.solve(w.T@w/len(w)+.15*np.eye(w.shape[1]),w.T@y/len(w))/scale[:,None]
        def pair(a,pos):return oc.predictor(a[0],self.fs),np.einsum("net,ec->nct",u(a,pos),self.coef)
        def benefit(a,g):z,p=a;return np.sum(z*z-(z-p*g)**2,2)/np.maximum(np.sum(z*z,2),1)
        def cost(a,g):z,p=a;return np.sum((p*g)**2,2)/np.maximum(np.sum(z*z,2),1)
        a,b,c,d=pair(t,True),pair(rt,False),pair(c,True),pair(rc,False)
        score=np.stack([np.median(benefit(a,g),0)-.5*np.median(cost(b,g),0) for g in io.GRID]);g=np.array(io.GRID)[np.argmax(score,0)]
        vb=benefit(c,g[None,:,None]);vc=cost(d,g[None,:,None]);blocks=np.stack([np.median(vb[i:i+4],0) for i in range(0,len(vb)-3,4)])
        stable=(blocks>0).mean(0);self.gains=np.where((np.median(vb,0)-.5*np.median(vc,0)>.02)&(stable>=.6),g,0)
        self.meta.update(ready=bool(self.gains.any()),gains=self.gains.tolist(),confirmation_stability=stable.tolist())
        return self
    def delta(self,x,e,mask):
        if not self.meta.get("ready"):return np.zeros_like(x)
        pred=np.einsum("net,ec->nct",lagged(e,self.fs),self.coef)*mask[:,None,:]
        z=oc.center(x);agree=np.sum(z*pred,2)/np.sqrt(np.maximum(np.sum(z*z,2)*np.sum(pred*pred,2),1e-12))
        return pred*self.gains[None,:,None]*(agree>.05)[:,:,None]
class TypedOcular:
    def __init__(self,names,fs):
        self.fs=fs;self.names=tuple(names);self.lap=so.laplacian(self.names);self.basis=io.rhythm_basis(fs);self.conf=TypeConfidence();self.experts={};self.pooled=None;self.fixed=None
    def fit(self,fit,tune,check):
        self.conf.fit(*[(features(r["e"],self.fs),r["opt"]) for r in (fit,tune,check)])
        self.experts={k:Transfer(self.fs,self.names).fit(fit,tune,check,k) for k in TYPES}
        self.pooled=Transfer(self.fs,self.names).fit(fit,tune,check,0)
        # Matched v5.9-style binary confidence/generic gains, not same training
        # records as v5.9 BNCI. Fixed comparator uses same eligible fit windows.
        q=(fit["y"]==0)&(fit["opt"]>0)&oc.valid(fit["x"],fit["e"])
        self.fixed=po.AdaptiveOcular.fit_regression(fit["x"][q],fit["e"][q],self.fs,True)
        def parts(r):
            q=r["y"]==0;pos=q&(r["opt"]>0);neg=q&(r["opt"]==0);return (r["x"][pos],r["e"][pos]),(r["x"][neg],r["e"][neg])
        self.generic=io.IdentifiableOcular(self.names,self.fs).fit(*(a for r in (fit,tune,check) for a in parts(r)))
        return self
    def meta(self):
        return dict(confidence=self.conf.metadata,transfer={k:v.meta for k,v in self.experts.items()},pooled=self.pooled.meta,generic=self.generic.meta,fixed_ready=self.fixed.coef is not None)
    def apply(self,r):
        x,e=r["x"],r["e"];q=oc.valid(x,e);arms={k:x.copy() for k in ARMS};score=features(e,self.fs);pred,probs=self.conf.choose(score);pred[~q]=0
        stat={k:np.zeros(len(x)) for k in io.KEYS};stat.update(type_pred=pred,confidence=probs,typed_eog_active=np.zeros(len(x),bool),typed_joint_active=np.zeros(len(x),bool))
        arms["fixed"]=so.fixed(self.fixed,x,e)
        a,_,_=self.generic.apply(x,e);arms["pooled"]=a["identifiable"]
        for k in TYPES:
            m=self.experts[k]
            if not m.meta.get("ready"):continue
            for joint,arm in ((False,"typed_eog"),(True,"typed_joint")):
                use=q&(pred==k)
                if joint:use&=r["opt"]==k
                if not use.any():continue
                mask=r["mask"][use] if joint else eog_mask(e[use],self.fs)
                d=m.delta(x[use],e[use],mask);d,s=io.bounded(x[use],d,self.fs,self.lap,self.basis)
                # A corrected sample that becomes unusable reverts exactly.
                v=x[use]-d;good=oc.valid(v,e[use]);d[~good]=0
                arms[arm][use]=x[use]-d;stat[arm+"_active"][use]=np.any(d!=0,axis=(1,2))
                # Max per-window across both bounded candidate arms.
                for j,a in s.items():stat[j][use]=np.maximum(stat[j][use],np.where(good,a,0))
        return arms,q,stat
