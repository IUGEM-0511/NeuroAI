"""v7.5: verify band evidence, then condition protected residualization.

Task labels are training annotations only. Inference routes by physical EEG
features, not protocol metadata. All activity remains offline research.
"""
from copy import copy
import numpy as np
from scipy.special import softmax, logit, expit
from sklearn.metrics import roc_auc_score
from . import independent_intent as ii, orthogonal_intent as oi, protected_intent as pi

BAND_INDEX={"mu":np.array([1,6,11]),"beta":np.array([2,3,4,7,8,9,12,13,14])}
REPRESENTATIONS=("absolute","relative","shape","spatial")
CONTEXT_CONFIDENCE=.60
CONTEXT_SHRINK=.25
EVIDENCE_MIN=.60

class BandHead(oi.Detector):
    """Separate lightweight band heads; spatial excludes common-mode power."""
    def __init__(self,band,representation):
        if band not in BAND_INDEX or representation not in REPRESENTATIONS:raise ValueError("band/representation")
        super().__init__("band_"+band+"_"+representation)
        self.band,self.representation=band,representation
    def raw(self,r):
        idx=BAND_INDEX[self.band];c=r["power"][:,:3];ref=r["reference"][:,:3]
        if self.representation=="relative":return ii.central(c-ref)[:,idx]
        if self.representation=="shape":return ii.central(oi.spectral_shape(c))[:,idx]
        if self.representation=="spatial":idx=idx[idx>=5]
        return ii.central(c)[:,idx]

def train_bands(r):
    return {f"{b}_{v}":BandHead(b,v).fit(r) for b in BAND_INDEX for v in REPRESENTATIONS}

def permute_annotations(r,seed):
    """Shuffle the complete annotated (label, task) tuple, not EEG or windows."""
    g=np.random.default_rng(seed);y=r["y"].copy();tasks=r["task"].copy()
    for rec in np.unique(r["record"]):
        ids=np.unique(r["trial"][r["record"]==rec]);q=[(r["record"]==rec)&(r["trial"]==t) for t in ids]
        val=[]
        for a in q:
            if np.unique(y[a]).size!=1 or np.unique(tasks[a]).size!=1:raise ValueError("mixed annotation")
            val.append((y[a][0],tasks[a][0]))
        for a,i in zip(q,g.permutation(len(q))):y[a],tasks[a]=val[i]
    return dict(r,y=y,task=tasks)

class ConditionalProjection(pi.ProtectedProjection):
    """Negative-context ridge experts with soft observed-feature routing.

    Each task fit uses centered negative within-record/phase variation; shrink
    toward shared regression. Training labels are not available at transform.
    Unsupported/ambiguous EEG is not corrected, including unseen cognitive states.
    """
    def fit(self,r,labels=None):
        y=r["y"] if labels is None else np.asarray(labels)
        super().fit(r,y)
        x=self.raw(r);n=(oi.sensor_features(r,"nuisance_shape")-self.nmean)/self.nscale
        valid=np.isfinite(x).all(1)&np.isfinite(n).all(1)
        w=ii.weights(r,valid,y);q=(y==0)&(w>0)
        contexts=[];means=[];scales=[];limits=[];coefs=[]
        for task in sorted(np.unique(r["task"][q])):
            a=q&(r["task"]==task)
            # Require multiple physically independent training participants.
            people={(str(d),int(p)) for d,p in zip(r["domain"][a],r["person"][a])}
            if len(people)<3 or a.sum()<60:continue
            try:X,N,v=oi.within_center(r,x,n,a,w)
            except ValueError:continue
            v=v/v.sum()
            B=np.linalg.solve((N.T*v)@N+(oi.RIDGE+CONTEXT_SHRINK)*np.eye(N.shape[1]),
                              (N.T*v)@X+CONTEXT_SHRINK*self.B)
            mean=np.average(n[a],axis=0,weights=w[a])
            var=np.maximum(np.average((n[a]-mean)**2,axis=0,weights=w[a]),.25)
            dist=np.mean((n[a]-mean)**2/var,axis=1)
            contexts.append(str(task));means.append(mean);scales.append(var)
            limits.append(float(np.quantile(dist,.95)));coefs.append(B)
        if not contexts:raise ValueError("no supported negative context")
        self.contexts=tuple(contexts);self.means=np.asarray(means);self.variances=np.asarray(scales)
        self.limits=np.asarray(limits);self.coefs=np.asarray(coefs)
        return self
    def route(self,r):
        n=(oi.sensor_features(r,"nuisance_shape")-self.nmean)/self.nscale
        finite=np.isfinite(n).all(1);weights=np.zeros((len(n),len(self.contexts)));active=np.zeros(len(n),bool)
        if finite.any():
            d=np.mean((n[finite,None,:]-self.means[None,:,:])**2/self.variances[None,:,:],axis=2)
            # Diagonal Gaussian distance and variance penalty; equal context priors.
            logits=-.5*(d+np.mean(np.log(self.variances),axis=1))*n.shape[1]
            p=softmax(logits,axis=1);best=np.argmax(p,axis=1)
            in_support=d<=self.limits[None,:]
            ok=(p.max(1)>=CONTEXT_CONFIDENCE)&in_support[np.arange(len(p)),best]
            # Discard unsupported experts, normalize only accepted rows.
            p=p*in_support;weights[finite]=np.divide(p,p.sum(1,keepdims=True),out=np.zeros_like(p),where=p.sum(1,keepdims=True)>0)*ok[:,None]
            active[finite]=ok
        return n,weights,active
    def corrections(self,r):
        n,w,active=self.route(r);d=np.full((len(n),30),np.nan)
        finite=np.isfinite(n).all(1)
        d[finite]=np.einsum("ik,ikj->ij",w[finite],np.einsum("ij,kjl->ikl",n[finite],self.coefs))
        safe=d-(d@self.U)@self.U.T
        return d,safe,w,active
    def transform(self,r):
        _,safe,_,_=self.corrections(r)
        return self.raw(r)-self.strength*safe
    def dump(self):
        return dict(**super().dump(),contexts=self.contexts,means=self.means.tolist(),variances=self.variances.tolist(),
                    limits=self.limits.tolist(),context_coefs=self.coefs.tolist(),confidence=CONTEXT_CONFIDENCE,shrink=CONTEXT_SHRINK)

def train_grid(r):
    p=ConditionalProjection().fit(r)
    return {s:pi.ProtectedDetector(s).fit(r,projection=p) for s in pi.STRENGTHS}

def calibration_halves(r):
    a,b=pi.trial_partition(r,r["y"])
    return ii.subset(r,a),ii.subset(r,b)

def assess(head,fit,valid):
    """Evaluate the frozen shared head adapted on the first, disjoint half."""
    profile,used=head.adapt(fit,10)
    score=head.score(valid,profile)
    metric=ii.matched_auc(valid,score)
    _,_,counts=oi.trial_means(valid,head.vectors(valid),valid["y"],10)
    # A matched whole-trial score (not pseudo-replicated 1s windows).
    vals,t,_=oi.trial_means(valid,score[:,None],valid["y"],10)
    trial_auc=float(roc_auc_score(t,vals[:,0])) if min(counts)>=6 and len(np.unique(t))==2 else None
    ok=profile is not None and min(counts)>=6 and metric["auc"] is not None and metric["coverage"]>=.75 and trial_auc is not None
    return dict(auc=metric["auc"],trial_auc=trial_auc,coverage=metric["coverage"],fit_counts=used,validation_counts=counts,valid=bool(ok)),score

def choose(grid,base,cal):
    """Compare equal budget/partition; alpha zero or baseline if not warranted."""
    fit,val=calibration_halves(cal)
    b,bs=assess(base,fit,val);z,zs=assess(grid[0.],fit,val)
    # Match on identical validation windows; use the same paired denominator.
    choice=0.;stats={}
    for s,h in grid.items():
        v,vs=assess(h,fit,val)
        pair=ii.comparable(val,{"base":bs,"zero":zs,"candidate":vs})
        v["paired_auc"]={k:a["auc"] for k,a in pair.items()}
        v["paired_coverage"]=pair["candidate"]["coverage"]
        common=np.isfinite(bs)&np.isfinite(zs)&np.isfinite(vs)
        pair_trials={}
        for k,score in (("base",bs),("zero",zs),("candidate",vs)):
            a,t,counts=oi.trial_means(val,np.where(common,score,np.nan)[:,None],val["y"],10)
            pair_trials[k]=float(roc_auc_score(t,a[:,0])) if min(counts)>=6 else None
        v["paired_trial_auc"]=pair_trials
        dep=oi.nuisance_dependence(val,h.projector);v["dependence"]=dep
        _,_,active=h.projector.route(val);v["routed_fraction"]=float(active.mean()) if len(active) else 0.
        stats[str(s)]=v
        if s and z["valid"] and v["valid"] and v["paired_coverage"]>=.75 and all(a is not None for a in (*v["paired_auc"].values(),*pair_trials.values())):
            if v["paired_auc"]["candidate"]>=v["paired_auc"]["zero"] and pair_trials["candidate"]>=pair_trials["zero"] and dep["before"] is not None and dep["after"]<dep["before"]:
                choice=s
    h=grid[choice];v=stats[str(choice)]
    # More conservative comparison explicitly retains the old spatial baseline.
    use_cond=bool(choice>0 and b["valid"] and v["valid"] and v["paired_auc"]["base"] is not None
                  and v["paired_auc"]["candidate"]>=v["paired_auc"]["base"] and v["paired_trial_auc"]["base"] is not None
                  and v["paired_trial_auc"]["candidate"]>=v["paired_trial_auc"]["base"])
    return h,h if use_cond else base,dict(strength=choice,selected="conditional" if use_cond else "specific",candidates=stats,specific=b)

def validate_bands(heads,cal):
    """Qualify evidence using earlier disjoint whole trial halves only."""
    fit,val=calibration_halves(cal);res={};chosen={}
    for b in BAND_INDEX:
        names=[f"{b}_{v}" for v in REPRESENTATIONS]
        for n in names:
            h=heads[n];d,_=assess(h,fit,val)
            # Require the second half to independently reproduce the direction
            # learned on the first, in the shared standardized feature space.
            a,ta,ca=oi.trial_means(fit,h.vectors(fit),fit["y"],10)
            v,tv,cv=oi.trial_means(val,h.vectors(val),val["y"],10)
            cosine=None
            if min(ca+cv)>=6:
                u=a[ta==1].mean(0)-a[ta==0].mean(0);w=v[tv==1].mean(0)-v[tv==0].mean(0)
                den=np.linalg.norm(u)*np.linalg.norm(w)
                if den>1e-12:cosine=float(u@w/den)
            d["cosine"]=cosine
            d["qualified"]=bool(d["valid"] and d["auc"]>=EVIDENCE_MIN and d["trial_auc"]>=EVIDENCE_MIN and cosine is not None and cosine>=.5)
            res[n]=d
        eligible=[n for n in names if res[n]["qualified"]]
        chosen[b]=max(eligible,key=lambda n:min(res[n]["auc"],res[n]["trial_auc"])) if eligible else None
    return dict(metrics=res,selected=chosen)

def combine(base,band_scores):
    """Exploratory bounded fusion. A missing/unqualified witness never substitutes."""
    base=np.asarray(base,float);out=base.copy()
    if not band_scores:return out
    q=np.isfinite(base)
    for s in band_scores:q &= np.isfinite(s)
    if q.any():
        clip=lambda x:logit(np.clip(x,1e-6,1-1e-6))
        out[q]=expit(.75*clip(base[q])+.25*np.mean([clip(s[q]) for s in band_scores],axis=0))
    out[~q]=np.nan
    return out

def quality(r):
    """Descriptive physical window/relative-reference coverage and effect spread."""
    p=r["power"][:,:3];ref=r["reference"][:,:3]
    result={}
    for band,idx in (("mu",[1]),("beta",[2,3,4])):
        x=p[:,:,idx];z=(p-ref)[:,:,idx];a=np.isfinite(x).all((1,2));b=np.isfinite(z).all((1,2))
        effects=[]
        for g in ii.groups(r,b):
            pos=g&(r["y"]==1);neg=g&(r["y"]==0)
            if min(pos.sum(),neg.sum())<3:continue
            effects.append(float(z[pos].mean()-z[neg].mean()))
        result[band]=dict(absolute_coverage=float(a.mean()),relative_coverage=float(b.mean()),
             effect_median=float(np.median(effects)) if effects else None,
             effect_abs_median=float(np.median(np.abs(effects))) if effects else None,
             negative_effect_strata=int(np.sum(np.array(effects)<0)),strata=len(effects))
    return result

def shared_audit(r,p):
    """Matched observational motor-vs-task difference, proposed vs safe correction.

    Task labels ONLY for retrospective stratification; no causal source claim.
    """
    x=p.raw(r);d,s,w,active=p.corrections(r)
    z=np.isfinite(x).all(1)&np.isfinite(d).all(1)
    result={}
    for task in np.unique(r["task"][r["y"]==0]):
        rows=[]
        for g in ii.groups(r,z):
            a=g&(r["y"]==1);b=g&(r["y"]==0)&(r["task"]==task)
            if min(a.sum(),b.sum())<3:continue
            diff=lambda v:v[a].mean(0)-v[b].mean(0)
            rows.append(np.stack([diff(x),diff(d),diff(s)])[:,15:20]*p.xscale[15:20])
        if rows:
            v=np.stack(rows).mean(0);result[str(task)]=dict(strata=len(rows),raw=v[0].tolist(),proposed=v[1].tolist(),safe=v[2].tolist())
    prediction=np.asarray(p.contexts)[w.argmax(1)]
    negative=r["y"]==0;known=negative&np.isin(r["task"],p.contexts)
    confusion={}
    for task in sorted(np.unique(r["task"][negative])):
        q=negative&(r["task"]==task)
        confusion[str(task)]=dict(windows=int(q.sum()),routed=int((q&active).sum()),
            assignments={k:int((q&active&(prediction==k)).sum()) for k in p.contexts})
    return dict(tasks=result,routed=int(active.sum()),windows=len(x),
       routed_by_context={k:int(((prediction==k)&active).sum()) for k in p.contexts},
       negative_context_confusion=confusion,known_negative_windows=int(known.sum()),
       correctly_routed_known_negative=int((known&active&(prediction==r["task"])).sum()),
       unknown_negative_windows=int((negative&~known).sum()),unknown_negative_routed=int((negative&~known&active).sum()),
       motor_windows=int((~negative).sum()),motor_routed=int((~negative&active).sum()))
