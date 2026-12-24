"""Independent posterior state classification and fail-closed research veto.
A state is a baseline-context estimate, never a motion label or permission.
No electrode overlap, future EEG, or cue labels in state predictions.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import state_trajectory as t

CONFIDENCE=.80
MARGIN=.25
MIN_SAMPLES=12
UNKNOWN="unknown"

def inputs(r):
    n=len(r["tick"])
    if "posterior" not in r or "p_ok" not in r:return np.full((n,8),np.nan),np.zeros(n,bool)
    v=np.asarray(r["posterior"],float);q=np.asarray(r["p_ok"],bool)
    if v.shape!=(n,8) or q.shape!=(n,):raise ValueError("Posterior dimensions")
    return v,q&np.isfinite(v).all(1)

class Router:
    """Per-person context classifier fit only on independently labelled rest/
    cognition references. Fixed probability/margin and per-class in-distribution
    distance; not a calibrated posterior probability or formal OOD guarantee.
    """
    def __init__(self,references):
        self.stats={};self.model=None;self.scaler=None
        x=[];y=[];w=[]
        for state,rows in sorted(references.items()):
            if state==UNKNOWN:continue
            vs=[];total=0;quality=0
            for r in rows:
                v,q=inputs(r);total+=len(q);quality+=int(q.sum())
                # Nonoverlapping 1s samples on original clock.
                ix=q&(r["tick"]%4==0);vs.extend(v[ix])
            if not total or quality<.5*total or len(vs)<MIN_SAMPLES:continue
            a=np.asarray(vs);med,scale=t.robust(a)
            dist=np.sqrt(np.mean(((a-med)/scale)**2,axis=1))
            radius=float(np.clip(np.quantile(dist,.95),1.,4.))
            self.stats[state]=(med,scale,radius,len(a))
            x.extend(a);y.extend([state]*len(a));w.extend([1/len(a)]*len(a))
        if len(self.stats)<2:return
        x=np.asarray(x);w=np.asarray(w);w*=len(w)/w.sum()
        self.scaler=StandardScaler().fit(x,sample_weight=w)
        self.model=LogisticRegression(C=.2,max_iter=500).fit(self.scaler.transform(x),y,sample_weight=w)

    def classify(self,r):
        """Return unthresholded and accepted state for the current past window."""
        v,q=inputs(r);n=len(q);raw=np.full(n,UNKNOWN,dtype="U20");accepted=raw.copy();confidence=np.full(n,np.nan)
        if self.model is None or not q.any():return raw,accepted,confidence
        idx=np.flatnonzero(q);p=self.model.predict_proba(self.scaler.transform(v[q]));j=p.argmax(1)
        names=self.model.classes_[j];raw[idx]=names
        top=p[np.arange(len(p)),j];confidence[idx]=top
        margin=top-np.sort(p,axis=1)[:,-2]
        for k,(med,scale,radius,_) in self.stats.items():
            dist=np.sqrt(np.mean(((v[q]-med)/scale)**2,axis=1))
            good=(names==k)&(top>=CONFIDENCE)&(margin>=MARGIN)&(dist<=radius)
            accepted[idx[good]]=k
        return raw,accepted,confidence

    def decisions(self,r):
        """Two nonoverlapping previous windows must agree and be high quality.
        The current posterior spectrum is never a routing feature.
        """
        raw,ok,p=self.classify(r);_,q=inputs(r)
        n=len(q);result=np.full(n,UNKNOWN,dtype="U20")
        # Context at t-8 and t-4, with all intervening original ticks present.
        if n<=8:return result
        valid=t.consecutive(q,r["tick"],8);ix=np.flatnonzero(valid)
        k=ix[(ok[ix-4]==ok[ix-8])&(ok[ix-4]!=UNKNOWN)]
        result[k]=ok[k-4]
        return result

def routed_features(r,profiles,router):
    """Exact v5.2 pooled reference as fallback; replace only known-state
    baseline/scale, keep motor trajectory geometry and dimensionality unchanged.
    """
    base,_=t.features(r,profiles,"pooled");n=len(base)
    decisions=np.full(n,UNKNOWN,dtype="U20") if router is None else router.decisions(r)
    decisions[~np.isfinite(base).all(1)]=UNKNOWN
    for name in np.unique(decisions):
        if name not in profiles:decisions[decisions==name]=UNKNOWN
    if not profiles or np.all(decisions==UNKNOWN):return base,decisions
    v,_=t.logpower(r)
    for name in sorted(set(decisions)-{UNKNOWN}):
        ix=np.flatnonzero(decisions==name);pr=profiles[name]
        z=[t.local((pr["center"]-v[ix])/pr["scale"])]
        z.extend(t.local((v[ix-k]-v[ix])/pr["scale"]) for k in t.LAGS)
        base[ix]=np.clip(np.concatenate(z,axis=-1).reshape(len(ix),-1),-8,8)
    return base,decisions

def training_samples(rows,features,side):
    x=[];y=[];group=[];mass=[]
    for r,v in zip(rows,features,strict=True):
        eligible=np.isfinite(v).all(1)&(r["y"]>=0)
        for k in np.unique(r["trial"][eligible]):
            for target in (0,1):
                ix=np.flatnonzero(eligible&(r["trial"]==k)&((r["y"]==side)==bool(target)))
                if not len(ix):continue
                ix=ix[np.linspace(0,len(ix)-1,min(6,len(ix))).astype(int)]
                x.extend(v[ix]);y.extend([target]*len(ix));group.extend([(r["person"],target)]*len(ix));mass.extend([1/len(ix)]*len(ix))
    if set(y)!={0,1}:raise ValueError("No independent positive/negative trials")
    sums={}
    for k,w in zip(group,mass):sums[k]=sums.get(k,0)+w
    w=np.asarray([a/sums[k] for k,a in zip(group,mass)]);w*=len(w)/w.sum()
    return np.asarray(x),np.asarray(y),w

class RoutedWitness:
    """Same regularization and class/trial weighting as v5.2, with independently routed features."""
    def __init__(self,rows,profiles,routers):
        self.heads={}
        feat=[routed_features(r,profiles.get(r["person"],{}),routers.get(r["person"]))[0] for r in rows]
        for side in (1,2):
            try:x,y,w=training_samples(rows,feat,side)
            except ValueError:continue
            scaler=StandardScaler().fit(x,sample_weight=w)
            model=LogisticRegression(C=.1,max_iter=500).fit(scaler.transform(x),y,sample_weight=w)
            self.heads[side]=(scaler,model)
    def score(self,r,p,router):
        v,states=routed_features(r,p,router);q=np.isfinite(v).all(1);out=np.full((len(v),2),np.nan)
        for side,(scaler,model) in self.heads.items():
            if q.any():out[q,side-1]=model.predict_proba(scaler.transform(v[q]))[:,1]
        return out,states

def combine(shared,personal,r,p,router):
    a,state=shared.score(r,p,router)
    if personal is not None:
        b,_=personal.score(r,p,router);q=np.isfinite(a)&np.isfinite(b);a[q]=.5*a[q]+.5*b[q]
    return a,state

def veto_only(r,base,pooled,routed,state,threshold=.60):
    """Prefix of an existing same-direction episode only. If corroboration
    fails, suppress the remainder of that parent episode: no split/restart,
    no addition, no flip, no asynchronous rescue.
    """
    base=np.asarray(base);state=np.asarray(state);pc=t.commands(r,pooled,threshold);sc=t.commands(r,routed,threshold)
    n=len(base)
    if base.shape!=(len(r["tick"]),) or state.shape!=base.shape or not np.isin(base,[0,1,2]).all():raise ValueError("Command dimensions")
    out=np.zeros_like(base);active=False
    for i,c in enumerate(base):
        if c==0:active=False;continue
        if i==0 or r["tick"][i]!=r["tick"][i-1]+1 or c!=base[i-1]:active=True
        active=bool(active and state[i]!=UNKNOWN and pc[i]==c and sc[i]==c)
        if active:out[i]=c
    return out
