"""Offline autonomous whole-trial calibration budget and date-stability audit.

No future record is consulted in profile selection. A fixed, separately charged
monitoring set measures discrimination and reliability, not device safety.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from . import personal_reliability as pr, independent_intent as ii

BUDGETS=(5,10,20,40)
MONITOR=10
MODES=("plain","stable","date_stable")
ANCHOR=5
@dataclass
class Profile:
    beta: np.ndarray
    slope: float=1.
    offset: float=0.
    def score(self,x,calibrated=True):
        p=pr.predict(x,self.beta)
        if calibrated:
            q=np.isfinite(p);p[q]=expit(self.slope*logit(np.clip(p[q],1e-8,1-1e-8))+self.offset)
        return p

def folds(r,mask):
    """Whole trial, chronological within each class/task; no window leakage."""
    out=np.full(len(mask),-1,int)
    for c in (0,1):
        for task in sorted(set(r["task"][mask&(r["y"]==c)])):
            q=mask&(r["y"]==c)&(r["task"]==task)
            groups={}
            for i in np.flatnonzero(q):groups.setdefault((str(r["record"][i]),int(r["trial"][i])),[]).append(i)
            rows=sorted(groups.values(),key=lambda a:(int(r["session"][a[0]]),int(r["run"][a[0]]),int(r["trial"][a[0]]),str(r["record"][a[0]])))
            for j,a in enumerate(rows):out[a]=j%2
    return out

def effect(r,x,mask,minimum=2):
    X,y,counts=pr.trial_means(r,x,mask)
    if min(counts)<minimum:return None
    a,b=X[y==0],X[y==1]
    return (b.mean(0)-a.mean(0))/np.maximum(np.sqrt((a.var(0)+b.var(0))/2),.5)

def agreement(a,b):
    if a is None or b is None:return None
    strength=np.minimum(np.abs(a),np.abs(b))
    # Sign-consistent magnitude in [0,1]; weak evidence never treated as stable.
    return np.where(a*b>0,strength/(strength+.5),0.)

def penalty(r,x,mask,stable,anchor_effect=None):
    v=np.full(x.shape[1],8.)
    if stable:
        f=folds(r,mask);a=effect(r,x,mask&(f==0));b=effect(r,x,mask&(f==1));g=agreement(a,b)
        if g is not None:v=4.+28.*(1.-g)
        else:v=np.full(x.shape[1],32.)
    if anchor_effect is not None:
        g=agreement(effect(r,x,mask),anchor_effect)
        v=np.full(x.shape[1],32.) if g is None else 4.+28.*(1.-g)
    return np.r_[v,2.]

def calibrator(r,p,mask):
    """Positive slope bounded, regularized on *out-of-fold* training trials.
    Calibration evaluated separately on later records. No AUC change intended.
    """
    X,y,c=pr.trial_means(r,np.asarray(p)[:,None],mask)
    if min(c)<3:return 1.,0.
    l=logit(np.clip(X[:,0],1e-6,1-1e-6));w=np.array([min(c)/c[k] for k in y])
    def loss(v):
        z=l*v[0]+v[1];return np.sum(w*(np.logaddexp(0,z)-y*z))+4*(v[0]-1)**2+4*v[1]**2
    z=minimize(loss,[1.,0.],bounds=[(.25,4.),(-2.,2.)],method="L-BFGS-B")
    return tuple(map(float,z.x)) if z.success and np.isfinite(z.x).all() else (1.,0.)

def fit_profile(r,x,prior,budget,mode,anchor_effect=None):
    if mode not in MODES:raise ValueError("mode")
    m,_,ann=pr.trial_budget(r,budget);minimum=max(3,int(np.ceil(.6*budget)))
    if min(ann)!=budget or (mode=="date_stable" and anchor_effect is None):return None,dict(annotated=ann,usable=[0,0],oof=False)
    b,c=pr.anchored(r,x,m,prior,penalty(r,x,m,mode=="stable",anchor_effect if mode=="date_stable" else None),minimum)
    if b is None:return None,dict(annotated=ann,usable=c,oof=False)
    f=folds(r,m);oof=np.full(len(m),np.nan);ok=[]
    for j in (0,1):
        train=m&(f!=j);test=m&(f==j)
        # Every coefficient and stability penalty fitted excluding the scored fold.
        a,_=pr.anchored(r,x,train,prior,penalty(r,x,train,mode=="stable",anchor_effect if mode=="date_stable" else None),2)
        ok.append(a is not None)
        if a is not None:oof[test]=pr.predict(x[test],a)
    slope,offset=calibrator(r,oof,m) if all(ok) else (1.,0.)
    return Profile(b,slope,offset),dict(annotated=ann,usable=c,oof=all(ok),slope=slope,offset=offset)

def metrics(r,p,mask=None):
    """Balanced whole-trial metrics, not unbalanced window-level accuracy."""
    mask=np.ones(len(r["y"]),bool) if mask is None else np.asarray(mask,bool)
    X,y,c=pr.trial_means(r,np.asarray(p)[:,None],mask)
    if min(c)<3:return dict(auc=None,brier=None,log_loss=None,false_positive=None,recall=None,counts=c)
    p=X[:,0];neg=p[y==0];pos=p[y==1]
    return dict(auc=float(roc_auc_score(y,p)),brier=float((np.mean(neg**2)+np.mean((1-pos)**2))/2),
        log_loss=float(-(np.log(np.clip(1-neg,1e-8,1)).mean()+np.log(np.clip(pos,1e-8,1)).mean())/2),
        false_positive=float(np.mean(neg>=.5)),recall=float(np.mean(pos>=.5)),counts=c)

def adequate(a,shared):
    return (a["auc"] is not None and shared["auc"] is not None and a["counts"]==shared["counts"]
        and a["auc"]>=max(.60,shared["auc"]+.025) and a["brier"]<=shared["brier"]+.01
        and a["false_positive"]<=shared["false_positive"])

def shared_adequate(a):
    return a["auc"] is not None and a["auc"]>=.70 and a["brier"]<=.20 and a["false_positive"]<=.20

def monitor_partition(monitor,base):
    """5 per class for effect stability, then 10 distinct trials for monitoring."""
    anchor,_,ann=pr.trial_budget(monitor,ANCHOR)
    remain=ii.subset(monitor,~anchor)
    if len(remain["y"]):
        q,_,counts=pr.trial_budget(remain,MONITOR)
        rest=ii.subset(remain,q)
    else:rest=remain;counts=[0,0]
    ae=effect(monitor,base.vectors(monitor),anchor,3) if min(ann)==ANCHOR else None
    return ae,rest,ann,counts

def selection(early,monitor,base):
    """Simulated sequential budget; monitor costs five anchor and ten distinct validation annotations per class.
    Same monitor labels are reused at each look, so selected monitor performance
    is optimistic. Final later record is untouched until after selection.
    """
    pr.check_partitions(early,monitor)
    x=base.vectors(early);ae,validation,anchor_ann,ann=monitor_partition(monitor,base);v=base.vectors(validation);prior=np.r_[base.coef,base.bias]
    shared=Profile(prior)
    sm=metrics(validation,shared.score(v))
    complete=min(ann)==MONITOR and min(sm["counts"])>=6
    result=dict(selected_budget=0,selected_mode="shared",calibrated=False,train_spent=[0,0],
        anchor_annotated=anchor_ann,anchor_available=ae is not None,monitor_annotated=ann,monitor_usable=sm["counts"],monitor_complete=complete,shared=sm,attempts={},reason="monitor_unavailable")
    if not complete:return shared,result
    if shared_adequate(sm):result["reason"]="shared_sufficient";return shared,result
    # Preregistered sequential stop. Each look compares raw and monotone OOF
    # calibrated scores; no validation-driven parameter fitting or threshold fitting.
    for budget in BUDGETS:
        train,_,counts=pr.trial_budget(early,budget);result["train_spent"]=counts
        if min(counts)<budget:result["reason"]="budget_unavailable";break
        a=effect(early,x,train);g=agreement(a,ae)
        row=dict(cross_record_agreement=None if g is None else float(np.mean(g)),modes={})
        result["attempts"][str(budget)]=row
        candidates=[]
        for mode in MODES:
            profile,meta=fit_profile(early,x,prior,budget,mode,ae)
            if profile is None:row["modes"][mode]=dict(metadata=meta);continue
            raw=metrics(validation,profile.score(v,False));cal=metrics(validation,profile.score(v,True))
            # Preserve discrimination AUC invariant under positive slope for
            # single-window scores; averaging probabilities can change trial AUC.
            row["modes"][mode]=dict(metadata=meta,raw=raw,calibrated=cal)
            for calibrated,metric in [(False,raw),(True,cal)]:
                # A low agreement is evidence against the stable variant, not
                # an extra hard veto on plain spatial evidence.
                if mode=="date_stable" and (g is None or np.mean(g)<.10):continue
                if adequate(metric,sm):candidates.append((metric["brier"],-metric["auc"],mode,calibrated,profile))
        if candidates:
            _,_,mode,c,profile=min(candidates,key=lambda t:t[:4])
            result.update(selected_budget=budget,selected_mode=mode,calibrated=c,reason="monitor_pass")
            return profile,result
        result["reason"]="no_monitor_gain"
    return shared,result

def check_three(a,b,c):
    pr.check_partitions(a,b);pr.check_partitions(a,c);pr.check_partitions(b,c)
    for u,v in ((a,b),(b,c)):
        first=max(zip(u["session"].tolist(),u["run"].tolist()))
        second=min(zip(v["session"].tolist(),v["run"].tolist()))
        if first>=second:raise ValueError("nonchronological partitions")

def audit_effect(early,monitor,held,base,budget):
    """Descriptive late-date stability, never used for selection."""
    if not budget:return dict(early_monitor=None,early_held=None,monitor_held=None)
    m,_,_=pr.trial_budget(early,budget);q,_,_=pr.trial_budget(monitor,MONITOR)
    a=effect(early,base.vectors(early),m);b=effect(monitor,base.vectors(monitor),q)
    c=effect(held,base.vectors(held),np.ones(len(held["y"]),bool))
    def value(u,v):
        g=agreement(u,v);return None if g is None else float(g.mean())
    return dict(early_monitor=value(a,b),early_held=value(a,c),monitor_held=value(b,c))
