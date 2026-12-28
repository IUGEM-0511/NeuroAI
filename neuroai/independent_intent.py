"""Independent detection before direction, with protocol-matched negative controls.

Scalp EEG power is not a causal observer of intention. Offline research only.
The direction decoder in spatial_contrast is unchanged.
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

MODES=("central","relative","specific","hybrid")
CONTROLS=("metadata","pre","nuisance","cue")
SEEDS=(72001,72002,72003)
BUDGET=10
MARGIN=.025
MIN_COVERAGE=.75

def central(x):
    """Common-mode ERD, midline/lateral contrast, and lateral asymmetry."""
    if x.ndim!=3 or x.shape[1:]!=(3,5):raise ValueError("physical C3/Cz/C4 order")
    l,m,r=x[:,0],x[:,1],x[:,2]
    return np.c_[x.mean(1),m-(l+r)/2,l-r]

def features(r,mode):
    p=r["power"];c=p[:,:3];ref=r["reference"][:,:3]
    if mode=="central":return central(c)
    if mode=="relative":return central(c-ref)
    if mode=="specific":
        return np.c_[central(c),c.mean(1)-p[:,3:].mean(1)]
    if mode=="hybrid":return np.c_[central(c),central(c-ref),c.mean(1)-p[:,3:].mean(1)]
    if mode=="pre":return central(ref)
    if mode=="cue":return central(r["cue"][:,:3])
    if mode=="nuisance":return p[:,3:].reshape(len(p),-1)
    if mode=="metadata":
        s=r["slot"];ph=r["phase"]
        return np.c_[s,s*s,ph,s*ph,np.isfinite(ref).all((1,2)),np.isfinite(p).all((1,2))]
    raise ValueError(mode)

def subset(r,q):return {k:v[q] for k,v in r.items()}

def finite(r,mode):return np.isfinite(features(r,mode)).all(1)

def groups(r,q):
    for rec in np.unique(r["record"][q]):
        for ph in np.unique(r["phase"][q&(r["record"]==rec)]):
            a=q&(r["record"]==rec)&(r["phase"]==ph)
            if a.any():yield a

def weights(r,q,y):
    w=np.zeros(len(y));cells=[]
    for a in groups(r,q):
        if min((a&(y==0)).sum(),(a&(y==1)).sum())<3:continue
        i=np.flatnonzero(a)[0];cells.append((r["domain"][i],r["person"][i],a))
    for d in sorted({x[0] for x in cells}):
        ps=sorted({x[1] for x in cells if x[0]==d})
        for p in ps:
            items=[a for dd,pp,a in cells if dd==d and pp==p]
            for a in items:
                for c in (0,1):
                    z=a&(y==c)
                    w[z]=1/(len(ps)*len(items)*z.sum())
    return w

def permute_trials(r,seed):
    """Shuffle complete trial labels inside original mixed-task runs, not windows."""
    g=np.random.default_rng(seed);y=r["y"].copy()
    for rec in np.unique(r["record"]):
        a=r["record"]==rec;ids=np.unique(r["trial"][a]);labels=[]
        for t in ids:
            v=np.unique(y[a&(r["trial"]==t)])
            if len(v)!=1:raise ValueError("inconsistent trial label")
            labels.append(v[0])
        for t,c in zip(ids,g.permutation(labels)):y[a&(r["trial"]==t)]=c
    return y

class Head:
    def __init__(self,mode):self.mode=mode
    def fit(self,r,labels=None):
        x=features(r,self.mode);y=r["y"] if labels is None else np.asarray(labels)
        w=weights(r,np.isfinite(x).all(1),y);q=w>0
        if len(np.unique(y[q]))!=2:raise ValueError("no matched training support")
        self.mean=StandardScaler().fit(x[q],sample_weight=w[q])
        self.clf=LogisticRegression(C=.025,max_iter=500,random_state=72).fit(self.mean.transform(x[q]),y[q],sample_weight=w[q]*q.sum()/w[q].sum())
        return self
    def dump(self):return dict(mode=self.mode,mean=self.mean.mean_.tolist(),scale=self.mean.scale_.tolist(),coef=self.clf.coef_[0].tolist(),intercept=float(self.clf.intercept_[0]))
    def profile(self,r,labels=None,budget=BUDGET):
        """First whole trials in chronological calibration section; no test data."""
        x=features(r,self.mode);y=r["y"] if labels is None else np.asarray(labels)
        vals=[]
        for c in (0,1):
            seen=set();v=[]
            for i in np.flatnonzero(y==c):
                k=(r["record"][i],r["trial"][i])
                if k in seen:continue
                seen.add(k)
                if len(seen)>budget:break
                q=(r["record"]==k[0])&(r["trial"]==k[1])&np.isfinite(x).all(1)
                if q.any():v.append(self.mean.transform(x[q]).mean(0))
            vals.append(v)
        if min(map(len,vals))<6:return None
        neg,pos=map(lambda v:np.mean(v,axis=0),vals)
        # Shrink toward shared logistic head, rather than fit a complex new decoder.
        a=sum(map(len,vals))/(sum(map(len,vals))+40.)
        coef=self.clf.coef_[0];d=pos-neg
        local=d/max(np.linalg.norm(d),1e-8)*max(np.linalg.norm(coef),.1)
        return (1-a)*coef+a*local,a*np.clip((pos+neg)/2,-2,2),(1-a)*self.clf.intercept_[0]
    def score(self,r,profile=None):
        x=features(r,self.mode);q=np.isfinite(x).all(1);s=np.full(len(x),np.nan)
        if q.any():
            z=self.mean.transform(x[q])
            if profile is None:s[q]=self.clf.predict_proba(z)[:,1]
            else:
                coef,center,b=profile;s[q]=expit((z-center)@coef+b)
        return s

def matched_auc(r,score,mask=None):
    """Equal person/run/phase AUC; no cross-session comparisons."""
    q=np.isfinite(score) if mask is None else np.asarray(mask,bool)&np.isfinite(score)
    cells=[]
    for a in groups(r,q):
        y=r["y"][a]
        if min((y==0).sum(),(y==1).sum())<3:continue
        i=np.flatnonzero(a)[0]
        cells.append((str(r["domain"][i]),int(r["person"][i]),roc_auc_score(y,score[a])))
    people={}
    for d,p,a in cells:people.setdefault((d,p),[]).append(a)
    result={f"{d}:{p}":float(np.mean(v)) for (d,p),v in people.items()}
    return dict(auc=float(np.mean(list(result.values()))) if result else None,people=len(result),strata=len(cells),
                coverage=float(q.mean()) if len(q) else 0.,person_auc=result,windows=int(q.sum()),total=len(q))

def comparable(r,scores):
    """All arms use identical physical windows and strata; report excluded denominator."""
    q=np.logical_and.reduce([np.isfinite(s) for s in scores.values()])
    return {k:matched_auc(r,v,q) for k,v in scores.items()}

def qualify(metrics,actual,controls,minimum_people):
    """Noninferiority is not enough: must beat every predeclared control.
    No risk threshold is selected here. Missing, weak or reversed controls fail closed.
    """
    p=metrics.get(actual)
    if not p or p["auc"] is None or p["people"]<minimum_people or p["coverage"]<MIN_COVERAGE:return False
    if p["auc"]<.60:return False
    for k in controls:
        c=metrics.get(k)
        if not c or c["auc"] is None or c["people"]!=p["people"] or p["auc"]-max(c["auc"],1-c["auc"])<MARGIN:return False
    return True

def authorize(direction,detector_score,threshold,qualified):
    """Preserve the pre-existing direction output, or silence. No promotion by
    direction scores alone. An offline threshold is not a device-safety guarantee."""
    d=np.asarray(direction);s=np.asarray(detector_score)
    if d.shape!=s.shape or not np.isin(d,[0,1,2]).all():raise ValueError("invalid direction")
    if qualified is not True or threshold is None:return np.zeros_like(d)
    if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError("invalid detector threshold")
    return np.where(np.isfinite(s)&(s>=threshold),d,0)
