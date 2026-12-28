"""Offline conditional evidence ranking, with a separate nonmotor witness.

Balanced ranking scores are not calibrated probabilities or proof of reliable
intent. An additive candidate is never an operational command. No metadata
is an inference feature; no missing physical channels are imputed.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from . import support_alignment as sa

RANK_CUTS=(.5,.6,.7,.8,.9,.95,.975,.99)
VETO_CUTS=(.1,.2,.3,.4,.5)
MIN_FIT_PER_CLASS=12

def candidates(legacy,relative):
    a=np.asarray(legacy);b=np.asarray(relative)
    if a.shape!=b.shape or a.ndim!=1 or not np.isin(a,[-1,0,1,2]).all() or not np.isin(b,[-1,0,1]).all():raise ValueError("routes")
    return (a<=0)&(b==1)

def rank_features(r,relative,absolute,original,personal):
    """Candidate-conditioned evidence features, not subject/device identifiers.
    No label, task time, trial ID, cue availability or reference availability.
    Distances normalized by independent frozen calibration radii.
    """
    rp,rd=relative.raw(r);ap,ad=absolute.raw(r)
    if relative.cut is None or absolute.cut is None:raise ValueError("independent support calibration required")
    orig=np.asarray(original,float);pers=np.asarray(personal,float)
    if orig.shape!=(len(rp),) or pers.shape!=orig.shape:raise ValueError("scores")
    return np.c_[rp[:,1],ap[:,1],orig,pers,np.abs(rp[:,1]-ap[:,1]),
      np.abs(orig-pers),rd[:,1]/np.maximum(relative.cut[1],1e-9),
      rd[:,0]/np.maximum(relative.cut[0],1e-9),
      ad[:,1]/np.maximum(absolute.cut[1],1e-9),
      ad[:,0]/np.maximum(absolute.cut[0],1e-9)]

def counter_features(r):
    """Independent frontal/parietal measured spectral shape/absolute contrasts.
    A nonmotor witness is not an absence-of-intention oracle; cognition can
    coexist with MI, so it vetoes only exploratory new candidate routes.
    """
    a=sa.relative_power(r,"absolute")[:,3:];s=sa.relative_power(r,"shape")[:,3:]
    return np.c_[s.reshape(len(s),20),(a[:,0]-a[:,2]),(a[:,1]-a[:,3])]

def keys(r):
    return np.array([f"{d}:{p}" for d,p in zip(r["domain"],r["person"])])

def weights(r,y,valid):
    """Each represented source and person/class receives balanced weight.
    Both labels are necessary globally, not necessarily inside rare candidates
    from each person. No participant/record ID is used by the head."""
    y=np.asarray(y);q=np.asarray(valid,bool);person=keys(r)
    if y.shape!=q.shape or y.shape!=person.shape or not np.isin(y,[0,1]).all():raise ValueError("labels")
    w=np.zeros(len(y))
    for d in np.unique(r["domain"][q]):
        g=q&(r["domain"]==d)
        for c in (0,1):
            ids=np.unique(person[g&(y==c)])
            for p in ids:
                a=g&(y==c)&(person==p);w[a]=1/max(1,len(ids))/a.sum()
    return w

class Witness:
    """Independent training-people only; fixed L2 and no held-data tuning."""
    def __init__(self,kind):
        if kind not in ("rank","counter","control"):raise ValueError("witness kind")
        self.kind=kind
    def fit(self,r,x,mask,y=None):
        x=np.asarray(x,float);y=np.asarray(r["y"] if y is None else y,int);mask=np.asarray(mask,bool)
        if x.ndim!=2 or len(x)!=len(y) or mask.shape!=y.shape or not np.isin(y,[0,1]).all():raise ValueError("witness inputs")
        q=mask&np.isfinite(x).all(1);w=weights(r,y,q)
        if min((q&(y==0)).sum(),(q&(y==1)).sum())<MIN_FIT_PER_CLASS or len(np.unique(keys(r)[q]))<2:raise ValueError("insufficient witness fit")
        self.fit_people=frozenset(keys(r));self.scaler=StandardScaler().fit(x[q],sample_weight=w[q])
        target=1-y if self.kind=="counter" else y
        self.clf=LogisticRegression(C=.025,max_iter=500,random_state=78).fit(self.scaler.transform(x[q]),target[q],sample_weight=w[q]*q.sum()/w[q].sum())
        self.nclass=[int((q&(y==k)).sum()) for k in (0,1)]
        return self
    def score(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.scaler.n_features_in_:raise ValueError("feature shape")
        q=np.isfinite(x).all(1);p=np.full(len(x),np.nan)
        if q.any():p[q]=self.clf.predict_proba(self.scaler.transform(x[q]))[:,1]
        return p
    def dump(self):
        return dict(kind=self.kind,mean=self.scaler.mean_.tolist(),scale=self.scaler.scale_.tolist(),coef=self.clf.coef_[0].tolist(),bias=float(self.clf.intercept_[0]),fit_class_counts=self.nclass)

def select_additions(candidate,rank,counter,rank_cut,veto_cut):
    candidate=np.asarray(candidate,bool);r=np.asarray(rank,float);c=np.asarray(counter,float)
    if candidate.ndim!=1 or candidate.shape!=r.shape or r.shape!=c.shape:raise ValueError("score lengths")
    if rank_cut is None or veto_cut is None:return np.zeros_like(candidate)
    if not 0<=rank_cut<=1 or not 0<=veto_cut<=1:raise ValueError("cutoff")
    return candidate&np.isfinite(r)&np.isfinite(c)&(r>=rank_cut)&(c<=veto_cut)

def transition(y,candidate,accepted,legacy=None):
    y=np.asarray(y);c=np.asarray(candidate,bool);a=np.asarray(accepted,bool)
    if y.shape!=c.shape or c.shape!=a.shape or np.any(a&~c) or not np.isin(y,[0,1]).all():raise ValueError("additive policy only")
    result=dict(windows=len(y),positive=int((y==1).sum()),negative=int((y==0).sum()),candidate_positive=int((c&(y==1)).sum()),
      candidate_negative=int((c&(y==0)).sum()),recovered_positive=int((a&(y==1)).sum()),newly_motor_negative=int((a&(y==0)).sum()),
      blocked_positive=int((c&~a&(y==1)).sum()),blocked_negative=int((c&~a&(y==0)).sum()))
    if legacy is not None:
        l=np.asarray(legacy)>0
        if l.shape!=a.shape or np.any(l&c):raise ValueError("nonadditive action")
        result.update(legacy_positive=int((l&(y==1)).sum()),legacy_negative=int((l&(y==0)).sum()),
          proposed_positive=int(((l|a)&(y==1)).sum()),proposed_negative=int(((l|a)&(y==0)).sum()))
    return result

def choose_cutoffs(r,candidate,rank,counter,fit_people,rank_only=False):
    """Search predeclared grid on separate calibration people, zero *new*
    negative windows and positive recovery required. No netting, no claim of
    risk guarantee from finite calibration. If no arm qualifies remain closed."""
    if set(keys(r))&set(fit_people):raise ValueError("overlapping witness fitting/calibration")
    y=np.asarray(r["y"]);candidate=np.asarray(candidate,bool)
    if len(np.unique(keys(r)))<2 or not np.isin(y,[0,1]).all():raise ValueError("independent labeled calibration")
    counters=(1.,) if rank_only else VETO_CUTS
    feasible=[];rows=[]
    for t in RANK_CUTS:
        for v in counters:
            a=select_additions(candidate,rank,counter,t,v);metric=transition(y,candidate,a)
            row=dict(rank=t,veto=v,**metric);rows.append(row)
            if metric["newly_motor_negative"]==0 and metric["recovered_positive"]>0:feasible.append(row)
    if not feasible:return None,rows
    # Equal-person recovery primary, strict conservative tie-break.
    def merit(row):
        a=select_additions(candidate,rank,counter,row["rank"],row["veto"])
        ps=keys(r);rates=[]
        for p in np.unique(ps):
            q=(ps==p)&(y==1)
            if q.any():rates.append((a&q).sum()/q.sum())
        return (float(np.mean(rates)),row["recovered_positive"],row["rank"],-row["veto"])
    return max(feasible,key=merit),rows

def candidate_auc(r,candidate,scores):
    """Paired candidate-only rank comparison, macro person AUC; not device
    causality, not general population precision, excludes incomplete scores."""
    c=np.asarray(candidate,bool);y=np.asarray(r["y"]);p=keys(r)
    q=c&np.logical_and.reduce([np.isfinite(s) for s in scores.values()])
    metrics={}
    for name,s in scores.items():
        people={}
        for k in np.unique(p[q]):
            a=q&(p==k)
            if min((a&(y==0)).sum(),(a&(y==1)).sum())>=2:people[k]=float(roc_auc_score(y[a],s[a]))
        metrics[name]=dict(auc=float(np.mean(list(people.values()))) if people else None,people=len(people),person_auc=people)
    return dict(candidate=int(c.sum()),paired=int(q.sum()),positive=int((q&(y==1)).sum()),negative=int((q&(y==0)).sum()),metrics=metrics)

def trial_audit(r,candidate,accepted):
    """Distinct annotated whole-trial events with any candidate/new route.
    Overlapping windows cannot be treated as independent safety trials."""
    y=np.asarray(r["y"]);c=np.asarray(candidate,bool);a=np.asarray(accepted,bool)
    if np.any(a&~c) or y.shape!=a.shape or a.shape!=c.shape:raise ValueError("candidate subset")
    rows={}
    for record in np.unique(r["record"]):
        for trial in np.unique(r["trial"][r["record"]==record]):
            q=(r["record"]==record)&(r["trial"]==trial);label=np.unique(y[q])
            if len(label)!=1:raise ValueError("mixed whole-trial label")
            k=str(int(label[0]));row=rows.setdefault(k,dict(total=0,candidate=0,accepted=0))
            row["total"]+=1;row["candidate"]+=int(c[q].any());row["accepted"]+=int(a[q].any())
    return rows

def person_audit(r,candidate,accepted,legacy):
    p=keys(r);y=r["y"]
    return {str(k):transition(y[p==k],candidate[p==k],accepted[p==k],legacy[p==k]) for k in np.unique(p)}

def false_audit(r,candidate,rank,counter,relative_score):
    """Descriptive comparison with true candidate positives only, on held data.
    No causal statement: score distributions may reflect stimulus/source."""
    c=np.asarray(candidate,bool);y=r["y"];out={}
    for task in np.unique(r["task"]):
        a=c&(r["task"]==task);row=dict(positive=int((a&(y==1)).sum()),negative=int((a&(y==0)).sum()))
        for k,s in (("rank",rank),("counter",counter),("relative",relative_score)):
            z=s[a&np.isfinite(s)];row[k]=float(np.median(z)) if len(z) else None
        out[str(task)]=row
    return out
