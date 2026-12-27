"""v7.0 offline independent effector heads, physiology features and negative controls."""
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from . import same_phase as sp

HEADS=("hand","left","right","feet","motor")
MODES=("absolute","relative","trajectory","topology")
COG=("word","subtraction","navigation")
ACTIVE=("left","right","feet","both_hands","tongue",*COG)
BUDGET=10
MIRROR=np.array([2,1,0,5,4,3,8,7,6,11,10,9])

def eligibility(r,head):
    t=r["task"]
    q=np.isin(t,ACTIVE)&np.isin(r["phase"],range(4))
    if head=="motor":
        q &= np.isin(t,("left","right","feet",*COG))
        # Actual ordinary cognition occurs only in Scherer, not resting or competing limbs.
        q &= r["domain"]=="scherer";y=np.isin(t,("left","right","feet"))
    elif head=="hand":y=np.isin(t,("left","right"))
    else:y=t==head
    return q,y.astype(int)

def spatial(x):
    # Mean log-power map of left/midline/right columns plus lateral and midline contrasts.
    col=x[:,:9].reshape(-1,3,3,5).mean(1)
    return np.c_[col[:,0]-col[:,2],col[:,1]-(col[:,0]+col[:,2])/2,x[:,9:].reshape(len(x),-1)]

def features(r,mode,mirror=False):
    cur,ref,pr,pr2=(r[k][:,MIRROR] if mirror else r[k] for k in ("current","reference","previous","previous2"))
    rel=cur-ref
    def flatten(x):return x.reshape(len(x),-1)
    def full(x):return np.c_[flatten(x),spatial(x)]
    if mode=="absolute":return full(cur)
    if mode=="relative":return full(rel)
    if mode=="trajectory":return np.c_[full(rel),full(cur-pr),full(cur-(pr+pr2)/2)]
    if mode=="topology":return np.c_[spatial(rel),spatial(cur-pr)]
    if mode=="pre":return full(ref)
    raise ValueError(mode)

def ref_values(r):
    # Joint central Mu / Beta power and measured difference, independent of current.
    x=r["reference"][:,3:6];d=r["refdiff"][:,3:6]
    return np.c_[x[:,:,1].mean(1),x[:,:,3:5].mean((1,2))],np.c_[d[:,:,1].mean(1),d[:,:,3:5].mean((1,2))]

def reference_profile(r):
    a,d=ref_values(r);q=np.isfinite(a).all(1)&np.isfinite(d).all(1)
    # One preceding reference per whole trial, no label or decision feature used.
    keys=np.array([f"{rec}:{t}" for rec,t in zip(r["record"],r["trial"],strict=True)])
    ids=np.flatnonzero(q);_,u=np.unique(keys[q],return_index=True);ids=ids[u]
    if len(ids)<12:return None
    return (sp.robust(a[ids],.30),sp.robust(d[ids],.15))

def reference_valid(r,profile):
    a,d=ref_values(r);q=np.isfinite(a).all(1)&np.isfinite(d).all(1)
    if profile is None or any(x is None for x in profile):return np.zeros(len(a),bool)
    m,t=profile
    return q&(np.max(abs(a-m[0])/m[1],1)<=3)&(np.max((d-t[0])/t[1],1)<=3)

def balanced(r,q,y):
    """Class-balanced within person, phase (and task kind within class), never cross-person separation."""
    w=np.zeros(len(y))
    for dom in np.unique(r["domain"][q]):
        for p in np.unique(r["person"][q&(r["domain"]==dom)]):
            for ph in range(4):
                s=q&(r["domain"]==dom)&(r["person"]==p)&(r["phase"]==ph)
                if not (s&(y==1)).any() or not(s&(y==0)).any():continue
                for cls in (0,1):
                    a=s&(y==cls);kinds=np.unique(r["task"][a])
                    for k in kinds:
                        b=a&(r["task"]==k);w[b]=1/(len(kinds)*b.sum())
    return w

class Head:
    def __init__(self,head,mode):self.head=head;self.mode=mode
    def fit(self,r):
        x=features(r,self.mode);q,y=eligibility(r,self.head);q &= np.isfinite(x).all(1)
        w=balanced(r,q,y);z=w>0
        if len(np.unique(y[z]))!=2:raise ValueError(f"No two-class fitting support: {self.head}/{self.mode}")
        self.scale=StandardScaler().fit(x[z],sample_weight=w[z]);w=w[z]*z.sum()/w[z].sum()
        self.clf=LogisticRegression(C=.035,max_iter=500,random_state=70).fit(self.scale.transform(x[z]),y[z],sample_weight=w)
        self.n=int(z.sum());return self
    def metadata(self):
        return dict(n=self.n,mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),coef=self.clf.coef_[0].tolist(),intercept=float(self.clf.intercept_[0]))
    @classmethod
    def restore(cls,head,mode,m):
        """Hydrate exactly the locked linear parameters, without a new fit."""
        h=cls(head,mode);h.n=int(m["n"])
        h.scale=StandardScaler();h.scale.mean_=np.asarray(m["mean"]);h.scale.scale_=np.asarray(m["scale"])
        h.scale.var_=h.scale.scale_**2;h.scale.n_features_in_=len(h.scale.mean_);h.scale.n_samples_seen_=h.n
        h.clf=LogisticRegression();h.clf.coef_=np.asarray(m["coef"])[None,:];h.clf.intercept_=np.asarray([m["intercept"]]);h.clf.classes_=np.array([0,1]);h.clf.n_features_in_=len(h.scale.mean_)
        return h
    def profile(self,r):
        x=features(r,self.mode);q,y=eligibility(r,self.head);out=[];counts=[]
        for c in (0,1):
            s=q&(y==c);by={}
            for i in np.flatnonzero(s):
                k=(str(r["record"][i]),int(r["trial"][i]));t=str(r["task"][i]);by.setdefault(t,[])
                if k not in by[t]:by[t].append(k)
            chosen=[]
            for j in range(BUDGET):
                for t in sorted(by):
                    if j<len(by[t]) and len(chosen)<BUDGET:chosen.append(by[t][j])
            vals=[]
            for rec,tr in chosen:
                keep=s&(r["record"]==rec)&(r["trial"]==tr)&np.isfinite(x).all(1)
                if keep.any():vals.append(self.scale.transform(x[keep]).mean(0))
            counts.append([len(chosen),len(vals)]);out.append(vals)
        if min(len(v) for v in out)<6:return None,counts
        neg,pos=(np.mean(v,0) for v in out);coef=self.clf.coef_[0]
        diff=pos-neg;target=diff/max(1e-9,np.linalg.norm(diff))*np.linalg.norm(coef)
        alpha=sum(len(v) for v in out)/(sum(len(v) for v in out)+50)
        return (alpha*np.clip((pos+neg)/2,-2,2),(1-alpha)*coef+alpha*target,float((1-alpha)*self.clf.intercept_[0])),counts
    def predict(self,r,cal=None,profile=None,mirror=False):
        x=features(r,self.mode,mirror);q=np.isfinite(x).all(1)
        if self.mode in ("relative","trajectory","topology"):q &= reference_valid(r,profile)
        score=np.full(len(q),np.nan)
        personal=None
        if cal is not None:personal,_=self.profile(cal)
        if q.any():
            z=self.scale.transform(x[q]);score[q]=expit(self.clf.decision_function(z) if personal is None else (z-personal[0])@personal[1]+personal[2])
        return score

def fit(r,modes=(*MODES,"pre")):
    return {(head,mode):Head(head,mode).fit(r) for head in HEADS for mode in modes}

def metric(r,b,c,head,min_groups=6,task_pair=None):
    q,y=eligibility(r,head);q &= np.isfinite(b)&np.isfinite(c)
    if task_pair is not None:q&=np.isin(r["task"],task_pair)
    details=[]
    for d in np.unique(r["domain"][q]):
        for p in np.unique(r["person"][q&(r["domain"]==d)]):
            for ph in range(4):
                z=q&(r["domain"]==d)&(r["person"]==p)&(r["phase"]==ph)
                n=[int((z&(y==k)).sum()) for k in (0,1)]
                if min(n)>=min_groups:
                    details.append(dict(domain=str(d),person=int(p),phase=ph,n=n,base=float(roc_auc_score(y[z],b[z])),auc=float(roc_auc_score(y[z],c[z]))))
    people=[]
    for key in sorted(set((v["domain"],v["person"]) for v in details)):
        a=[v for v in details if (v["domain"],v["person"])==key]
        people.append([np.mean([v["base"] for v in a]),np.mean([v["auc"] for v in a])])
    if not people:return dict(common=int(q.sum()),people=0,strata=0,baseline=None,auc=None,gain=None,details=[])
    x=np.mean(people,0);return dict(common=int(q.sum()),people=len(people),strata=len(details),baseline=float(x[0]),auc=float(x[1]),gain=float(x[1]-x[0]),details=details)

def coverage(r,s,head):
    q,y=eligibility(r,head);valid=np.isfinite(s);out=[];ok=True
    for ph in range(4):
        n=[int((q&(r["phase"]==ph)&(y==k)).sum()) for k in (0,1)]
        a=[int((q&(r["phase"]==ph)&(y==k)&valid).sum()) for k in (0,1)]
        v=[a1/n1 if n1 else None for a1,n1 in zip(a,n)]
        ok=ok and min(n)>=6 and min(v)>=.75 and abs(v[0]-v[1])<=.15
        out.append(dict(phase=ph,n=n,available=a,coverage=v))
    return bool(ok),out

def contrast(r,head):
    q,y=eligibility(r,head);x=r["current"]-r["reference"]
    # Physiological region chosen a priori; stability is a signed association, not proof of source.
    ch={"left":5,"right":3,"feet":4}.get(head)
    a=x[:,ch:ch+1] if ch is not None else x[:,3:6]
    z=np.c_[a[:,:,1].mean(1),a[:,:,3:5].mean((1,2))]
    q &= np.isfinite(z).all(1)
    if min((q&(y==k)).sum() for k in (0,1))<6:return np.full(2,np.nan)
    return np.median(z[q&(y==1)],0)-np.median(z[q&(y==0)],0)

def stable(a,b):
    return bool(np.any(np.isfinite(a)&np.isfinite(b)&(np.sign(a)==np.sign(b))&(abs(a)>=.05)&(abs(b)>=.05)))

def choose(m,cal,val,head,ref):
    base=m[(head,"absolute")].predict(val);choices=[];audit={}
    for mode in MODES:
        for personal in (False,True):
            if mode=="absolute" and not personal:continue
            h=m[(head,mode)];z=h.predict(val,cal if personal else None,ref)
            ok,c=coverage(val,z,head);metric_=metric(val,base,z,head)
            coherent=mode=="absolute" or stable(contrast(cal,head),contrast(val,head))
            profile_ok=not personal or h.profile(cal)[0] is not None
            eligible=ok and coherent and profile_ok and metric_["gain"] is not None and metric_["gain"]>=.025
            name=mode+("_personal" if personal else "_shared")
            audit[name]=dict(metric=metric_,coverage=c,stable=coherent,profile_ok=profile_ok,eligible=bool(eligible))
            if eligible:choices.append((metric_["gain"],name))
    return max(choices)[1] if choices else "absolute_shared",audit

def score(m,cal,val,held):
    ref=reference_profile(cal);scores={};decisions={}
    for head in HEADS:
        choice,audit=choose(m,cal,val,head,ref);decisions[head]={"choice":choice,"validation":audit}
        for mode in (*MODES,"pre"):
            h=m[(head,mode)];scores[f"{head}_{mode}_shared"]=h.predict(held,profile=ref)
            if mode!="pre":scores[f"{head}_{mode}_personal"]=h.predict(held,cal,ref)
        scores[f"{head}_selected"]=scores[f"{head}_{choice}"].copy()
        # Artificial channel mirror, not a new physiological observation.
        mode=choice.rsplit("_",1)[0];scores[f"{head}_mirror"]=m[(head,mode)].predict(held,cal if choice.endswith("personal") else None,ref,mirror=True)
    scores["ref_available"]=np.isfinite(held["reference"]).all((1,2)).astype(float)
    scores["ref_gate"]=reference_valid(held,ref).astype(float)
    scores["phase_only"]=held["phase"].astype(float)
    return scores,decisions

def permute_trials(r,seed):
    """One permutation per recording, all windows in one trial retain one permuted task.
    Does not mix runs or days; preserves between-run class composition/confounding."""
    out=dict(r);t=r["task"].copy();rng=np.random.default_rng(seed)
    for rec in np.unique(r["record"]):
        idx=np.flatnonzero(r["record"]==rec);tr=r["trial"][idx];groups=np.unique(tr)
        label=[]
        for g in groups:
            q=idx[tr==g];v=np.unique(t[q])
            if len(v)!=1:raise ValueError("nonuniform trial task")
            label.append(v[0])
        # Keep true resting segments fixed; scramble only same-record active
        # task identities, preserving the recorded task/phase schedule.
        label=np.asarray(label);active=np.isin(label,ACTIVE)
        shuffled=label.copy();shuffled[active]=rng.permutation(label[active])
        for g,v in zip(groups,shuffled,strict=True):t[idx[tr==g]]=v
    out["task"]=t;return out
