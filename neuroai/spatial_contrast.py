"""Run/phase-matched spatial evidence with individual shrinkage, controls, and fail-closed audit.

Offline only. Spatial differences are a scalp-power representation, not isolated cortical sources.
"""
import numpy as np
from scipy.special import expit
from sklearn.covariance import OAS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import physio_trajectory as pt

HEADS = pt.HEADS
MODES = ("absolute", "contrast", "local", "relative")
CONTROLS = ("pre", "metadata", "posterior")
SEEDS = (71001, 71002, 71003)
BUDGET = 10  # whole positive + whole negative trials per head
MIN_GROUPS = 3
MARGIN = .025
MIN_COVERAGE = .75
MAX_GAP = .15

def central_contrasts(x):
    """Local physical log-power contrasts: lateral C3-C4; Cz vs lateral mean."""
    c3, cz, c4 = (x[:,i] for i in (3,4,5))
    return np.c_[c3-c4, cz-(c3+c4)/2]

def local_contrasts(x):
    # 3 physically measured local waveform derivations are indices 9..11 (v7.0).
    # FC/C/CP column average difference plus derivation contrasts; no common-mode power.
    c = x[:,:9].reshape(-1,3,3,5).mean(1)
    l,m,r = (x[:,i] for i in (9,10,11))
    return np.c_[central_contrasts(x), c[:,0]-c[:,2], c[:,1]-(c[:,0]+c[:,2])/2, l-r,m-(l+r)/2]

def features(r,mode):
    x=r["current"]
    if mode=="absolute":return pt.features(r,"absolute")
    if mode=="contrast":return central_contrasts(x)
    if mode=="local":return local_contrasts(x)
    if mode=="relative":return local_contrasts(x-r["reference"])
    if mode=="pre":return local_contrasts(r["reference"])
    if mode=="posterior":return r["posterior"]
    if mode=="metadata":
        # Only known timing/quality, not event code, class cue, record or participant IDs.
        slot=r["slot"];ph=r["phase"].astype(float)/3
        av=np.isfinite(r["reference"]).all((1,2)).astype(float)
        d=r["refdiff"][:,3:6]; q=np.isfinite(d).all((1,2));v=np.zeros(len(q))
        v[q]=np.clip(d[q].mean((1,2)),0,10)
        return np.c_[slot,slot**2,ph,slot*ph,av,q.astype(float),v]
    raise ValueError(mode)

def eligibility(r,head):
    return pt.eligibility(r,head)

def strata(r,q):
    # Real verified within-run (or shorter balanced sub-block) strata.
    for b in np.unique(r["batch"][q]):
        for ph in range(4):
            z=q&(r["batch"]==b)&(r["phase"]==ph)
            if z.any():yield b,ph,z

def balanced(r,q,y):
    w=np.zeros(len(y));valid=[]
    for b,ph,z in strata(r,q):
        if min(int((z&(y==c)).sum()) for c in (0,1))<MIN_GROUPS:continue
        i=np.flatnonzero(z)[0]
        valid.append((r["domain"][i],int(r["person"][i]),int(r["session"][i]),b,ph,z))
    # Equal mass per domain and person; each date/batch/phase gets equal mass within person.
    for d in sorted({x[0] for x in valid}):
        people=sorted({x[1] for x in valid if x[0]==d})
        for p in people:
            rows=[x for x in valid if x[0]==d and x[1]==p]
            dates=sorted({x[2] for x in rows})
            for day in dates:
                groups=[x for x in rows if x[2]==day]
                for _,_,_,_,_,z in groups:
                    for c in (0,1):
                        a=z&(y==c); kinds=np.unique(r["task"][a])
                        for k in kinds:
                            keep=a&(r["task"]==k)
                            w[keep]=1/(len(people)*len(dates)*len(groups)*len(kinds)*keep.sum())
    return w

def choose_trials(r,head,budget=BUDGET):
    q,y=eligibility(r,head);out=[]
    for c in (0,1):
        by={}
        for i in np.flatnonzero(q&(y==c)):
            k=(str(r["record"][i]),int(r["trial"][i]))
            a=by.setdefault(str(r["task"][i]),[])
            if k not in a:a.append(k)
        keys=[]
        for j in range(budget):
            for task in sorted(by):
                if j<len(by[task]) and len(keys)<budget:keys.append(by[task][j])
        out.append(keys)
    return out

class Head:
    def __init__(self,head,mode):self.head=head;self.mode=mode
    def fit(self,r):
        x=features(r,self.mode);q,y=eligibility(r,self.head);q&=np.isfinite(x).all(1)
        w=balanced(r,q,y);z=w>0
        if len(np.unique(y[z]))!=2:raise ValueError(f"no matched {self.head}/{self.mode} support")
        self.scale=StandardScaler().fit(x[z],sample_weight=w[z])
        weight=w[z]*z.sum()/w[z].sum()
        clf=LogisticRegression(C=.035,max_iter=500,random_state=71).fit(self.scale.transform(x[z]),y[z],sample_weight=weight)
        self.coef=clf.coef_[0].copy();self.intercept=float(clf.intercept_[0]);self.n=int(z.sum());return self
    def dump(self):
        return dict(n=self.n,mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),coef=self.coef.tolist(),intercept=self.intercept)
    @classmethod
    def restore(cls,head,mode,d):
        obj=cls(head,mode);obj.n=int(d["n"]);obj.coef=np.asarray(d["coef"]);obj.intercept=float(d["intercept"])
        obj.scale=StandardScaler();obj.scale.mean_=np.asarray(d["mean"]);obj.scale.scale_=np.asarray(d["scale"])
        obj.scale.var_=obj.scale.scale_**2; obj.scale.n_features_in_=len(obj.coef);obj.scale.n_samples_seen_=obj.n
        return obj
    def profile(self,cal):
        x=features(cal,self.mode);valid=np.isfinite(x).all(1);q,y=eligibility(cal,self.head)
        if self.mode=="relative":valid &= pt.reference_valid(cal,pt.reference_profile(cal))
        chosen=choose_trials(cal,self.head);values=[]
        for c,keys in enumerate(chosen):
            a=[]
            for rec,tr in keys:
                z=q&(y==c)&(cal["record"]==rec)&(cal["trial"]==tr)&valid
                if z.any(): a.append(self.scale.transform(x[z]).mean(0))
            values.append(np.asarray(a))
        audit=dict(requested=[BUDGET,BUDGET],chosen=list(map(len,chosen)),usable=list(map(len,values)))
        if min(map(len,values))<6:return None,audit
        neg,pos=(v.mean(0) for v in values);n=sum(map(len,values))
        # OAS regularized within-class covariance of one mean per whole trial.
        # This learns a lightweight contrast-space filter, not waveform CSP.
        residual=np.concatenate([values[0]-neg,values[1]-pos])
        cov=OAS(assume_centered=True).fit(residual).covariance_
        ridge=max(.05,float(np.trace(cov))/len(neg)*.10)
        target=np.linalg.solve(cov+ridge*np.eye(len(neg)),pos-neg)
        target=target/max(np.linalg.norm(target),1e-9)*max(np.linalg.norm(self.coef),.1)
        alpha=n/(n+30.)
        coef=(1-alpha)*self.coef+alpha*target
        offset=alpha*np.clip((pos+neg)/2,-2,2)
        return (offset,coef,(1-alpha)*self.intercept),audit
    def predict(self,r,cal=None,reference=None):
        x=features(r,self.mode);q=np.isfinite(x).all(1);out=np.full(len(q),np.nan)
        if self.mode=="relative":q &= pt.reference_valid(r,reference)
        profile=None
        if cal is not None:
            profile,_=self.profile(cal)
            if profile is None:return out
        if q.any():
            z=self.scale.transform(x[q])
            out[q]=expit(z@self.coef+self.intercept if profile is None else (z-profile[0])@profile[1]+profile[2])
        return out

def permute(r,seed):
    """Whole active trial task shuffles strictly *within* verified batches."""
    out=dict(r);t=r["task"].copy();rng=np.random.default_rng(seed)
    for b in np.unique(r["batch"]):
        ii=np.flatnonzero(r["batch"]==b); keys=list(dict.fromkeys(zip(r["record"][ii],r["trial"][ii])))
        task=[]; groups=[]
        for rec,tr in keys:
            g=ii[(r["record"][ii]==rec)&(r["trial"][ii]==tr)]
            v=np.unique(t[g])
            if len(v)!=1:raise ValueError("mixed task in trial")
            task.append(v[0]);groups.append(g)
        old=np.array(task);idx=np.isin(old,pt.ACTIVE);new=old.copy();new[idx]=rng.permutation(old[idx])
        for g,k in zip(groups,new,strict=True):t[g]=k
    out["task"]=t;return out

def audit(r,scores,head,task_pair=None):
    """One exact common-support mask for all supplied arms; per batch/phase AUC.
    Macro-average phases/batches then dates then people. No pooled cross-person score.
    """
    q,y=eligibility(r,head)
    if task_pair is not None:q &= np.isin(r["task"],task_pair)
    common=q.copy()
    for v in scores.values():common &= np.isfinite(v)
    units=[]
    for b,ph,z in strata(r,q):
        n=[int((z&(y==c)).sum()) for c in (0,1)]
        j=z&common; count=[int((j&(y==c)).sum()) for c in (0,1)]
        if min(n)==0:continue # structurally not identified (reported separately)
        if min(count)<MIN_GROUPS:continue
        i=np.flatnonzero(z)[0]
        units.append(dict(domain=str(r["domain"][i]),person=int(r["person"][i]),session=int(r["session"][i]),batch=str(b),phase=int(ph),total=n,common=count,
            auc={k:float(roc_auc_score(y[j],v[j])) for k,v in scores.items()}))
    dates=[]
    for d,p,s in sorted({(x["domain"],x["person"],x["session"]) for x in units}):
        a=[x for x in units if (x["domain"],x["person"],x["session"])==(d,p,s)]
        z=q&(r["domain"]==d)&(r["person"]==p)&(r["session"]==s)
        n=[int((z&(y==c)).sum()) for c in (0,1)]
        # Counts include all available task groups, not just sufficiently supported strata.
        ncommon=[sum(x["common"][c] for x in a) for c in (0,1)]
        cov=[m/n1 if n1 else 0. for m,n1 in zip(ncommon,n)]
        dates.append(dict(domain=d,person=p,session=s,strata=len(a),n=n,common=ncommon,coverage=cov,auc={k:float(np.mean([x["auc"][k] for x in a])) for k in scores}))
    people=[]
    for d,p in sorted({(x["domain"],x["person"]) for x in dates}):
        a=[x for x in dates if (x["domain"],x["person"])==(d,p)]
        people.append({k:float(np.mean([x["auc"][k] for x in a])) for k in scores})
    # Include explicitly unsupported person-date rows in the gate denominator.
    expected=sorted({(str(d),int(p),int(s)) for d,p,s in zip(r["domain"][q],r["person"][q],r["session"][q])})
    mixed=[]
    for d,p,s in expected:
        z=q&(r["domain"]==d)&(r["person"]==p)&(r["session"]==s)
        if min((z&(y==c)).sum() for c in (0,1))>0:mixed.append((d,p,s))
    return dict(eligible_windows=int(q.sum()),finite_common=int(common.sum()),matched_windows=sum(sum(x["common"]) for x in units),
        people=len(people),dates=len(dates),expected_dates=len(mixed),strata=len(units),auc={k:float(np.mean([x[k] for x in people])) if people else None for k in scores},date_details=dates)

def gate(a,real="selected",controls=("pre","metadata",*(f"perm_{s}" for s in SEEDS))):
    """No risk evaluation until every supported person-date beats every fixed control.
    Strong descriptive criterion, not a test of causation or a p-value.
    """
    details=a["date_details"]
    if not details or len(details)!=a["expected_dates"]:return False
    for v in details:
        c=v["coverage"];auc=v["auc"]
        if min(c)<MIN_COVERAGE or abs(c[0]-c[1])>MAX_GAP or v["strata"]<4:return False
        if auc[real]<.55 or any(auc[real]-auc[k]<MARGIN for k in controls):return False
    return True

def choose(models,cal,val,head):
    ref=pt.reference_profile(cal);base=models[(head,"contrast")].predict(val);options={};decisions=[]
    for mode in MODES:
        for personal in (False,True):
            name=f"{mode}_{'personal' if personal else 'shared'}"
            score=models[(head,mode)].predict(val,cal if personal else None,ref)
            a=audit(val,{"base":base,"candidate":score},head)
            good=bool(a["date_details"] and a["dates"]==a["expected_dates"] and all(
                min(x["coverage"])>=MIN_COVERAGE and abs(x["coverage"][0]-x["coverage"][1])<=MAX_GAP and
                x["auc"]["candidate"]-x["auc"]["base"]>=MARGIN for x in a["date_details"]))
            options[name]=dict(metric=a,eligible=good)
            if good and mode!="absolute":decisions.append((a["auc"]["candidate"]-a["auc"]["base"],name))
    return max(decisions)[1] if decisions else "contrast_shared",options

def scores(models,nulls,cal,val,held):
    ref=pt.reference_profile(cal);out={};choices={}
    for h in HEADS:
        choice,decisions=choose(models,cal,val,h);choices[h]=dict(choice=choice,validation=decisions)
        for mode in MODES:
            for personal in (False,True):
                name=f"{mode}_{'personal' if personal else 'shared'}"
                out[f"{h}_{name}"]=models[(h,mode)].predict(held,cal if personal else None,ref)
        out[f"{h}_selected"]=out[f"{h}_{choice}"]
        for mode in CONTROLS:
            out[f"{h}_{mode}"]=(models[(h,mode)].predict(held,cal if mode=="pre" and choice.endswith("personal") else None,ref)
                if (h,mode) in models else np.full(len(held["y"]),np.nan))
        mode,adapt=choice.rsplit("_",1)
        for seed,m in nulls.items():
            # Same candidate feature family; if personal, also shuffle early target-calibration labels.
            pc=permute(cal,seed+9000) if adapt=="personal" else None
            out[f"{h}_perm_{seed}"]=m[(h,mode)].predict(held,pc,ref)
    return out,choices
