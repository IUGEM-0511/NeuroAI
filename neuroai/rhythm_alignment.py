"""Module-specific signal alignment and earlier labeled calibration.

Relative log changes are ERD/ERS-inspired, not clean neural source or causal
intent proofs. No device commands. All fitting uses earlier designated rows.
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import module_transfer as old, cognitive_evidence as ce
from .rhythm_alignment_data import MODES

BUDGETS=(0,5,10,20)
STAGES=("motor","direction","cognitive")
FALLBACK={"motor":"pair","cognitive":"lite"}
ARMS=tuple((m,n) for m in MODES for n in BUDGETS)

def mask(r,mode,key):return np.isfinite(r[mode+"_"+key]).all(1)
def labels(r,key):return (r["y"]==2).astype(int) if key=="direction" else (r["y"]>0).astype(int)

def weights(r,y):
    # Equal binary class, source-domain, kind, participant, record mass.
    # For negative left hand of a direction head, kind is simply hand.
    w=np.zeros(len(y),float)
    for c in np.unique(y):
        q=y==c;ds=np.unique(r["domain"][q])
        for d in ds:
            a=q&(r["domain"]==d);ks=np.unique(r["kind"][a])
            for k in ks:
                b=a&(r["kind"]==k);ps=np.unique(r["person"][b])
                for p in ps:
                    v=b&(r["person"]==p);recs=np.unique(r["record"][v])
                    for rec in recs:
                        z=v&(r["record"]==rec);w[z]=1/(len(ds)*len(ks)*len(ps)*len(recs)*z.sum())
    return w*len(w)/w.sum()

def selected_groups(r,label,n):
    """Whole record/trial condition groups, chronological first n.

    Class quota selection precedes signal quality; no replacement by good
    windows. Different conditions within one recorded trial are not asserted
    to be independent experimental observations.
    """
    q=r["y"]==label if label in (0,1,2) else r["y"]>0
    groups=[];seen=set()
    for i in np.flatnonzero(q):
        k=(str(r["record"][i]),int(r["trial"][i]),int(r["y"][i]>0))
        if k not in seen:groups.append(k);seen.add(k)
        if len(groups)==n:break
    return groups

class Head:
    def __init__(self,mode,key):self.mode=mode;self.key=key
    def fit(self,r):
        q=mask(r,self.mode,self.key)
        if self.key=="direction":q&=r["y"]>0
        a=ce.subset(r,q);y=labels(a,self.key);x=a[self.mode+"_"+self.key]
        if len(np.unique(y))!=2:raise ValueError("binary classes required")
        w=weights(a,y);self.scale=StandardScaler().fit(x,sample_weight=w)
        z=self.scale.transform(x)
        self.clf=LogisticRegression(C=.06,max_iter=700,random_state=0).fit(z,y,sample_weight=w)
        self.negative=np.average(z[y==0],axis=0,weights=w[y==0])
        return self
    def metadata(self):
        return dict(mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),negative=self.negative.tolist(),
                    coefficient=self.clf.coef_[0].tolist(),intercept=float(self.clf.intercept_[0]))
    def profile(self,cal,budget):
        """Direction: N total hand trials split L/R.
        Motor: N total hand + N non-target groups.
        Cognition: N negative groups only; no target-class pseudo-labels.
        All profile estimates use a single mean per group and shrinkage.
        """
        if budget not in BUDGETS:raise ValueError("budget")
        audit=dict(requested=budget,selected=[0,0],usable=[0,0],fallback=True)
        if not budget:return None,audit
        if self.key=="direction":
            groups=[selected_groups(cal,1,(budget+1)//2),selected_groups(cal,2,budget//2)]
        elif self.key in ("cognitive","lite"):
            groups=[selected_groups(cal,0,budget),[]]
        else:
            groups=[selected_groups(cal,0,budget),selected_groups(cal,3,budget)]
        means=[[],[]];audit["selected"]=[len(x) for x in groups]
        for c,ks in enumerate(groups):
            for rec,tr,target in ks:
                q=(cal["record"]==rec)&(cal["trial"]==tr)&((cal["y"]>0)==target)&mask(cal,self.mode,self.key)
                if self.key=="direction":q &= cal["y"]==c+1
                if q.any():means[c].append(self.scale.transform(cal[self.mode+"_"+self.key][q]).mean(0))
        count=[len(x) for x in means];audit["usable"]=count
        coef=self.clf.coef_[0].copy();intercept=float(self.clf.intercept_[0])
        if self.key in ("cognitive","lite"):
            if count[0]<2:return None,audit
            # Negative-only shift, bounded per coordinate; fit means and
            # coefficients remain fixed. Actual non-target calibration data,
            # not test observations, estimate the personal baseline.
            shrink=count[0]/(count[0]+20.)
            offset=shrink*np.clip(np.mean(means[0],0)-self.negative,-2.,2.)
        else:
            if min(count)<2:return None,audit
            a,b=[np.mean(x,0) for x in means];shrink=sum(count)/(sum(count)+20.)
            offset=shrink*np.clip((a+b)/2,-2.,2.)
            delta=b-a;target=delta/max(np.linalg.norm(delta),1e-12)*np.linalg.norm(coef)
            coef=(1-shrink)*coef+shrink*target;intercept=(1-shrink)*intercept
        audit["fallback"]=False
        return (offset,coef,intercept),audit
    def predict(self,r,cal=None,budget=0):
        if budget and cal is None:raise ValueError("separate calibration required")
        profile,audit=self.profile(cal,budget);q=mask(r,self.mode,self.key)
        score=np.full(len(q),np.nan)
        if q.any():
            x=self.scale.transform(r[self.mode+"_"+self.key][q])
            if profile is None:s=self.clf.decision_function(x)
            else:
                o,c,i=profile;s=(x-o)@c+i
            score[q]=expit(s)
        return score,audit

class Study:
    def fit(self,r):
        self.heads={(mode,key):Head(mode,key).fit(r) for mode in MODES for key in old.GROUPS}
        return self
    def predict(self,r,cal=None):
        scores={};audit={}
        for mode,budget in ARMS:
            for key in old.GROUPS:
                name=f"{mode}:{budget}:{key}"
                scores[name],audit[name]=self.heads[(mode,key)].predict(r,cal,budget)
        return scores,audit

def stage(scores,mode,budget,key):
    a=scores[f"{mode}:{budget}:{key}"]
    if key in FALLBACK:a=np.where(np.isfinite(a),a,scores[f"{mode}:{budget}:{FALLBACK[key]}"])
    return a

def auc(y,a):
    if len(y)==0 or len(np.unique(y))!=2:return None
    return float(roc_auc_score(y,a))

def metrics(r,scores):
    """Matched finite score support per arm vs absolute source comparator.
    Also report own coverage, conditional threshold correctness, and
    negative support at .5 by task (not command-level false positives).
    """
    y=r["y"];out={}
    for key in STAGES:
        base=stage(scores,"abs",0,key);eligible=y>0 if key=="direction" else np.ones(len(y),bool)
        lab=(y==2) if key=="direction" else (y>0)
        out[key]={}
        for mode,b in ARMS:
            a=stage(scores,mode,b,key);q=eligible&np.isfinite(base)&np.isfinite(a)
            own=eligible&np.isfinite(a);pred=a>=.5
            out[key][f"{mode}:{b}"]=dict(common=int(q.sum()),coverage=int(own.sum()),eligible=int(eligible.sum()),
                auc=auc(lab[q],a[q]),baseline_auc=auc(lab[q],base[q]),
                conditional_correct=int((own&(pred==lab)).sum()),
                left_right=[dict(n=int((own&(y==k)).sum()),correct=int((own&(y==k)&(pred==(k==2))).sum())) for k in (1,2)] if key=="direction" else [],
                negative={str(k):dict(n=int((own&(y==0)&(r["kind"]==k)).sum()),
                    support=int((own&(y==0)&(r["kind"]==k)&pred).sum())) for k in np.unique(r["kind"][y==0])} if key!="direction" else {})
            if key!="direction":
                out[key][f"{mode}:{b}"]["negative_common_delta"]={str(k):int((q&(y==0)&(r["kind"]==k)&pred).sum()-(q&(y==0)&(r["kind"]==k)&(base>=.5)).sum()) for k in np.unique(r["kind"][y==0])}
    return out

def select_modules(tune,check):
    """Proposal based solely on matched historical tune AUC gain, independent
    check must reproduce; negative support cannot increase for cognition.
    This is a diagnostic selection, not approval to issue commands.
    """
    out={}
    for key in STAGES:
        def good(v):
            if v["auc"] is None or v["baseline_auc"] is None:return False
            if key=="cognitive" and any(x>0 for x in v["negative_common_delta"].values()):return False
            return v["auc"]-v["baseline_auc"]>=.01
        allowed=[(a,v) for a,v in tune[key].items() if a!="abs:0" and good(v)]
        p=max(allowed,key=lambda av:(av[1]["auc"]-av[1]["baseline_auc"],av[1]["common"],-int(av[0].split(":")[1])))[0] if allowed else None
        chosen=p if p and good(check[key][p]) else "abs:0"
        out[key]=dict(proposed=p,selected=chosen,check_pass=chosen!="abs:0")
    return out

def selected_scores(scores,selection):
    return {key:stage(scores,*((selection[key]["selected"].split(":")[0],int(selection[key]["selected"].split(":")[1]))),key) for key in STAGES}

def strict(s):
    m,d,c=[s[k] for k in STAGES];conf=m*np.maximum(d,1-d)
    return np.where(np.isfinite(m)&np.isfinite(d)&np.isfinite(c)&(c>=.5)&(conf>=.6)&(conf>1-m),np.where(d>=.5,2,1),0)
def candidate(s,motion,direction,cognitive):
    m,d,c=[s[k] for k in STAGES]
    return np.where(np.isfinite(m)&np.isfinite(d)&np.isfinite(c)&(m>=motion)&(np.maximum(d,1-d)>=direction)&(c>=cognitive),np.where(d>=.5,2,1),0)
def base_scores(scores):return {k:stage(scores,"abs",0,k) for k in STAGES}

def trial_predictions(r,p):
    out={}
    for rec in np.unique(r["record"]):
        q=(r["record"]==rec)&(r["y"]>0)
        for tr in np.unique(r["trial"][q]):
            z=q&(r["trial"]==tr);k=int(r["y"][z][0]);expected=3 if r["domain"][z][0]=="dreyer" else 4
            if z.sum()!=expected or not np.all(r["y"][z]==k):continue
            v=p[z];pred=next((i for i in (1,2) if (v==i).sum()>=3 and not np.any((v>0)&(v!=i))),0)
            out[(str(rec),int(tr))]=(k,pred)
    return out
def stats(r,p):
    y=r["y"];t=trial_predictions(r,p)
    return dict(windows=len(y),hand=[int((y==k).sum()) for k in (1,2)],
        correct=[int(((y==k)&(p==k)).sum()) for k in (1,2)],
        wrong=[int(((y==k)&(p>0)&(p!=k)).sum()) for k in (1,2)],
        negatives={str(k):dict(n=int(((y==0)&(r["kind"]==k)).sum()),false=int(((y==0)&(r["kind"]==k)&(p>0)).sum())) for k in np.unique(r["kind"][y==0])},
        trial_n=[sum(a==k for a,b in t.values()) for k in (1,2)],
        trial_correct=[sum(a==k and b==k for a,b in t.values()) for k in (1,2)],
        trial_wrong=[sum(a==k and b not in (0,k) for a,b in t.values()) for k in (1,2)])
def compare(r,b,p):
    y=r["y"];a=trial_predictions(r,b);c=trial_predictions(r,p)
    new=int(((p>0)&(p!=y)&(p!=b)).sum())
    lost=int(((b==y)&(y>0)&(p!=y)).sum());gain=int(((p==y)&(y>0)&(b!=y)).sum())
    nt=sum(v not in (0,k) and v!=a[t][1] for t,(k,v) in c.items())
    lt=sum(v==k and c[t][1]!=k for t,(k,v) in a.items())
    return dict(base=stats(r,b),candidate=stats(r,p),new_errors=new,lost_correct=lost,gained_correct=gain,new_trial_errors=nt,lost_correct_trials=lt,
                pass_risk=bool(new==lost==nt==lt==0 and gain>0))
