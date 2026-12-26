"""Offline independently-qualified evidence and early-trial direction transfer.

A quality mask is an amplitude/availability screen, not proof of intent.
No commands are sent to hardware; missing cognitive evidence never passes.
"""
import numpy as np
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import ocular_correction as oc, cognitive_evidence as ce

GROUPS={"motor":("C3","Cz","C4"),"pair":("C3","C4"),
        "direction":("C3","C4"),"cognitive":("F3","F4","P3","P4","O1","O2"),
        "lite":("F3","F4","P3","P4")}
CHANNELS=tuple(dict.fromkeys(k for a in GROUPS.values() for k in a))
BUDGETS=(0,5,10,20)
THRESHOLDS=(.60,.70,.80,.90)
FLOOR=.25

def features(x,names,fs):
    """Physical channels only; each channel is screened separately."""
    x=np.asarray(x,float);names=tuple(n.upper() for n in names)
    if x.ndim!=3 or x.shape[1]!=len(names) or x.shape[2]!=fs or len(set(names))!=len(names):
        raise ValueError("waveform shape/montage")
    p=np.full((len(x),12,len(CHANNELS)),np.nan)
    for i,k in enumerate(CHANNELS):
        if k.upper() in names:
            p[:,:,i]=oc.power(x[:,names.index(k.upper()):names.index(k.upper())+1],fs,False)[:,:,0]
    lp=np.log(np.maximum(p,1e-12));rel=lp-logsumexp(lp,axis=1,keepdims=True)
    out={}
    for k,channels in GROUPS.items():
        ids=[CHANNELS.index(c) for c in channels]
        a,b=lp[:,:,ids],rel[:,:,ids]
        if k=="direction": # lateral contrasts only, physically measured C3/C4
            a=(a[:,:,0]-a[:,:,1])[:,:,None];b=(b[:,:,0]-b[:,:,1])[:,:,None]
        z=np.c_[a.reshape(len(x),-1),b.reshape(len(x),-1)]
        out[k]=z;out["q_"+k]=np.isfinite(z).all(1)
    return out

def low_indices(key):
    n=1 if key=="direction" else len(GROUPS[key])
    return np.r_[np.arange(n),12*n+np.arange(n)]

def low_weights(r,key):
    """Fit-only stable contrast across whole MI records, with positive floor."""
    x=r[key];q=r["q_"+key]&(r["domain"]=="mi")
    effects=[]
    for rec in np.unique(r["record"][q]):
        a=q&(r["record"]==rec)
        parts=[x[a&(r["y"]==k)] for k in range(3)]
        if min(map(len,parts))<4:continue
        d=parts[2].mean(0)-parts[1].mean(0) if key=="direction" else (parts[1].mean(0)+parts[2].mean(0))/2-parts[0].mean(0)
        effects.append(d/np.maximum(x[a].std(0),.05))
    if not effects:raise ValueError("no usable fit MI records")
    v=np.stack(effects);sign=np.sign(np.median(v,axis=0))
    agreement=np.mean(np.sign(v)==sign,axis=0)
    stability=np.clip(2*(agreement-.5),0,1)
    w=np.ones(x.shape[1]);idx=low_indices(key);w[idx]=FLOOR+(1-FLOOR)*stability[idx]
    return w

class Head:
    def __init__(self,key,weighted=True):self.key=key;self.weighted=weighted
    def fit(self,r):
        q=r["q_"+self.key].copy()
        if self.key=="direction":q &= r["y"]>0
        a=ce.subset(r,q);y=(a["y"]==2).astype(int) if self.key=="direction" else (a["y"]>0).astype(int)
        if len(np.unique(y))!=2:raise ValueError("both classes required")
        x=a[self.key];w=ce.weights(a,y)
        self.weight=low_weights(r,self.key) if self.weighted else np.ones(x.shape[1])
        self.scale=StandardScaler().fit(x,sample_weight=w)
        self.clf=LogisticRegression(C=.1,max_iter=600,random_state=0).fit(self.transform(x),y,sample_weight=w)
        return self
    def transform(self,x):return self.scale.transform(x)*self.weight
    def predict(self,r,profile=None):
        x=r[self.key];q=r["q_"+self.key];s=np.full(len(x),np.nan)
        if q.any():
            z=self.transform(x[q]);logit=self.clf.decision_function(z)
            if profile is not None:
                if self.key!="direction":raise ValueError("direction profile only")
                logit=(z-profile["offset"])@profile["coef"]+profile["intercept"]
            s[q]=expit(logit)
        return s
    def metadata(self):
        return dict(weight=self.weight.tolist(),mean=self.scale.mean_.tolist(),scale=self.scale.scale_.tolist(),
                    coef=self.clf.coef_[0].tolist(),intercept=float(self.clf.intercept_[0]))

def chosen_trials(r,budget):
    """Nested, fixed class quotas, chronological order within class.
    Sampling uses protocol cue labels, never signal quality or test labels."""
    if budget not in BUDGETS:raise ValueError("budget")
    if not budget:return []
    selected=[]
    for label,n in ((1,(budget+1)//2),(2,budget//2)):
        seen=[]
        for i in np.flatnonzero(r["y"]==label):
            key=(str(r["record"][i]),int(r["trial"][i]))
            if key not in seen:seen.append(key)
        if len(seen)<n:return []
        selected.extend([(k,label) for k in seen[:n]])
    return selected

def profile(head,cal,budget):
    """Shrink toward source head. Every labeled trial contributes at most
    one mean, not four correlated windows. No target test statistics."""
    keys=chosen_trials(cal,budget);audit=dict(requested=budget,selected=len(keys),usable=[0,0])
    if not keys:return None,audit
    means=[[],[]]
    for (rec,tr),label in keys:
        q=(cal["record"]==rec)&(cal["trial"]==tr)&(cal["y"]==label)&cal["q_direction"]
        if q.any():means[label-1].append(head.transform(cal["direction"][q]).mean(0))
    counts=[len(a) for a in means];audit["usable"]=counts
    if min(counts)<2:return None,audit
    a,b=[np.mean(v,axis=0) for v in means];n=sum(counts)
    # Center shifts on a balanced labeled target mean; shrink discriminant
    # towards a target contrast in the source standardized feature space.
    shrink=n/(n+20.)
    source=head.clf.coef_[0];contrast=b-a
    norm=np.linalg.norm(contrast)
    target=contrast/max(norm,1e-12)*np.linalg.norm(source)
    return dict(offset=shrink*(a+b)/2,coef=(1-shrink)*source+shrink*target,
                intercept=float((1-shrink)*head.clf.intercept_[0])),audit

class Study:
    def fit(self,r):
        self.heads={k:Head(k).fit(r) for k in GROUPS}
        self.retained={k:Head(k,False).fit(r) for k in GROUPS}
        return self
    def scores(self,r,cal=None,budget=0,retain=False):
        h=self.retained if retain else self.heads
        if budget and cal is None:raise ValueError("calibration required")
        prof,audit=profile(h["direction"],cal,budget) if budget else (None,dict(requested=0,selected=0,usable=[0,0]))
        scores={k:v.predict(r,prof if k=="direction" else None) for k,v in h.items()}
        return scores,audit

def command(scores,modular=False,threshold=.60):
    """All mandatory modules must offer evidence. Use trained alternative
    heads when primary quality fails; no unobserved channel is imputed."""
    if not .5<=threshold<=1:raise ValueError("threshold")
    m,d,c=[np.asarray(scores[k],float) for k in ("motor","direction","cognitive")]
    if modular:
        m=np.where(np.isfinite(m),m,scores["pair"])
        c=np.where(np.isfinite(c),c,scores["lite"])
    q=np.isfinite(m)&np.isfinite(d)&np.isfinite(c)
    conf=m*np.maximum(d,1-d)
    return np.where(q&(c>=.5)&(conf>=threshold)&(conf>1-m),np.where(d>=.5,2,1),0).astype(int)

def rescue(base,alternative):
    """Do not revoke or flip a baseline command."""
    a,b=np.asarray(base),np.asarray(alternative)
    if a.shape!=b.shape or not np.isin(a,[0,1,2]).all() or not np.isin(b,[0,1,2]).all():
        raise ValueError("commands")
    return np.where(a==0,b,a)

def trial_commands(r,p):
    """All four cue-assigned complete windows required for trial eligibility;
    missing evidence is counted as abstention. Three concordant commands."""
    out={}
    for rec in np.unique(r["record"]):
        q=(r["record"]==rec)&(r["y"]>0)
        for t in np.unique(r["trial"][q]):
            a=q&(r["trial"]==t)
            if a.sum()!=4 or len(set(r["y"][a]))!=1:continue
            v=p[a];label=int(r["y"][a][0])
            pred=next((k for k in (1,2) if (v==k).sum()>=3 and not np.any((v>0)&(v!=k))),0)
            out[(str(rec),int(t))]=(label,pred)
    return out

def metrics(r,p):
    y=r["y"];tr=trial_commands(r,p)
    return dict(windows=len(y),hand=[int((y==k).sum()) for k in (1,2)],
        correct=[int(((y==k)&(p==k)).sum()) for k in (1,2)],
        wrong=[int(((y==k)&(p>0)&(p!=k)).sum()) for k in (1,2)],
        negative={str(k):dict(n=int(((y==0)&(r["kind"]==k)).sum()),false=int(((y==0)&(r["kind"]==k)&(p>0)).sum())) for k in np.unique(r["kind"][y==0])},
        trial_n=[sum(a==k for a,b in tr.values()) for k in (1,2)],
        trial_correct=[sum(a==k and b==k for a,b in tr.values()) for k in (1,2)],
        trial_wrong=[sum(a==k and b not in (0,k) for a,b in tr.values()) for k in (1,2)])

def compare(r,base,candidate):
    y=r["y"];a=metrics(r,base);b=metrics(r,candidate)
    new=(candidate>0)&(candidate!=y)&(candidate!=base)
    at,bt=trial_commands(r,base),trial_commands(r,candidate)
    newtr=sum(p not in (0,k) and p!=at[t][1] for t,(k,p) in bt.items())
    losttr=sum(p==k and bt[t][1]!=k for t,(k,p) in at.items())
    lost=int(((base==y)&(y>0)&(candidate!=y)).sum())
    gain=int(((candidate==y)&(y>0)&(base!=y)).sum())
    passed=not new.any() and newtr==0 and losttr==0 and lost==0 and gain>0
    return dict(base=a,candidate=b,new_errors=int(new.sum()),new_trial_errors=newtr,lost_trials=losttr,lost_correct=lost,gained_correct=gain,
        new_error_kind={str(k):int((new&(r["kind"]==k)).sum()) for k in np.unique(r["kind"][new])},
        pass_risk=bool(passed))

def quality(r):
    q={k:r["q_"+k] for k in GROUPS}
    common=q["motor"]&q["direction"]&q["cognitive"]
    available=(q["motor"]|q["pair"])&q["direction"]&(q["cognitive"]|q["lite"])
    return dict(n=len(common),**{k:int(v.sum()) for k,v in q.items()},common=int(common.sum()),modular=int(available.sum()),
                recoverable_quality_only=int((available&~common).sum()))
