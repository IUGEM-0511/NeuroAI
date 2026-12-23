"""Individual visual/cognitive reference and delayed motor witness.
Research only: signal windows are not proof of volition or device safety.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from . import delayed_intent_data as d
from . import cue_decoupling as prior

HAND=(1,2)
REF=(0,5,6)
RISK=prior.RISK.copy()
BASE_GRID=(.5,.6,.7,.8,.9,.95,.98,1.01)
DIRECTION_GRID=(.55,.65,.75,.85,.95,1.01)
VETO_GRID=(.5,.65,.8,.9,1.01)
RECOVERY_GRID=(.6,.7,.8,.9,.95,1.01)
SIDE_GRID=(.65,.8)
PERSIST=2
INDEPENDENT_HOPS=4 # one complete 1-s window separation, not overlap
MIN_BASE_MOTION=.4

def personal_profile(x,y,ok):
    q=ok&np.isin(y,REF)
    if q.sum()<40:return None
    med=np.median(x[q],0)
    mad=np.maximum(np.median(np.abs(x[q]-med),0)*1.4826,.25)
    return med,mad

def normalize(x,p):return np.clip((x-p[0])/p[1],-8,8)

def controls(x):
    # Frontal/central midline slow activity and posterior visual region.
    # Not assumed to be pure visual EEG; use only as nuisance proxy.
    a=x[:,[0,2,3,4,9,15],:2].reshape(len(x),-1)
    b=x[:,[18,19,20,21],:].reshape(len(x),-1)
    return np.concatenate([a,b],1)

def physiology(x):
    # Mu and beta power only in sensorimotor and local contrast channels.
    a=x[:,[6,7,8,9,10,11,12,22,23],2:].reshape(len(x),-1)
    left=x[:,7,2:]-x[:,[1,13],2:].mean(1)
    right=x[:,11,2:]-x[:,[5,17],2:].mean(1)
    return np.concatenate([a,left,right,x[:,7,2:]-x[:,11,2:],x[:,22,2:]-x[:,23,2:]],1)

def direction_features(x):
    return np.concatenate([x[:,[7,11,22,23],2:].reshape(len(x),-1),x[:,7,2:]-x[:,11,2:],x[:,22,2:]-x[:,23,2:]],1)

def sample(rows,early=False,cap=1000):
    xs=[];ys=[];gs=[]
    for person in sorted({r["person"] for r in rows}):
        records=[r for r in rows if r["person"]==person]
        x=np.concatenate([r["x"] for r in records]);y=np.concatenate([r["y"] for r in records])
        ph=np.concatenate([r["phase"] for r in records]);ok=np.concatenate([r["ok"] for r in records])
        q=ok&((ph!=d.EARLY)|early)
        for c in np.unique(y[q]):
            ix=np.flatnonzero(q&(y==c));ix=ix[np.linspace(0,len(ix)-1,min(cap,len(ix))).astype(int)]
            xs.append(x[ix]);ys.append(y[ix]);gs.extend([person]*len(ix))
    if not xs:raise ValueError("No usable training rows")
    return np.concatenate(xs),np.concatenate(ys),np.array(gs)

def nuisance(x,y,g):
    q=np.isin(y,REF)
    if q.sum()<40:raise ValueError("Insufficient nonmotor calibration")
    w=prior.weights(y[q],g[q])
    return Ridge(alpha=40.).fit(controls(x[q]),physiology(x[q]),sample_weight=w)

def physiological_residual(x,global_nuisance,local=None):
    p=physiology(x);z=global_nuisance.predict(controls(x))
    if local is not None:z=.5*z+.5*local.predict(controls(x))
    # Preserve raw physiology to avoid erasing valid co-occurring motor activity.
    return np.concatenate([p,p-z],axis=1)

class Baseline:
    def __init__(self,x,y,g):
        w=prior.weights(y,g);q=np.isin(y,HAND)
        self.motor=prior.classifier(x.reshape(len(x),-1),q,w)
        self.direction=prior.classifier(direction_features(x[q]),y[q]==2,w[q])
    def score(self,x):
        return prior.proba(self.motor,x.reshape(len(x),-1)),prior.proba(self.direction,direction_features(x))

class Witness:
    def __init__(self,x,y,g,n,local_n=None,hard=None):
        self.n=n;self.local=local_n
        w=prior.weights(y,g);q=np.isin(y,HAND)
        if hard is not None:w=w*(1+3*np.asarray(hard)*(~q))
        v=physiological_residual(x,n,local_n)
        self.motor=prior.classifier(v,q,w)
        self.left=prior.classifier(v,y==1,w)
        self.right=prior.classifier(v,y==2,w)
        self.side=prior.classifier(direction_features(x[q]),y[q]==2,w[q])
        self.control_motion=prior.classifier(controls(x),q,w)
        self.control_side=prior.classifier(controls(x[q]),y[q]==2,w[q])
    def score(self,x):
        v=physiological_residual(x,self.n,self.local)
        return dict(witness=prior.proba(self.motor,v),left=prior.proba(self.left,v),
            right=prior.proba(self.right,v),side=prior.proba(self.side,direction_features(x)),
            control_motion=prior.proba(self.control_motion,controls(x)),control_side=prior.proba(self.control_side,controls(x)))

def fit(rows):
    x,y,g=sample(rows)
    b=Baseline(x,y,g)
    u,v,p=sample(rows,early=True)
    n=nuisance(u,v,p)
    # Out-of-person hard negative mining only on fit people.
    hard=np.zeros(len(y))
    for group in np.unique(g):
        q=g==group
        local=Baseline(x[~q],y[~q],g[~q])
        hard[q]=local.score(x[q])[0]
    return b,Witness(x,y,g,n,hard=hard),n

def models_for(cal,global_n):
    try:
        x,y,g=sample(cal);a,b,c=sample(cal,early=True)
        if not all((y==i).sum()>=12 for i in HAND):return None,None
        ln=nuisance(a,b,c)
        return Baseline(x,y,g),Witness(x,y,g,global_n,ln)
    except ValueError:return None,None

def score(cal,rows,models):
    b,w,n=models;out=[]
    for person in sorted({r["person"] for r in rows}):
        local_b,local_w=models_for([r for r in cal if r["person"]==person],n)
        for r in [z for z in rows if z["person"]==person]:
            q=r["ok"];x=r["x"][q]
            keys=("motion","direction","witness","left","right","side","control_motion","control_side")
            a={k:np.full(len(q),np.nan) for k in keys}
            if q.any():
                m,s=b.score(x);v=w.score(x)
                if local_b is not None:
                    lm,ls=local_b.score(x);m=.6*m+.4*lm;s=.6*s+.4*ls
                if local_w is not None:
                    lv=local_w.score(x)
                    for k in v:v[k]=.6*v[k]+.4*lv[k]
                for k,j in dict(v,motion=m,direction=s).items():a[k][q]=j
            out.append(dict(a,person=person,domain=r["domain"],run=r["run"],y=r["y"],
                phase=r["phase"],trial=r["trial"],tick=r["tick"],ok=q,local=local_b is not None))
    return out

def primary(rows):
    """Offline labels select scored phases only; phase not a classifier feature."""
    return [{k:(v[r["phase"]!=d.EARLY] if isinstance(v,np.ndarray) else v) for k,v in r.items()} for r in rows]

def stable(raw,tick,independent=False):
    """Consecutive outputs, optional non-overlapping evidence 1 s earlier.
    Never bridge recording, phase, trial, missing/invalid window, or side change.
    """
    raw=np.asarray(raw);tick=np.asarray(tick)
    out=prior.persist(raw,tick)
    if not independent:return out
    h=INDEPENDENT_HOPS;v=np.zeros_like(out)
    if len(raw)>h:
        q=out[h:]>0
        for i in range(1,h+1):q&=(raw[h:]==raw[h-i:len(raw)-i])&(tick[h:]-tick[h-i:len(raw)-i]==i)
        v[h:]=np.where(q,out[h:],0)
    return v

def baseline(r,mt,dt):
    good=r["ok"]&np.isfinite(r["direction"])&np.isfinite(r["motion"])&(r["motion"]>=mt)
    v=np.where(good&(r["direction"]>=dt),2,np.where(good&(r["direction"]<=1-dt),1,0))
    return stable(v,r["tick"])

def protected(r,base,vt,rt=1.01,st=.8,independent=True):
    good=r["ok"]&np.isfinite(r["witness"])&np.isfinite(r["side"])&(r["witness"]>=vt)
    left=(r["side"]<=1-st)&(r["left"]>=rt)&(r["direction"]<=.5)
    right=(r["side"]>=st)&(r["right"]>=rt)&(r["direction"]>=.5)
    keep=good&(((base==1)&(r["side"]<=.5)&(r["left"]>=.5))|((base==2)&(r["side"]>=.5)&(r["right"]>=.5)))
    raw=np.where(good&(r["motion"]>=MIN_BASE_MOTION),np.where(left&~right,1,np.where(right&~left,2,0)),0)
    recovered=stable(raw,r["tick"],independent)
    # Never change an existing accepted command into another direction.
    return np.where(keep,base,np.where(base==0,recovered,0))

class RiskAudit:
    """Compare each dataset independently; episodes use 250ms hop exposure."""
    def __init__(self,rows):
        self.rows=rows
        self.indices={k:[i for i,r in enumerate(rows) if r["domain"]==k] for k in sorted({r["domain"] for r in rows})}
        self.audits={k:prior.Audit([rows[i] for i in ix]) for k,ix in self.indices.items()}
    def metric(self,commands):
        out={}
        for k,ix in self.indices.items():
            m=self.audits[k].metric([commands[i] for i in ix])
            for v in m.values():
                v["hours"]=v["frames"]*d.HOP/3600
                v["episodes_per_hour"]=v["episodes"]/v["hours"] if v["hours"] else 0.
            out[k]=m
        return out

def passes(m):return all(prior.passes(v) for v in m.values())
def compare(base,new):
    if base.keys()!=new.keys():raise ValueError("Different audit domains")
    by={k:prior.compare(base[k],new[k]) for k in base}
    return dict(no_increase=all(v["no_increase"] for v in by.values()),per_domain=by)

def totals(m):
    v=[prior.totals(z) for z in m.values()]
    return {k:sum(a[k] for a in v) for k in v[0]}

def rank(m):
    z=totals(m);return z["correct"],z["right_correct"],-z["wrong"],-z["false_trials"],-z["false_episodes"]

def calibrate(rows):
    a=RiskAudit(rows);best=None
    for mt in BASE_GRID:
        for dt in DIRECTION_GRID:
            p=[baseline(r,mt,dt) for r in rows];m=a.metric(p)
            if passes(m):
                k=rank(m)+(mt+dt,)
                if best is None or k>best[0]:best=k,dict(mt=mt,dt=dt,metrics=m),p
    _,b,p=best
    out={"baseline":b}
    # Two predeclared candidates: veto-only, delayed nonoverlapping recovery.
    for name,rt_set in (("veto",(1.01,)),("delayed",RECOVERY_GRID)):
        best=None
        for vt in VETO_GRID:
            for rt in rt_set:
                for st in SIDE_GRID if rt<=1 else (.8,):
                    z=[protected(r,c,vt,rt,st) for r,c in zip(rows,p)];m=a.metric(z)
                    if not passes(m) or not compare(b["metrics"],m)["no_increase"]:continue
                    k=rank(m)+(vt+rt+st,)
                    if best is None or k>best[0]:best=k,dict(vt=vt,rt=rt,st=st,metrics=m)
        out[name]=best[1]
    return out

def auc_by_phase(rows):
    """Trial-mean scores, macro over people; never treat overlapping windows
    as independent observations. Compare same hand/nonhand task labels across phases.
    """
    result={}
    for person in sorted({r["person"] for r in rows}):
        rr=[r for r in rows if r["person"]==person];out={}
        for phase in (d.EARLY,d.LATE):
            z={}
            for k,classes,target in (
                    ("motion",(1,2,3,4,5),lambda y:y in HAND),
                    ("witness",(1,2,3,4,5),lambda y:y in HAND),
                    ("control_motion",(1,2,3,4,5),lambda y:y in HAND),
                    ("direction",HAND,lambda y:y==2),
                    ("side",HAND,lambda y:y==2),
                    ("control_side",HAND,lambda y:y==2)):
                label=[];v=[]
                for r in rr:
                    q=(r["phase"]==phase)&np.isin(r["y"],classes)&np.isfinite(r[k])
                    for t in np.unique(r["trial"][q]):
                        i=q&(r["trial"]==t);label.append(target(int(r["y"][i][0])));v.append(float(r[k][i].mean()))
                if len(set(label))==2:z[k]=float(roc_auc_score(label,v))
            out["early" if phase==d.EARLY else "late"]=z
        result[person]=out
    return result
