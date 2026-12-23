"""Few-shot subject transfer using source priors and regularized personal CSP.

Training/calibration consumes first N annotated motor-trial IDs only, plus
matched preceding no-cue proxies when available. Evaluation features require
no labels and use a separate session's unlabeled covariance reference.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit,logit
from . import cross_day as cd
from . import decoupled as dc
from . import domain_open as prior
from . import spatial_conflict as sc
from . import physio_transfer as pt

BUDGETS=(0,5,10,20,40)
MODES=("bias_only","local_linear","shared_residual","personal_spatial")
STAGES=("motion","hand","target")
EXPLORATORY="validated_spatial"
MIN_PER_CLASS=2
CSP_PRIOR=20.
CLASSES=dict(pt.CLASSES);CLASSES[7]="tongue"

def select_trials(trial,n):
    if n not in BUDGETS:raise ValueError("Unknown label budget")
    return pt.split_trials(trial,n)[0]
def stage_labels(y,stage):
    if stage=="motion":return np.ones(len(y),bool),y>0
    if stage=="hand":return np.isin(y,(1,2)),y==2
    if stage=="target":return y>0,np.isin(y,(1,2))
    raise ValueError("Unknown stage")
def usable(z):
    return np.asarray(z["ok"],bool)&bool(z["ref_ok"])
def aligned(z,mask):
    c=z["c"][mask];r=z["ref"]
    return cd.sym(r@c@r)
def stage_cov(c,stage):
    return dc.symmetric(c) if stage=="motion" else c
def project_csp(c,w,stage):
    z=sc.normalized(stage_cov(c,stage))
    v=np.einsum("bik,nwbij,bjk->nwbk",w,z,w,optimize=True)
    f=np.log(np.maximum(v,1e-12)).reshape(len(c),2,-1)
    e=np.log(np.maximum(np.trace(c,axis1=-2,axis2=-1),1e-12))
    d=np.log(np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12))
    if stage=="motion":
        d=(d+d[...,dc.MIRROR])*.5
    lat=np.stack([d[...,l]-d[...,r] for l,r in ((0,1),(2,3),(4,6),(7,8))],axis=-1)
    f=np.concatenate([f,e,np.abs(lat).reshape(len(c),2,-1) if stage=="motion" else lat.reshape(len(c),2,-1)],axis=-1)
    return pt.summaries(f,hand=(stage=="hand"))

def means(c,y,stage):
    keep,label=stage_labels(y,stage);x=sc.normalized(stage_cov(c[keep],stage));a=label[keep]
    # Equal subgroup mass within each class to prevent dominant task types
    # (e.g. Weibo compound movements) from dominating class means.
    out=[]
    for k in (0,1):
        sub=y[keep][a==k]
        if not len(sub):out.append((None,0));continue
        v=x[a==k]
        out.append((np.stack([v[sub==j].mean((0,1)) for j in np.unique(sub)]).mean(0),len(sub)))
    return out

def shared_means(records,stage):
    b=[]
    for z in records:
        mask=usable(z)
        if not mask.any():continue
        y=z["y"][mask]
        inc,l=stage_labels(y,stage)
        if any((inc&(l==k)).sum()<MIN_PER_CLASS for k in (0,1)):continue
        a=means(aligned(z,mask),y,stage)
        b.append(dict(domain=z["domain"],person=z["p"],mean=np.stack([x for x,n in a])))
    if not b:raise ValueError("No paired source class means")
    return sum(m*v["mean"] for v,m in zip(b,prior.weights(b)))
def personal_means(shared,c,y,stage):
    a=means(c,y,stage);out=[]
    for j,(v,n) in enumerate(a):
        # Leave insufficient classes exactly at the source estimate.
        w=n/(n+CSP_PRIOR) if n>=MIN_PER_CLASS else 0.
        out.append((1-w)*shared[j]+w*v if w else shared[j])
    return np.stack(out)
def filters(pair):
    if pair.shape!=(2,len(cd.BANDS),cd.N,cd.N):raise ValueError("Invalid class covariances")
    out=[]
    for neg,pos in zip(*pair):
        neg=.9*cd.sym(neg)+.1*np.eye(cd.N)/cd.N
        pos=.9*cd.sym(pos)+.1*np.eye(cd.N)/cd.N
        _,w=eigh(pos,pos+neg)
        out.append(w[:,[0,1,-2,-1]])
    return np.stack(out)

class Residual:
    """MAP-like logistic offset: shared log-odds plus L2-regularized local scores."""
    def __init__(self,x,y,p,mode):
        if len(x)!=len(y) or len(p)!=len(y) or not np.isfinite(x).all():raise ValueError("Bad fit data")
        self.enabled=bool(min((y==0).sum(),(y==1).sum())>=MIN_PER_CLASS)
        self.mode=mode
        if not self.enabled:return
        y=np.asarray(y,float)
        self.mu=x.mean(0);self.sd=np.maximum(x.std(0),.25)
        a=np.clip((x-self.mu)/self.sd,-5,5)
        if mode=="bias_only":a=np.empty((len(x),0))
        a=np.column_stack([np.ones(len(x)),a])
        o=np.zeros(len(p)) if mode=="local_linear" else logit(np.clip(p,1e-5,1-1e-5))
        weights=np.where(y==1,.5/(y==1).sum(),.5/(y==0).sum())
        # Stronger regularization for very small support, fixed before evaluation.
        reg=4/max(len(y),1);penalty=np.full(a.shape[1],reg);penalty[0]=reg*.5
        def loss(beta):
            t=o+a@beta
            v=np.sum(weights*(np.logaddexp(0,t)-y*t))+.5*np.sum(penalty*beta*beta)
            g=a.T@(weights*(expit(t)-y))+penalty*beta
            return v,g
        res=minimize(loss,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":200,"ftol":1e-10})
        if not res.success or not np.isfinite(res.x).all():self.enabled=False;return
        self.beta=res.x
    def score(self,x,p):
        if not self.enabled:return p.copy()
        a=np.clip((x-self.mu)/self.sd,-5,5)
        if self.mode=="bias_only":a=np.empty((len(x),0))
        a=np.column_stack([np.ones(len(x)),a])
        o=np.zeros(len(p)) if self.mode=="local_linear" else logit(np.clip(p,1e-5,1-1e-5))
        return expit(o+a@self.beta)

class Shared:
    def __init__(self,records):
        self.decoder=prior.DomainModel(records,align=True,stable=True)
        self.means={k:shared_means(records,k) for k in STAGES}
        self.filters={k:filters(v) for k,v in self.means.items()}
    def score(self,z):
        return self.decoder.score(z)

def validated_stage(source,c,y,s,trial,all_ids,stage,j):
    """Post-hoc exploratory gate: first 60% fit, last 40% labeled validation.
    No extra label budget or day-two labels. Insufficient support => no update.
    """
    n=len(all_ids);cut=int(.6*n)
    tr=np.isin(trial,all_ids[:cut]);va=np.isin(trial,all_ids[cut:])
    keep,l=stage_labels(y,stage)
    tr&=keep;va&=keep
    if min((tr&l).sum(),(tr&~l).sum(),(va&l).sum(),(va&~l).sum())<2:return False
    w=filters(personal_means(source.means[stage],c[tr],y[tr],stage))
    h=Residual(project_csp(c[tr],w,stage),l[tr],s[tr,j],"personal_spatial")
    if not h.enabled:return False
    pred=h.score(project_csp(c[va],w,stage),s[va,j])
    lab=l[va];base=s[va,j]
    def losses(p):
        p=np.clip(p,1e-5,1-1e-5)
        return np.array([-np.log(1-p[~lab]).mean(),-np.log(p[lab]).mean()])
    delta=losses(pred)-losses(base)
    return bool(delta.mean()<=-.02 and delta.max()<=.05)

class Personal:
    def __init__(self,source,day1,budget,mode,shared_scores=None):
        self.mode=mode;self.budget=budget;self.heads={};self.filters={};self.enabled={}
        early=select_trials(day1["trial"],budget)
        use=early&usable(day1);self.labeled=int(len(np.unique(day1["trial"][early])))
        self.good_trials=int(len(np.unique(day1["trial"][use&(day1["y"]>0)])))
        self.valid_segments=int(use.sum())
        if not use.any():
            self.enabled={k:False for k in STAGES};return
        y=day1["y"][use];c=aligned(day1,use);s=(source.score(day1) if shared_scores is None else shared_scores)[use]
        for j,k in enumerate(STAGES):
            mask,l=stage_labels(y,k);n0=int((mask&~l).sum());n1=int((mask&l).sum())
            self.enabled[k]=False
            if min(n0,n1)<MIN_PER_CLASS:continue
            if mode==EXPLORATORY and not validated_stage(source,c,y,s,day1["trial"][use],np.unique(day1["trial"][early]),k,j):continue
            w=filters(personal_means(source.means[k],c,y,k)) if mode in ("personal_spatial","local_linear",EXPLORATORY) else source.filters[k]
            self.filters[k]=w;f=project_csp(c[mask],w,k)
            h=Residual(f,l[mask],s[mask,j],mode);self.heads[k]=h;self.enabled[k]=h.enabled
    def score(self,source,day2,shared_scores=None):
        out=(source.score(day2) if shared_scores is None else shared_scores).copy()
        mask=usable(day2)
        if not mask.any():return out
        c=aligned(day2,mask)
        for j,k in enumerate(STAGES):
            if self.enabled[k]:out[mask,j]=self.heads[k].score(project_csp(c,self.filters[k],k),out[mask,j])
        return out
