"""Domain-balanced lightweight temporal/spatial views and unknown-intent veto.

Only source training people fit shared features. Prefix reference whitening is
label-free at test time. A separate target-vs-other head is fit only on the
domain with explicit non-target movement labels. A class-specific verifier
learns high-confidence mistakes from disjoint source calibration people.
"""
import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from . import cross_day as cd
from . import decoupled as d
from . import spatial_conflict as sc

GRID=tuple(itertools.product((.60,.70,.80),(.60,.70,.80),(.50,.65,.80),(.55,.70,.85)))
FIXED=(.70,.65,.65,.70)

def usable(z):
    return bool(z["ref_ok"] and all((z["ok"]&(z["y"]==k)).sum()>=4 for k in (0,1,2)))

def views(c):
    """No new trainable encoder; mean, signed and absolute window change."""
    if not len(c):return np.empty((0,600)),np.empty((0,200))
    x=d.window_tangent(c);diag=np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12)
    e=diag.sum(-1);bp=np.log(e/np.maximum(e.sum(-1,keepdims=True),1e-12))
    pairs=(("FC3","FC4"),("C1","C2"),("C3","C4"),("CP3","CP4"))
    lat=np.stack([np.log(diag[...,cd.CHANNELS.index(a)])-np.log(diag[...,cd.CHANNELS.index(b)]) for a,b in pairs],axis=-1).reshape(len(c),2,16)
    f=np.concatenate([x,bp,lat],axis=-1);mean=f.mean(1);delta=f[:,1]-f[:,0]
    return np.column_stack([mean,delta,np.abs(delta)]),mean

def prepare(z,align):
    take=z["ok"]&bool(z["ref_ok"]);c=z["c"][take]
    if align:c=z["ref"]@c@z["ref"]
    x,h=views(c);return dict(domain=z["domain"],person=z["p"],y=z["y"][take],motion=x,hand=h)

def weights(blocks):
    domains=sorted({b["domain"] for b in blocks})
    count={k:sum(b["domain"]==k for b in blocks) for k in domains}
    return [1/(len(domains)*count[b["domain"]]) for b in blocks]

def classes(y,stage):
    if stage=="motion":
        positive=[k for k in sorted(set(y)) if k>0];return [(0,0,.5)]+[(k,1,.5/len(positive)) for k in positive]
    if stage=="hand":return [(1,0,.5),(2,1,.5)]
    if stage=="target":
        other=[k for k in sorted(set(y)) if k>2]
        return [(1,1,.25),(2,1,.25)]+[(k,0,.5/len(other)) for k in other]
    raise ValueError("Unknown stage")

def stage_arrays(blocks,stage):
    if stage=="target":blocks=[b for b in blocks if (b["y"]>2).any()]
    if not blocks:raise ValueError("No training blocks")
    mass=weights(blocks);xs=[];ys=[];ws=[];ds=[]
    feat="motion" if stage=="motion" else "hand"
    for b,m in zip(blocks,mass):
        for k,label,w in classes(b["y"],stage):
            ix=b["y"]==k
            if not ix.any():raise ValueError("Missing stage stratum")
            xs.append(b[feat][ix]);ys.append(np.full(ix.sum(),label));ws.append(np.full(ix.sum(),m*w/ix.sum()));ds.extend([b["domain"]]*ix.sum())
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(ws),np.asarray(ds)

def stable_mask(x,y,w,domains,fraction=.60):
    effects=[]
    for p in np.unique(domains):
        ix=domains==p
        if not (y[ix]==0).any() or not (y[ix]==1).any():raise ValueError("Domain lacks binary class")
        pos=ix&(y==1);neg=ix&(y==0)
        a=np.average(x[pos],axis=0,weights=w[pos]);b=np.average(x[neg],axis=0,weights=w[neg])
        u=np.average(x[ix],axis=0,weights=w[ix]);sd=np.sqrt(np.average((x[ix]-u)**2,axis=0,weights=w[ix]))
        effects.append((a-b)/np.maximum(sd,1e-8))
    e=np.stack(effects)
    # Favor directionally consistent class contrasts over domain-specific ones.
    score=np.abs(e.mean(0))/(1+e.std(0))*np.abs(np.sign(e).mean(0))
    keep=max(1,int(np.ceil(x.shape[1]*fraction)))
    return np.sort(np.argsort(-score,kind="stable")[:keep])

def fit(x,y,w):
    if len(np.unique(y))!=2 or not np.isfinite(x).all():raise ValueError("Bad fitting input")
    w=w*len(w)/w.sum()
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1500,random_state=0)).fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=w)

class DomainModel:
    def __init__(self,days,align=True,stable=True):
        self.align=align;self.stable=stable
        b=[prepare(z,align) for z in days if usable(z)]
        self.training_counts={k:sum(x["domain"]==k for x in b) for k in sorted({x["domain"] for x in b})}
        if len(self.training_counts)<2:raise ValueError("Multiple training domains required")
        self.heads={};self.masks={}
        for stage in ("motion","hand","target"):
            x,y,w,domains=stage_arrays(b,stage)
            mask=stable_mask(x,y,w,domains) if stable and stage!="target" else np.arange(x.shape[1])
            self.masks[stage]=mask;self.heads[stage]=fit(x[:,mask],y,w)
    def score(self,z):
        b=prepare(z,self.align);out=np.column_stack([np.zeros(len(z["y"])),np.full(len(z["y"]),.5),np.zeros(len(z["y"]))])
        take=z["ok"]&bool(z["ref_ok"])
        if take.any():
            for i,k in enumerate(("motion","hand","target")):
                x=b["motion" if k=="motion" else "hand"][:,self.masks[k]]
                out[take,i]=self.heads[k].predict_proba(x)[:,1]
        return out

def hand_conf(s,k):return 1-s[:,1] if k==1 else s[:,1]

def verifier_features(s,control,k):
    h=hand_conf(s,k);other=hand_conf(control,k)
    return np.column_stack([s[:,0],h,s[:,2],np.minimum(s[:,0],h),s[:,0]*h,
                            control[:,0],other,control[:,2],np.abs(s[:,0]-control[:,0]),np.abs(h-other),np.abs(s[:,2]-control[:,2])])

class ErrorVerifier:
    def __init__(self,records):
        self.heads=[];self.hard_wrong=[]
        mass=weights(records)
        for k in (1,2):
            xx=[];yy=[];ww=[];hard=0
            for r,m in zip(records,mass):
                ok=r["ok"];y=r["y"];s=r["stable"];c=r["aligned"];x=verifier_features(s,c,k)
                correct=ok&(y==k);wrong=ok&(y!=k)
                if not correct.any() or not wrong.any():continue
                # Balance each participant's binary strata. Upweight confident
                # wrong events rather than throwing out weak negatives.
                h=np.minimum(s[:,0],hand_conf(s,k))
                boost=1+3*h[wrong]**2;hard+=int((wrong&(h>=.70)).sum())
                xx.extend([x[correct],x[wrong]]);yy.extend([np.ones(correct.sum()),np.zeros(wrong.sum())])
                ww.extend([np.full(correct.sum(),.5*m/correct.sum()),.5*m*boost/boost.sum()])
            self.heads.append(fit(np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)))
            self.hard_wrong.append(hard)
    def score(self,r):
        out=np.zeros((len(r["y"]),2));ok=r["ok"]
        for i,k in enumerate((1,2)):
            if ok.any():out[ok,i]=self.heads[i].predict_proba(verifier_features(r["stable"],r["aligned"],k)[ok])[:,1]
        return out

def direct(s,ok,m=.70,h=.65,target=None,verifier=None,q=.70):
    out=np.full(len(s),-1,int)
    for k in (1,2):
        take=ok&(s[:,0]>=m)&(hand_conf(s,k)>=h)
        if target is not None:take&=s[:,2]>=target
        if verifier is not None:take&=verifier[:,k-1]>=q
        out[take]=k
    return out

def candidate(r,params,base=None):
    out=r["base"].copy() if base is None else base.copy();out[~r["ok"]]=-1
    if params is None:return out
    m,h,t,q=params;p=direct(r["stable"],r["ok"],m,h,t,r["verify"],q)
    ix=(out==-1)&(p>0);out[ix]=p[ix]
    return out

def veto(r,target=.65,q=.70):
    # Diagnostic abstention-only policy; cannot introduce a command or flip it.
    out=r["base"].copy();out[~r["ok"]]=-1
    for k in (1,2):
        bad=(r["stable"][:,2]<target)|(r["verify"][:,k-1]<q)
        out[(out==k)&bad]=-1
    return out

def changes(records,ps):
    out={}
    for name,truth in (("rest",lambda y:y==0),("left",lambda y:y==1),("right",lambda y:y==2),("other",lambda y:y>2)):
        for k in (1,2):
            added=removed=0;subjects=set();new=set()
            for r,p in zip(records,ps):
                use=truth(r["y"]);key=(r["domain"],r["person"])
                if use.any():subjects.add(key)
                a=int((use&(p==k)&(r["base"]!=k)).sum());b=int((use&(p!=k)&(r["base"]==k)).sum())
                added+=a;removed+=b
                if a:new.add(key)
            out[f"{name}->{k}"]=dict(added=added,removed=removed,people=len(subjects),people_new=len(new))
    return out

def strict(d):
    gains=[d["left->1"]["added"]-d["left->1"]["removed"],d["right->2"]["added"]-d["right->2"]["removed"]]
    wrong=[v for k,v in d.items() if k not in ("left->1","right->2")]
    return min(gains)>=0 and sum(gains)>0 and all(v["added"]==0 for v in wrong)

def select(records):
    ranked=[]
    for p in GRID:
        d=changes(records,[candidate(r,p) for r in records])
        if strict(d):ranked.append((d["left->1"]["added"]+d["right->2"]["added"],min(d["left->1"]["added"],d["right->2"]["added"]),p,d))
    if not ranked:return dict(params=None,eligible=0,development=None)
    _,_,p,d=max(ranked,key=lambda z:z[:3]);return dict(params=list(p),eligible=len(ranked),development=d)
