"""Stage-specific spatiotemporal models and independent agreement guard.

Motion descriptors are reflection-invariant and retain temporal changes.
Hand descriptors average completed windows, fit only motor imagery classes,
and never use motion confidence as an input. No target evaluation labels.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from . import cross_day as cd
from . import spatial_conflict as sc
from . import temporal_hard as th
from . import personal_calibration as pc

MIRROR=np.array([cd.CHANNELS.index(k) for k in ("FC4","FC3","C2","C1","C4","Cz","C3","CP4","CP3")])

def mirror(c):
    return np.take(np.take(c,MIRROR,axis=-1),MIRROR,axis=-2)

def symmetric(c):
    return (c+mirror(c))*.5

def stage_filter(blocks,motion):
    # Fit movement filter on a balanced idle/pooled movement contrast, or
    # direction on left/right only. No direction filter used in motion.
    means=[]
    for c,y,m in blocks:
        z=sc.normalized(symmetric(c) if motion else c)
        l=z[y==1].mean((0,1));r=z[y==2].mean((0,1))
        idle=z[y==0].mean((0,1)) if motion else (l+r)/2
        means.append(m*np.stack([idle,l,r]))
    return sc.filters(sum(means))[0 if motion else 1]

def projection(c,w):
    if not len(c):return np.empty((0,2,len(cd.BANDS)*sc.K))
    v=np.einsum("bik,nwbij,bjk->nwbk",w,sc.normalized(c),w,optimize=True)
    return np.log(np.maximum(v,1e-12)).reshape(len(c),2,-1)

def window_tangent(c):
    if not len(c):return np.empty((0,2,len(cd.BANDS)*cd.N*(cd.N+1)//2))
    eye=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N))
    return cd.features(c.reshape(-1,*c.shape[2:]),eye).reshape(len(c),2,len(cd.BANDS)*cd.N*(cd.N+1)//2)

def motion_features(c,w,absolute=False):
    z=symmetric(c)
    if not len(z):return np.empty((0,(16+180+4)*(2 if absolute else 3)))
    e=np.trace(z,axis1=-2,axis2=-1)
    bp=np.log(np.maximum(e,1e-12)/np.maximum(e.sum(-1,keepdims=True),1e-12))
    f=np.concatenate([projection(z,w),window_tangent(z),bp],axis=-1)
    mean=f.mean(1);delta=f[:,1]-f[:,0]
    return np.column_stack([mean,np.abs(delta)]) if absolute else np.column_stack([mean,delta,np.abs(delta)])

def hand_features(c,w):
    # Direction heads receive mean spatial descriptors, never window deltas.
    a=projection(c,w).mean(1);t=window_tangent(c).mean(1)
    d=np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12)
    contrast=np.stack([np.log(d[...,cd.CHANNELS.index(l)])-np.log(d[...,cd.CHANNELS.index(r)])
                  for l,r in (("C3","C4"),("CP3","CP4"),("FC3","FC4"),("C1","C2"))],axis=-1).mean(1).reshape(len(c),16)
    return a,t,np.column_stack([a,t,contrast])

def fit_motion(blocks,hard=False):
    x,y,w=th.stage_training(blocks,0,hard)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000,random_state=0)).fit(x,y,logisticregression__sample_weight=w*len(y)/w.sum())

def proba(h,x):
    return h.predict_proba(x)[:,1] if len(x) else np.empty(0)

class StageModel:
    def __init__(self,days,masses):
        if len(days)!=len(masses) or not np.isclose(sum(masses),1):raise ValueError("Invalid masses")
        early=th.stage_blocks(days,0,40,masses);late=th.stage_blocks(days,40,60,masses)
        if not all(pc.support(y) for _,y,_ in early+late):raise ValueError("Insufficient training support")
        wp=stage_filter(early,True)
        pilot=fit_motion([(motion_features(c,wp),y,m,np.zeros((len(y),2)),np.zeros(len(y),bool)) for c,y,m in early])
        train=[]
        for (c,y,m),(v,z,_) in zip(early,late):
            p=proba(pilot,motion_features(v,wp));d=np.where(z==0,p,1-p)
            train.append((np.concatenate([c,v]),np.r_[y,z],m,np.column_stack([np.r_[np.zeros(len(y)),d],np.zeros(len(y)+len(z))]),
                          np.r_[np.zeros(len(y),bool),np.ones(len(z),bool)]))
        blocks=[(c,y,m) for c,y,m,_,_ in train]
        self.mw=stage_filter(blocks,True);self.hw=stage_filter(blocks,False)
        self.motion=[]
        for absolute,hard in ((False,False),(True,False),(False,True)):
            self.motion.append(fit_motion([(motion_features(c,self.mw,absolute),y,m,d,e) for c,y,m,d,e in train],hard))
        # Idle examples do not enter the direction fitting, including scaling.
        self.hand=[]
        for i in range(3):
            self.hand.append(sc.train_binary([(hand_features(c,self.hw)[i],y,m) for c,y,m in blocks],"hand"))

    def paths(self,c):
        full=motion_features(c,self.mw);absolute=motion_features(c,self.mw,True)
        m=np.column_stack([proba(h,x) for h,x in zip(self.motion,(full,absolute,full))])
        s=np.column_stack([proba(h,x) for h,x in zip(self.hand,hand_features(c,self.hw))])
        return np.stack([m,s],axis=-1)

def independent_vote(paths,score,cut,n):
    p=pc.validate_paths(paths)
    if n not in (2,3):raise ValueError("Invalid vote quorum")
    candidate=pc.decode(score,cut)
    motion=(p[:,:,0]>=.5).sum(1)>=n
    left=(p[:,:,1]<.5).sum(1)>=n;right=(p[:,:,1]>.5).sum(1)>=n
    return np.where(motion&(((candidate==1)&left)|((candidate==2)&right)),candidate,-1)

def verifier_features(p,base):
    p=pc.validate_paths(p)
    return np.column_stack([p.reshape(len(p),6),base,p.mean(1),np.ptp(p,axis=1),
                            p[:,:,0].min(1),np.abs(p[:,:,1]-.5).min(1)])

def policy(profile,params):
    if profile is None or params is None:return None
    w=profile["weights"];cut=pc.offset(profile["thresholds"],params);cal=profile["cal"];_,_,q,n=params
    floors=np.full(2,np.inf);y=cal["y"];ok=cal["ok"]
    if pc.support(y[ok]):
        c=independent_vote(cal["paths"],pc.fuse(cal["paths"],w),cut,n)
        for k in (1,2):
            take=ok&(cal["base"]==-1)&(c==k);neg=take&(y!=k)
            floor=max(q,float(np.nextafter(cal["verifier"][neg,k-1].max(),np.inf))) if neg.any() else q
            if (take&(y==k)&(cal["verifier"][:,k-1]>=floor)).any():floors[k-1]=floor
    return dict(weights=w,cut=cut,floors=floors,n=n)

def propose(r,params):
    p=policy(r["profile"],params);out=r["base"].copy();out[~r["ok"]]=-1
    if p is None:return out
    cand=independent_vote(r["paths"],pc.fuse(r["paths"],p["weights"]),p["cut"],p["n"])
    for k in (1,2):
        use=r["ok"]&(out==-1)&(cand==k)&(r["new_verifier"][:,k-1]>=p["floors"][k-1]);out[use]=k
    return out

def select(records):
    ranked=[]
    for params in pc.GRID:
        d=sc.paired(records,[propose(r,params) for r in records])
        if sc.strict(d):
            gains=[d["1->1"]["added"],d["2->2"]["added"]]
            ranked.append((sum(gains),min(gains),params,d))
    if not ranked:return dict(params=None,eligible=0,development=None)
    _,_,params,d=max(ranked,key=lambda x:x[:3])
    return dict(params=list(params),eligible=len(ranked),development=d)

def calibration_blocks(donors,target,lo,hi):
    """Ignore unsupported donor blocks, retaining equal remaining donor mass.

    Target calibration is required when personal fitting is requested. At least
    two chronological donor blocks are required; never fill missing classes.
    """
    src=[th.block(z,lo,hi) for z in donors]
    src=[(c,y) for c,y in src if pc.support(y)]
    if len(src)<2:return []
    if target is None:return [(c,y,1/len(src)) for c,y in src]
    c,y=th.block(target,lo,hi)
    if not pc.support(y):return []
    return [(a,b,.5/len(src)) for a,b in src]+[(c,y,.5)]

class Learner:
    def __init__(self,donors,base_heads,target=None):
        self.base_heads=base_heads;self.model=None;self.profile=None;self.verifier=None
        if target is not None:
            if not target["ref_ok"] or not all(pc.support(th.block(target,a,b)[1]) for a,b in ((0,40),(40,60),(60,80),(80,100))):return
        days=donors+[target] if target is not None else donors
        mass=[.5/len(donors)]*len(donors)+[.5] if target is not None else [1/len(donors)]*len(donors)
        self.model=StageModel(days,mass)
        middle=[]
        calibration=calibration_blocks(donors,target,60,80)
        if not calibration:return
        for c,y,m in calibration:
            p,b=self.raw(c);middle.append((p,b,y,m))
        self.verifier=[]
        for k in (1,2):
            blocks=[]
            for p,b,y,m in middle:
                s=p.mean(1);conf=s[:,0]*(s[:,1] if k==2 else 1-s[:,1])
                blocks.append((verifier_features(p,b),y,m,conf))
            self.verifier.append(cd.fit_balanced(blocks,k,hard=True))
        local=middle[-1:] if target is not None else middle
        w=pc.weights(np.concatenate([r[0] for r in local]),np.concatenate([r[2] for r in local]))
        final=calibration_blocks(donors,None,80,100) if target is None else [(*th.block(target,80,100),1.)]
        if not final:return
        c=np.concatenate([r[0] for r in final]);y=np.concatenate([r[1] for r in final])
        if w is None or not pc.support(y):return
        p,b=self.raw(c);v=sc.verify_scores(self.verifier,verifier_features(p,b))
        cut=pc.thresholds(pc.fuse(p,w),y)
        if cut is not None:self.profile=dict(weights=w,thresholds=cut,cal=dict(paths=p,verifier=v,base=cd.predict(b),y=y,ok=np.ones(len(y),bool)))

    def raw(self,c):
        return self.model.paths(c),cd.scores(self.base_heads,sc.tangent(c)) if len(c) else np.empty((0,3))

    def evaluate(self,z,ref,base=None,profile=True):
        ok=z["ok"];n=len(ok);c=sc.aligned_cov(z,ref)
        if base is None:
            b=np.column_stack([np.ones(n),np.zeros((n,2))])
            if len(c):b[ok]=cd.scores(self.base_heads,sc.tangent(c))
            base=cd.predict(b);base[~ok]=-1
        p=np.zeros((n,3,2));p[:,:,1]=.5;v=np.zeros((n,2))
        pr=self.profile if profile else None
        if pr is not None and len(c):
            a,b=self.raw(c);p[ok]=a;v[ok]=sc.verify_scores(self.verifier,verifier_features(a,b))
        return dict(person=z["p"],y=z["y"],base=base,ok=ok,paths=p,new_verifier=v,profile=pr)
