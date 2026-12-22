"""Difficulty-aware early/late covariance features for offline MI.

Pilot heads use trials 0-39, then score the disjoint training block 40-59.
Only those difficult *known training* examples receive increased mass and
within-class, within-person feature-space interpolation. No fabricated EEG,
target labels or label-dependent evaluation features.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from . import cross_day as cd
from . import spatial_conflict as sc
from . import personal_calibration as pc

def block(day,lo,hi):
    use=day["ok"]&(day["trial"]>=lo)&(day["trial"]<hi)
    return sc.aligned_cov(day,day["ref"],use),day["y"][use]

def filter_bank(blocks):
    return sc.filters(sum(m*sc.class_means(c,y) for c,y,m in blocks))

def window_features(c,w):
    z=sc.normalized(c)
    if not len(c):return np.empty((0,2,32+180+4+8))
    v=np.einsum("tbik,nwbij,tbjk->nwtbk",w,z,w,optimize=True)
    csp=np.log(np.maximum(v,1e-12)).reshape(len(z),2,-1)
    eye=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N))
    tangent=cd.features(c.reshape(-1,*c.shape[2:]),eye).reshape(len(c),2,-1)
    d=np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12)
    bp=np.log(d.sum(-1)/np.maximum(d.sum((-1,-2),keepdims=False)[...,None],1e-12))
    # Contralateral-coordinate contrasts after spatial reference alignment.
    contrast=np.stack([np.log(d[...,cd.CHANNELS.index(l)])-np.log(d[...,cd.CHANNELS.index(r)])
                      for l,r in (("C3","C4"),("CP3","CP4"))],axis=-1).reshape(len(c),2,-1)
    return np.concatenate([csp,tangent,bp,contrast],axis=-1)

def descriptors(c,w,temporal):
    f=window_features(c,w);mean=f.mean(1)
    if not temporal:return mean
    delta=f[:,1]-f[:,0]
    return np.column_stack([mean,delta,np.abs(delta)])

def difficulty(y,s):
    if s.shape!=(len(y),2) or not np.isfinite(s).all() or ((s<0)|(s>1)).any():raise ValueError("Bad pilot scores")
    if not np.isin(y,[0,1,2]).all():raise ValueError("Bad labels")
    # Penalize missed weak imagery, false movement on fixation, and wrong side.
    return np.column_stack([np.where(y==0,s[:,0],1-s[:,0]),
                            np.where(y==1,s[:,1],np.where(y==2,1-s[:,1],0.))])

def stage_groups(stage):
    if stage==0:return ((0,.5,0),(1,.25,1),(2,.25,1))
    if stage==1:return ((1,.5,0),(2,.5,1))
    raise ValueError("Bad stage")

def class_mix(x,d,eligible):
    """Deterministic hard anchors, same-class nearest other training example.

    Caller already subsets by subject and class. Only the disjoint late
    training block can be an anchor. Synthetic points are feature vectors.
    """
    if x.ndim!=2 or d.shape!=(len(x),) or eligible.shape!=(len(x),):raise ValueError("Bad mix inputs")
    a=np.flatnonzero(eligible&(d>=.50))
    if len(x)<2 or not len(a):return np.empty((0,x.shape[1])),np.empty(0,int)
    # Stable ranking; at most half of eligible late samples, at least one.
    order=a[np.argsort(-d[a],kind="stable")];order=order[:max(1,(len(a)+1)//2)]
    scale=np.maximum(x.std(0),1e-8);f=(x-x.mean(0))/scale
    out=[]
    for i in order:
        dist=((f-f[i])**2).sum(1);dist[i]=np.inf;j=int(np.argmin(dist))
        out.append(.75*x[i]+.25*x[j])
    return np.stack(out),order

def stage_training(blocks,stage,hard=False,mix=False):
    xx=[];yy=[];weights=[]
    for x,y,m,d,eligible in blocks:
        if x.ndim!=2 or len(x)!=len(y) or d.shape!=(len(x),2) or eligible.shape!=(len(y),) or m<=0 or not np.isfinite(x).all() or not np.isfinite(d).all():raise ValueError("Invalid stage block")
        for k,mass,target in stage_groups(stage):
            use=y==k
            if not use.any():raise ValueError("Missing training class")
            xk=x[use];dk=d[use,stage];e=eligible[use]
            wk=1+2*np.where(e,dk,0.)**2 if hard else np.ones(use.sum())
            if mix:
                syn,idx=class_mix(xk,dk,e)
                xk=np.concatenate([xk,syn]);wk=np.concatenate([wk,.35*wk[idx]])
            xx.append(xk);yy.append(np.full(len(xk),target));weights.append(wk/wk.sum()*m*mass)
    X=np.concatenate(xx);Y=np.concatenate(yy);W=np.concatenate(weights)
    return X,Y,W

def fit_two(blocks,hard=False,mix=False):
    heads=[]
    for stage in (0,1):
        x,y,w=stage_training(blocks,stage,hard,mix)
        w=w*sum(len(y) if stage==0 else int((y>0).sum()) for _,y,_,_,_ in blocks)/w.sum()
        heads.append(make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=1000,random_state=0)).fit(x,y,logisticregression__sample_weight=w))
    return heads

def stage_blocks(days,lo,hi,masses):
    return [(*block(z,lo,hi),m) for z,m in zip(days,masses)]

class TemporalModel:
    """Matched uniform/temporal/hard/mix ablations, same training identities."""
    def __init__(self,days,masses):
        if len(days)!=len(masses) or not np.isclose(sum(masses),1):raise ValueError("Invalid training mass")
        early=stage_blocks(days,0,40,masses);late=stage_blocks(days,40,60,masses)
        if not all(pc.support(y) for _,y,_ in early+late):raise ValueError("Insufficient chronological training support")
        self.early_filters=filter_bank(early)
        pilots=[]
        for c,y,m in early:
            x=descriptors(c,self.early_filters,False)
            pilots.append((x,y,m,np.zeros((len(y),2)),np.zeros(len(y),bool)))
        pilot=fit_two(pilots)
        all_blocks=[];self.training_hard=[0,0];self.eligible_count=0
        for (c,y,m),(l,ly,_) in zip(early,late):
            d=difficulty(ly,sc.scores(pilot,descriptors(l,self.early_filters,False)))
            self.training_hard=[a+int((d[:,i]>=.50).sum()) for i,a in enumerate(self.training_hard)]
            e=np.r_[np.zeros(len(y),bool),np.ones(len(ly),bool)]
            self.eligible_count+=len(ly)
            all_blocks.append((np.concatenate([c,l]),np.r_[y,ly],m,np.concatenate([np.zeros((len(y),2)),d]),e))
        self.filters=filter_bank([(c,y,m) for c,y,m,_,_ in all_blocks])
        self.heads={}
        for name,temporal,hard,mix in (("mean",False,False,False),("temporal",True,False,False),
            ("hard",True,True,False),("mix",True,True,True)):
            blocks=[(descriptors(c,self.filters,temporal),y,m,d,e) for c,y,m,d,e in all_blocks]
            self.heads[name]=fit_two(blocks,hard,mix)

    def scores(self,c):
        mean=descriptors(c,self.filters,False);temp=descriptors(c,self.filters,True)
        return {k:sc.scores(h,mean if k=="mean" else temp) for k,h in self.heads.items()}

def paths(scores):
    # Distinct score transformations, not independent sensors.
    return np.stack([scores[k] for k in ("mean","temporal","mix")],axis=1)

def verifier_features(s,b):
    p=paths(s);a,t,m=np.moveaxis(p,1,0)
    return np.column_stack([sc.evidence_features(a,t,b),m,np.abs(m-a),np.abs(m-t),s["hard"]])
