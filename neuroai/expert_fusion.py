"""v2.0 independent activity/motor experts and quality-conditioned probability fusion.

Classification of cued tasks, not mind reading, commands or clinical inference.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from .temporal_transformer import context_indices, _gather, _INIT_LOCK
from .dual_stage import checked_motor
from .command_data import CHANNELS,WINDOW

EXPERTS=("geometry","fbcsp","tcn")
CONTEXT=4
EPOCHS=8
WIDTH=40
BATCH=256
WEIGHT_FLOOR=.05
REG=.03

def _check_cov(c):
    c=np.asarray(c)
    if c.ndim!=4 or c.shape[1:]!=(5,len(CHANNELS),len(CHANNELS)) or not len(c) or not np.isfinite(c).all():
        raise ValueError("Expected five-band aligned covariances.")
    return c

@dataclass(frozen=True)
class FilterBankCSP:
    filters:np.ndarray

    @classmethod
    def fit(cls,cov,y):
        """Source-only generalized eigenvectors, binary and four active OVR.
        Contrast balanced by state; two smallest/two largest per contrast.
        """
        c=_check_cov(cov);y=np.asarray(y)
        if y.shape!=(len(c),) or set(y)!=set(range(5)):raise ValueError("Need all five source states.")
        means=np.stack([c[y==k].mean(0,dtype=np.float64) for k in range(5)])
        fs=[]
        for b in range(5):
            contrasts=[(means[0,b],means[1:,b].mean(0))]
            for k in range(1,5):
                contrasts.append((means[k,b],means[[j for j in range(1,5) if j!=k],b].mean(0)))
            filters=[]
            for a,z in contrasts:
                # positive-definite shrinkage; no E data in supervised filters
                a=(a+a.T)*.5;z=(z+z.T)*.5
                eye=np.eye(len(CHANNELS))*1e-5
                _,v=eigh(a+eye,a+z+2*eye)
                filters.append(v[:,[0,1,-2,-1]])
            fs.append(np.concatenate(filters,axis=1))
        return cls(np.stack(fs).astype(np.float32))

    def transform(self,cov):
        c=_check_cov(cov)
        x=np.einsum("bci,nbcd,bdi->nbi",self.filters,c,self.filters,optimize=True)
        # Trace normalization; common scale cannot alone dominate filters.
        x/=np.maximum(np.trace(c,axis1=-2,axis2=-1)[...,None],1e-10)
        return np.log(np.maximum(x,1e-10)).reshape(len(c),-1).astype(np.float32)

def causal_summary(x,valid):
    x=np.asarray(x,dtype=np.float32);ok=np.asarray(valid)
    if x.ndim!=2 or ok.dtype!=bool or ok.ndim!=1 or ok.sum()!=len(x) or not np.isfinite(x).all():raise ValueError("Invalid temporal stream.")
    ix=context_indices(ok,CONTEXT);present=ix>=0
    mean=(x[np.maximum(ix,0)]*present[...,None]).sum(1)/present.sum(1,keepdims=True)
    return np.concatenate((x,mean),axis=1).astype(np.float32)

def tcn_input(z,spectral,ref):
    z=np.asarray(z);s=np.asarray(spectral);c=len(CHANNELS);i,j=np.triu_indices(c);d=len(i)
    if z.ndim!=2 or z.shape[1]!=5*d+90 or s.shape!=(len(z),90) or not np.isfinite(z).all() or not np.isfinite(s).all():
        raise ValueError("Invalid TCN descriptors.")
    diag=z[:,:5*d].reshape(len(z),5,d)[:,:,i==j].reshape(len(z),-1)
    return np.column_stack((diag,z[:,-90:],np.clip((s-ref.center)/ref.scale,-8,8))).astype(np.float32)

class CausalTCN(nn.Module):
    """Two causal convolutions over four completed descriptor windows."""
    def __init__(self,n,width=WIDTH):
        super().__init__();self.features=n
        self.project=nn.Linear(n+1,width)
        self.c1=nn.Conv1d(width,width,3)
        self.c2=nn.Conv1d(width,width,2,dilation=1)
        self.norm=nn.LayerNorm(width)
        self.activity=nn.Linear(width,2);self.motor=nn.Linear(width,4)
    def sequence(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.features+1:raise ValueError("Invalid TCN shape.")
        h=self.project(x).transpose(1,2)
        h=h+F.gelu(self.c1(F.pad(h,(2,0))))
        h=h+F.gelu(self.c2(F.pad(h,(1,0))))
        return self.norm(h.transpose(1,2))
    def forward(self,x):
        h=self.sequence(x)[:,-1];return self.activity(h),self.motor(h),h

@dataclass(frozen=True)
class TCNEncoder:
    scaler:StandardScaler
    network:CausalTCN
    @torch.inference_mode()
    def transform(self,x,valid):
        x=np.asarray(x,dtype=np.float32);ok=np.asarray(valid)
        if x.ndim!=2 or ok.dtype!=bool or ok.ndim!=1 or ok.sum()!=len(x) or not np.isfinite(x).all():raise ValueError("Invalid TCN timeline.")
        z=np.clip(self.scaler.transform(x),-8,8).astype(np.float32);ix=context_indices(ok,CONTEXT)
        h=[]
        for i in range(0,len(ix),BATCH):
            _,_,v=self.network(torch.from_numpy(_gather(z,ix[i:i+BATCH])));h.append(v.numpy())
        return np.column_stack((np.concatenate(h),x[:,-90:]))

def fit_tcn(streams,*,seed=200,epochs=EPOCHS):
    """Source-only jointly trained activity and active-only motor losses.
    Hidden encoder frozen for separate personal linear heads. Invalid gaps reset.
    """
    xs=[];ixs=[];ys=[];off=0
    for r in streams:
        x=np.asarray(r["tx"],dtype=np.float32);ok=r["ok"];y=r["truth"][ok]
        ix=context_indices(ok,CONTEXT);take=y>=0
        xs.append(x);ixs.append(np.where(ix[take]>=0,ix[take]+off,-1));ys.append(y[take]);off+=len(x)
    x=np.concatenate(xs);ix=np.concatenate(ixs);y=np.concatenate(ys)
    if set(y)!=set(range(5)) or epochs<1:raise ValueError("Need all source states and positive epochs.")
    sc=StandardScaler().fit(x[ix[:,-1]]);z=np.clip(sc.transform(x),-8,8).astype(np.float32)
    with _INIT_LOCK:
        torch.manual_seed(seed);net=CausalTCN(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    aw=torch.tensor(len(y)/(2*np.bincount((y>0).astype(int),minlength=2)),dtype=torch.float32)
    ay=y[y>0]-1;mw=torch.tensor(len(ay)/(4*np.bincount(ay,minlength=4)),dtype=torch.float32)
    rng=np.random.default_rng(seed);net.train()
    for _ in range(epochs):
        order=rng.permutation(len(y))
        for i in range(0,len(y),BATCH):
            sel=order[i:i+BATCH];a,m,_=net(torch.from_numpy(_gather(z,ix[sel])));yy=torch.from_numpy(y[sel].astype(np.int64))
            active=yy>0;loss=F.cross_entropy(a,active.long(),weight=aw)
            if active.any():loss=loss+F.cross_entropy(m[active],yy[active]-1,weight=mw)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    net.eval()
    enc=TCNEncoder(sc,net);hs=[]
    with torch.inference_mode():
        for i in range(0,len(y),BATCH):
            _,_,h=net(torch.from_numpy(_gather(z,ix[i:i+BATCH])));hs.append(h.numpy())
    return enc,np.column_stack((np.concatenate(hs),x[ix[:,-1],-90:])),y

def _probs(a,q,severity):
    a=np.asarray(a,dtype=float);q=np.asarray(q,dtype=float);s=np.asarray(severity,dtype=float)
    if a.ndim!=2 or a.shape[1]!=3 or q.shape!=(len(a),3,4) or s.shape!=(len(a),) or not len(a) or not np.isfinite(a).all() or not np.isfinite(q).all() or not np.isfinite(s).all() or ((a<0)|(a>1)).any() or (q<0).any() or not np.allclose(q.sum(2),1,atol=1e-5) or ((s<0)|(s>1)).any():
        raise ValueError("Invalid expert probabilities or quality.")
    return a,q,s

@dataclass(frozen=True)
class QualityWeights:
    activity:np.ndarray # 2 x 3 weights: low and high reference-deviation endpoints
    motor:np.ndarray
    dynamic:bool

    def fuse(self,a,q,severity):
        a,q,s=_probs(a,q,severity)
        for w in (self.activity,self.motor):
            if np.asarray(w).shape!=(2,3) or not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(1),1):
                raise ValueError("Invalid mixture weights.")
        # Per-window interpolation, no test population re-estimation.
        u=s[:,None]
        aw=(1-u)*self.activity[0]+u*self.activity[1]
        mw=(1-u)*self.motor[0]+u*self.motor[1]
        return (a*aw).sum(1),(q*mw[...,None]).sum(1),aw,mw

def equal_weights():
    w=np.full((2,3),1/3);return QualityWeights(w,w.copy(),False)

def _weights(y,g,*,motor=False):
    """Equal task condition and class weights; external rest 10% for activity."""
    y=np.asarray(y);g=np.asarray(g);w=np.zeros(len(y),float)
    groups=sorted(set(g[g<3]));task_total=1. if motor else .9
    if not groups:raise ValueError("Need task calibration groups.")
    for k in groups:
        m=g==k;classes=np.arange(1,5) if motor else np.arange(2)
        lab=y if motor else (y>0).astype(int)
        for c in classes:
            ix=m&(lab==c)
            if not ix.any():raise ValueError("Missing task calibration class.")
            w[ix]=task_total/len(groups)/len(classes)/ix.sum()
    if not motor:
        for k in (3,4):
            ix=g==k
            if not ix.any():raise ValueError("Missing rest calibration group.")
            w[ix]=.05/ix.sum()
    return w/w.sum()

def _optimize(p,s,w,*,dynamic,anchor):
    """Convex regularized Brier/log-loss mixture, simplex floor, nested static.
    p contains expert probability of observed class, not test labels.
    """
    p=np.asarray(p);s=np.asarray(s);w=np.asarray(w)
    if p.shape!=(len(w),3) or s.shape!=w.shape:raise ValueError("Invalid calibration arrays.")
    n=2 if dynamic else 1
    initial=np.tile(anchor,(n,1))
    def loss(flat):
        v=flat.reshape(n,3);wm=v[0] if n==1 else (1-s[:,None])*v[0]+s[:,None]*v[1]
        pr=(p*wm).sum(1)
        cost=-np.dot(w,np.log(np.clip(pr,1e-8,1)))+REG*np.mean(np.sum((v-anchor)**2,axis=1))
        if n==2:cost+=REG*np.sum((v[0]-v[1])**2)
        return cost
    cons={"type":"eq","fun":lambda x:x.reshape(n,3).sum(1)-1}
    result=minimize(loss,initial.ravel(),method="SLSQP",bounds=[(WEIGHT_FLOOR,1-2*WEIGHT_FLOOR)]*(n*3),constraints=cons,options={"maxiter":100,"ftol":1e-10})
    v=result.x.reshape(n,3)
    if not result.success or not np.isfinite(v).all() or (v<WEIGHT_FLOOR-1e-7).any() or not np.allclose(v.sum(1),1,atol=1e-6):v=initial
    return np.repeat(v,2,axis=0) if n==1 else v

def fit_quality_weights(a,q,severity,y,group,*,dynamic):
    """Train mixture only on held-trial T predictions and distinct rest validation.
    Motor uses only labeled task-active windows. Low/high support checked per
    stage; sparse endpoint data falls back to global weights.
    """
    a,q,s=_probs(a,q,severity);y=np.asarray(y);g=np.asarray(group)
    if y.shape!=(len(a),) or g.shape!=y.shape or not np.isin(g,(0,1,2,3,4)).all() or not np.isin(y,(-1,0,1,2,3,4)).all() or not np.array_equal(g>=3,y==-1):
        raise ValueError("Invalid OOF labels/groups.")
    w=_weights(y,g);p=np.where((y>0)[:,None],a,1-a)
    active=y>0;ma=q[active];sy=y[active];mg=g[active];ms=s[active]
    mp=ma[np.arange(len(sy)),:,sy-1];mw=_weights(sy,mg,motor=True)
    eq=np.full(3,1/3)
    af=_optimize(p,s,w,dynamic=False,anchor=eq);mf=_optimize(mp,ms,mw,dynamic=False,anchor=eq)
    if not dynamic:return QualityWeights(af,mf,False)
    # Support is counts, not risk guarantee; raw shifted acceptance separately guarded.
    support_a=all(((g<3)&(y==0)&b).sum()>=20 and ((y>0)&b).sum()>=20 and ((g>=3)&b).sum()>=20 for b in (s<.5,s>=.5))
    support_m=all(all(((sy==k)&b).sum()>=10 for k in range(1,5)) for b in (ms<.5,ms>=.5))
    ad=_optimize(p,s,w,dynamic=True,anchor=af[0]) if support_a else af
    md=_optimize(mp,ms,mw,dynamic=True,anchor=mf[0]) if support_m else mf
    return QualityWeights(ad,md,bool(support_a or support_m))

def eog_contamination(recorded,n,rng):
    """Stress injection from measured separate EOG block, not observed EEG artifact.
    Repeat a randomly rolled block, scale each channel to unit RMS and mix
    smoothly decaying frontal weights. No task labels used. 15 uV RMS at the
    strongest channel before additional mixing; exact amplitude varies.
    """
    z=np.asarray(recorded,dtype=float)
    if z.ndim!=2 or z.shape[1]!=3 or len(z)<WINDOW or n<WINDOW or not np.isfinite(z).all():raise ValueError("Need a finite recorded EOG block.")
    z=z-np.median(z,axis=0);z/=np.maximum(np.sqrt(np.mean(z*z,axis=0)),1e-6);z=np.clip(z,-5,5)
    j=int(rng.integers(len(z)));z=z[(j+np.arange(n))%len(z)]
    c=len(CHANNELS);pos=np.arange(c)
    w=np.column_stack((np.exp(-pos/5),np.exp(-pos/7)*np.cos(pos*np.pi/5),np.exp(-pos/9)*np.sin(pos*np.pi/5)))
    return 15/np.sqrt(3)*(z@w.T)
