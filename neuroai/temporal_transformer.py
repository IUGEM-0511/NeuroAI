"""Local v1.7 causal EEG classification and calibrated adaptive abstention.

A research decoder, not a command interface. No future-window access.
"""
from dataclasses import dataclass
from threading import Lock
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .algorithm_lab import checked_scores, ba, fit_linear_transfer, choose_policy, joint_decisions

CONTEXT=4
WIDTH=48
LAYERS=2
HEADS=4
EPOCHS=10
BATCH=192
PERSONAL_WEIGHTS=(0.,.25,.5,.75,1.)
GROSS_MARGIN=float(np.log(4.))
_INIT_LOCK=Lock()


def context_indices(valid,context=CONTEXT):
    """Full timeline mask -> compressed causal row indices; -1 is padding.

    Invalid windows erase history, and callers invoke separately per recording.
    """
    v=np.asarray(valid)
    if v.ndim!=1 or v.dtype!=bool or context<1 or not v.any():
        raise ValueError("Expected nonempty valid timeline.")
    out=np.full((v.sum(),context),-1,dtype=np.int64)
    history=[];j=0
    for ok in v:
        if not ok:history=[];continue
        history=(history+[j])[-context:]
        out[j,-len(history):]=history;j+=1
    return out


def gather_context(z,indices):
    z=np.asarray(z,dtype=np.float32);ix=np.asarray(indices)
    if z.ndim!=2 or not len(z) or not np.isfinite(z).all() or ix.ndim!=2 or not np.issubdtype(ix.dtype,np.integer) or (ix<-1).any() or (ix>=len(z)).any() or (ix[:,-1]<0).any():
        raise ValueError("Invalid context coordinates.")
    return _gather(z,ix)

def _gather(z,ix):
    present=ix>=0
    x=z[np.maximum(ix,0)].copy();x[~present]=0
    return np.concatenate([x,present[...,None].astype(np.float32)],axis=-1)


class CausalTemporalTransformer(nn.Module):
    def __init__(self,features,width=WIDTH,layers=LAYERS,heads=HEADS,context=CONTEXT):
        super().__init__()
        self.context=context;self.features=features
        self.project=nn.Linear(features+1,width)
        self.position=nn.Parameter(torch.zeros(context,width))
        block=nn.TransformerEncoderLayer(width,heads,dim_feedforward=96,dropout=0.,
                                         batch_first=True,norm_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,5)
        self.register_buffer("causal_mask",torch.triu(torch.ones(context,context,dtype=torch.bool),diagonal=1))
    def sequence(self,x):
        if x.ndim!=3 or x.shape[1:]!=(self.context,self.features+1):raise ValueError("Invalid causal sequence shape.")
        z=self.project(x)+self.position
        return self.norm(self.encoder(z,mask=self.causal_mask))
    def forward(self,x):
        h=self.sequence(x)[:,-1]
        return self.head(h),h


@dataclass(frozen=True)
class TemporalEncoder:
    scaler: StandardScaler
    network: CausalTemporalTransformer
    def scaled(self,z):
        return np.clip(self.scaler.transform(z),-8,8).astype(np.float32)
    @torch.inference_mode()
    def encode(self,z,valid):
        z=np.asarray(z,dtype=np.float32)
        if z.ndim!=2 or len(z)!=np.asarray(valid).sum() or not np.isfinite(z).all():raise ValueError("Mismatch of timeline and features.")
        x=self.scaled(z);ix=context_indices(valid,self.network.context)
        ps=[];hs=[]
        for i in range(0,len(ix),BATCH):
            logits,h=self.network(torch.from_numpy(_gather(x,ix[i:i+BATCH])))
            ps.append(logits.softmax(-1).numpy());hs.append(h.numpy())
        return np.concatenate(ps),np.concatenate(hs)


def pack_source(streams):
    """Source-only full chronology; labels select loss rows, not history."""
    zs=[];ixs=[];ys=[];offset=0
    for r in streams:
        z=np.asarray(r["z"],dtype=np.float32);ok=np.asarray(r["ok"]);y=np.asarray(r["truth"])[ok]
        if len(z)!=len(y):raise ValueError("Stream mismatch.")
        take=y>=0;ix=context_indices(ok)[take]
        ixs.append(np.where(ix>=0,ix+offset,-1));ys.append(y[take]);zs.append(z)
        offset+=len(z)
    return np.concatenate(zs),np.concatenate(ixs),np.concatenate(ys)


def fit_source_transformer(streams,*,seed=170,epochs=EPOCHS):
    """Class-balanced source-only classification using past/current windows."""
    z,ix,y=pack_source(streams)
    if set(y)!=set(range(5)) or epochs<1:raise ValueError("All source classes required.")
    scaler=StandardScaler().fit(z[ix[:,-1]])
    x=np.clip(scaler.transform(z),-8,8).astype(np.float32)
    # Deterministic init across concurrent folds; no dropout in training.
    with _INIT_LOCK:
        torch.manual_seed(seed)
        net=CausalTemporalTransformer(z.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    w=torch.tensor(len(y)/(5*np.bincount(y,minlength=5)),dtype=torch.float32)
    rng=np.random.default_rng(seed);loss_fn=nn.CrossEntropyLoss(weight=w)
    net.train()
    for _ in range(epochs):
        order=rng.permutation(len(y))
        for off in range(0,len(order),BATCH):
            sel=order[off:off+BATCH]
            xx=torch.from_numpy(_gather(x,ix[sel]));yy=torch.from_numpy(y[sel].astype(np.int64))
            opt.zero_grad(set_to_none=True)
            logits,_=net(xx);loss=loss_fn(logits,yy);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    net.eval()
    # Source embeddings of exactly the supervised rows, not E or target.
    hs=[]
    with torch.inference_mode():
        for off in range(0,len(ix),BATCH):
            _,h=net(torch.from_numpy(_gather(x,ix[off:off+BATCH])))
            hs.append(h.numpy())
    # Residual spectral features: final 90 entries from five bands, 17 channels + total.
    f=np.concatenate([np.concatenate(hs),z[ix[:,-1],-90:]],axis=1)
    return TemporalEncoder(scaler,net),f,y,z[ix[:,-1]]


def encoder_features(encoder,z,valid):
    p,h=encoder.encode(z,valid)
    return p,np.concatenate([h,np.asarray(z)[:,-90:]],axis=1)


@dataclass(frozen=True)
class PersonalHeads:
    pooled: object
    local: object
    def components(self,z):
        return self.pooled.predict(z),self.local.predict(z)


def fit_personal_heads(sx,sy,tx,ty):
    """Frozen temporal backbone; 25% target pooled head plus target-only head."""
    return PersonalHeads(fit_linear_transfer(sx,sy,tx,ty),
                         fit_linear_transfer(sx,sy,tx,ty,personal=True))


def choose_personal_weight(y,pooled,local):
    pooled=checked_scores(pooled);local=checked_scores(local)
    return max(PERSONAL_WEIGHTS,key=lambda w:(ba(y,(1-w)*pooled+w*local),-w))


def shift_strata(diagnostics,upper):
    """0: within reference; 1: shifted; -1: gross shift (hard abstention).

    These numerical strata are not clinical artifact or intent detectors.
    """
    z=np.asarray(diagnostics);u=np.asarray(upper)
    if z.ndim!=2 or z.shape[1]!=4 or u.shape!=(4,) or not np.isfinite(z).all() or not np.isfinite(u).all():
        raise ValueError("Invalid shift diagnostics.")
    clean=(z<=u).all(1);gross=(z>u+GROSS_MARGIN).any(1)
    return np.where(gross,-1,np.where(clean,0,1))


def choose_adaptive_policy(y,p,a,strata,rp,ra,rs,*,minimum=10):
    """Calibrate independently on normal and shifted T/rest validation.

    Missing activity/idle/rest examples -> fail closed for the stratum.
    Gross shift always abstains. No test data or labels.
    """
    y=np.asarray(y);p=checked_scores(p);rp=checked_scores(rp)
    a=np.asarray(a);s=np.asarray(strata);ra=np.asarray(ra);rs=np.asarray(rs)
    if y.shape!=(len(p),) or a.shape!=y.shape or s.shape!=y.shape or ra.shape!=(len(rp),) or rs.shape!=ra.shape:
        raise ValueError("Policy shape mismatch.")
    out={}
    # Use v1.6 thresholds/constraints but allow an absent individual active
    # subclass only by requiring each class in stratum, conservatively.
    for k in (0,1):
        m=s==k;r=rs==k
        if min(int((m&(y==0)).sum()),int((m&(y>0)).sum()),int(r.sum()))<minimum or set(y[m])!=set(range(5)):
            out[str(k)]={"enabled":False,"confidence":1.,"activity":1.,"calibration_windows":int(m.sum()),"rest_windows":int(r.sum())}
            continue
        q=choose_policy(y[m],p[m],a[m],np.ones(m.sum(),bool),rp[r],ra[r],np.ones(r.sum(),bool))
        out[str(k)]={**q,"enabled":True,"calibration_windows":int(m.sum()),"rest_windows":int(r.sum())}
    return out


def adaptive_decisions(p,a,strata,policy):
    p=checked_scores(p);s=np.asarray(strata);a=np.asarray(a)
    if s.shape!=(len(p),) or a.shape!=s.shape or not np.isin(s,(-1,0,1)).all() or not np.isfinite(a).all() or ((a<0)|(a>1)).any():
        raise ValueError("Invalid adaptive policy inputs.")
    out=np.full(len(p),-1,dtype=int)
    for k in (0,1):
        m=s==k;q=policy[str(k)]
        if q["enabled"] and m.any():
            out[m]=joint_decisions(p[m],q["confidence"],a[m],q["activity"],np.ones(m.sum(),bool))
    return out
