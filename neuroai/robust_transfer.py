"""Trial-grouped model selection, compact band-token Transformer and abstention.

Experimental state classification only. Confidence is not a safety guarantee.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from .sample_efficient import fit_weighted,aligned_vectors,descriptors_for
from .transfer_model import Alignment,fit_alignment,align
from .command_model import fit_hierarchy,predict_hierarchy,sub
from .signal_guard import SignalShiftGuard

EPOCHS=8
CANDIDATES=("classic50","adaptive25","adaptive50","adaptive75",
            "raw10","raw25","transformer","transformer_mix","raw_mix","triple")
THRESHOLDS=(.2,.3,.4,.5,.6,.7,.8,.9)
MIN_OOF_COVERAGE=.60


def trial_split(y,trial):
    """Two deterministic group-disjoint folds, stratified by active trial state."""
    y=np.asarray(y);trial=np.asarray(trial)
    if y.ndim!=1 or trial.shape!=y.shape or not np.isin(y,np.arange(5)).all() or (trial<0).any():
        raise ValueError("Invalid labeled trial data.")
    by={k:[] for k in range(5)}
    for tid in np.unique(trial):
        active=np.unique(y[(trial==tid)&(y>0)])
        if len(active)>1:raise ValueError("Multiple imagery states in trial.")
        by[int(active[0]) if len(active) else 0].append(tid)
    sides=[[],[]]
    for ids in by.values():
        for i,tid in enumerate(ids):sides[i%2].append(tid)
    masks=tuple(np.isin(trial,ids) for ids in sides)
    if any(set(y[m])!=set(range(5)) for m in masks):raise ValueError("Need every state in each trial fold.")
    return masks


def checked_scores(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or not len(p) or p.shape[1]!=5 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.,atol=1e-5):
        raise ValueError("Expected finite normalized five-state scores.")
    return p


def balanced_nll(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or set(y)!=set(range(5)):raise ValueError("All classes needed.")
    cost=-np.log(np.clip(p[np.arange(len(y)),y.astype(int)],1e-9,1))
    return float(np.mean([cost[y==k].mean() for k in range(5)]))


def balanced_acc(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or set(y)!=set(range(5)):raise ValueError("All classes needed.")
    pred=p.argmax(1)
    return float(np.mean([(pred[y==k]==k).mean() for k in range(5)]))


def adaptive_weights(y,source_scores):
    """Calibration labels only; shrink performance-weighted source experts toward equal weights."""
    p=np.asarray(source_scores)
    if p.ndim!=3 or len(p)<2:raise ValueError("Need source experts.")
    loss=np.array([balanced_nll(y,q) for q in p])
    return .5/len(p)+.5*softmax(-loss/.5)


def combine(source_scores,local,raw10,raw25,transformer,weights):
    p=np.asarray(source_scores)
    if p.ndim!=3 or len(weights)!=len(p) or not np.isclose(np.sum(weights),1) or (np.asarray(weights)<0).any():
        raise ValueError("Invalid source weights.")
    equal=p.mean(0);adapt=np.tensordot(weights,p,axes=(0,0))
    classic=.5*(equal+local);a50=.5*(adapt+local)
    candidates=(classic,.75*adapt+.25*local,a50,.25*adapt+.75*local,
                raw10,raw25,transformer,.7*a50+.3*transformer,
                .5*a50+.5*raw10,.5*a50+.25*raw10+.25*transformer)
    return {k:checked_scores(v) for k,v in zip(CANDIDATES,candidates)}


def choose_model(y,oof):
    if set(oof)!=set(CANDIDATES):raise ValueError("Incomplete out-of-fold candidates.")
    # Primary class-balanced accuracy; balanced log-loss deterministic tie break.
    return max(CANDIDATES,key=lambda k:(balanced_acc(y,oof[k]),-balanced_nll(y,oof[k])))


def temperature_scale(p,t):
    p=checked_scores(p)
    if not np.isfinite(t) or t<=0:raise ValueError("Invalid temperature.")
    return softmax(np.log(np.clip(p,1e-9,1))/t,axis=1)


def fit_temperature(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or not np.isin(y,np.arange(5)).all():raise ValueError("Invalid calibration labels.")
    def loss(t):
        q=temperature_scale(p,t)
        return -np.log(np.clip(q[np.arange(len(y)),y.astype(int)],1e-9,1)).mean()
    r=minimize_scalar(loss,bounds=(.5,5.),method="bounded")
    return float(r.x)


def choose_threshold(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or not np.isin(y,np.arange(5)).all():raise ValueError("Invalid calibration labels.")
    pred=p.argmax(1);confidence=p.max(1)
    eligible=[]
    for t in THRESHOLDS:
        ok=confidence>=t
        if ok.mean()>=MIN_OOF_COVERAGE:
            eligible.append((float((pred[ok]==y[ok]).mean()),float(ok.mean()),t))
    return max(eligible)[2] if eligible else .2


def selective(p,threshold):
    p=checked_scores(p)
    if not 0<=threshold<=1:raise ValueError("Invalid threshold.")
    pred=p.argmax(1);accepted=p.max(1)>=threshold
    return np.where(accepted,pred,-1),accepted


def selective_metrics(y,p,threshold):
    y=np.asarray(y);p=checked_scores(p)
    if y.shape!=(len(p),) or not np.isin(y,np.arange(5)).all():raise ValueError("Invalid evaluation labels.")
    pred,ok=selective(p,threshold)
    correct=(pred==y)&ok
    per_class=[];class_cov=[]
    for k in range(5):
        m=y==k;count=(m&ok).sum()
        class_cov.append(float(count/m.sum()) if m.any() else None)
        per_class.append(float((correct&m).sum()/count) if count else None)
    return {"n":len(y),"accepted":int(ok.sum()),"coverage":float(ok.mean()),
            "accepted_accuracy":float(correct.sum()/ok.sum()) if ok.any() else None,
            "correct_fraction_all":float(correct.mean()),
            "accepted_macro_class_accuracy":float(np.mean(per_class)) if all(v is not None for v in per_class) else None,
            "class_coverage":class_cov}


def calibration_metrics(y,p):
    p=checked_scores(p);y=np.asarray(y)
    if y.shape!=(len(p),) or not np.isin(y,np.arange(5)).all():raise ValueError("Invalid calibration labels.")
    conf=p.max(1);correct=p.argmax(1)==y
    ece=0.
    for i in range(10):
        m=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1.0000001))
        if m.any():ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    return {"ece_10_bins":float(ece),"brier":float(np.mean(np.sum((p-np.eye(5)[y.astype(int)])**2,axis=1))),
            "nll":float(-np.log(np.clip(p[np.arange(len(y)),y.astype(int)],1e-9,1)).mean())}


class BandTransformer(nn.Module):
    """Five frequency-band tokens, single self-attention block and learned band positions."""
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(171,32)
        self.position=nn.Parameter(torch.zeros(1,5,32))
        self.attention=nn.MultiheadAttention(32,4,batch_first=True,dropout=.1)
        self.norm1=nn.LayerNorm(32);self.norm2=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32))
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(160,5))
    def forward(self,x):
        cov=x[:,:765].reshape(-1,5,153)
        power=x[:,765:].reshape(-1,5,18)
        z=self.project(torch.cat((cov,power),dim=-1))+self.position
        a=self.attention(z,z,z,need_weights=False)[0]
        z=self.norm1(z+a);z=self.norm2(z+self.ff(z))
        return self.head(z.flatten(1))


@dataclass(frozen=True)
class SourceTransformer:
    scaler: StandardScaler
    net: BandTransformer

    @torch.inference_mode()
    def predict(self,x):
        x=np.asarray(x)
        if x.ndim!=2 or x.shape[1]!=855 or not len(x) or not np.isfinite(x).all():raise ValueError("Invalid descriptor vectors.")
        z=np.clip(self.scaler.transform(x),-8,8).astype(np.float32)
        self.net.eval()
        return np.concatenate([self.net(torch.from_numpy(z[i:i+512])).softmax(1).numpy() for i in range(0,len(z),512)])


def fit_transformer(x,y,epochs=EPOCHS,seed=157):
    x=np.asarray(x);y=np.asarray(y)
    if x.ndim!=2 or x.shape[1]!=855 or y.shape!=(len(x),) or set(y)!=set(range(5)) or not np.isfinite(x).all() or epochs<1:
        raise ValueError("Invalid source training data.")
    scale=StandardScaler().fit(x)
    z=torch.from_numpy(np.clip(scale.transform(x),-8,8).astype(np.float32));t=torch.from_numpy(y.astype(np.int64))
    torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed);net=BandTransformer()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.002)
    weights=torch.tensor(len(y)/(5*np.bincount(y.astype(int),minlength=5)),dtype=torch.float32)
    net.train()
    for _ in range(epochs):
        order=torch.randperm(len(z),generator=gen)
        for off in range(0,len(z),256):
            idx=order[off:off+256];opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(z[idx]),t[idx],weight=weights);loss.backward();opt.step()
    return SourceTransformer(scale,net.eval())


def _prob(f,m):return predict_hierarchy(f,m)[0]


@dataclass(frozen=True)
class AdaptiveModel:
    experts: tuple
    personal: dict
    raw10: object
    raw25: object
    transformer: SourceTransformer
    weights: np.ndarray
    selected: str
    temperature: float
    threshold: float

    def all_scores(self,f,z):
        ss=np.stack([_prob(f,m) for m in self.experts])
        return combine(ss,_prob(f,self.personal),self.raw10.predict(z),self.raw25.predict(z),
                       self.transformer.predict(z),self.weights)

    def predict(self,f,z):
        p=temperature_scale(self.all_scores(f,z)[self.selected],self.temperature)
        labels,ok=selective(p,self.threshold)
        return p,labels,ok


def fit_adaptive(experts,sx,sy,tf,tz,ty,trials,transformer=None):
    """Two trial-grouped calibration OOF passes; fit full first-run only after selection."""
    ty=np.asarray(ty);masks=trial_split(ty,trials)
    transformer=fit_transformer(sx,sy) if transformer is None else transformer
    ss=np.stack([_prob(tf,m) for m in experts]);tp=transformer.predict(tz)
    oof={k:np.empty((len(ty),5)) for k in CANDIDATES}
    for val in masks:
        train=~val
        w=adaptive_weights(ty[train],ss[:,train])
        local=fit_hierarchy(sub(tf,train),ty[train])
        a=fit_weighted(sx,sy,tz[train],ty[train],target_weight=.10)
        b=fit_weighted(sx,sy,tz[train],ty[train],target_weight=.25)
        pred=combine(ss[:,val],_prob(sub(tf,val),local),a.predict(tz[val]),b.predict(tz[val]),tp[val],w)
        for k,p in pred.items():oof[k][val]=p
    chosen=choose_model(ty,oof)
    temp=fit_temperature(ty,oof[chosen]);threshold=choose_threshold(ty,temperature_scale(oof[chosen],temp))
    model=AdaptiveModel(tuple(experts),fit_hierarchy(tf,ty),
                        fit_weighted(sx,sy,tz,ty,target_weight=.10),
                        fit_weighted(sx,sy,tz,ty,target_weight=.25),transformer,
                        adaptive_weights(ty,ss),chosen,temp,threshold)
    return model


@dataclass(frozen=True)
class RobustTransferClassifier:
    """Local classification/rejection API, no virtual commands or physical actions."""
    model: AdaptiveModel
    reference: Alignment
    signal_guard: SignalShiftGuard

    @classmethod
    def fit(cls,source_recordings,target_reference,target_labeled,target_labels,target_trial_ids,*,consent=False):
        if consent is not True:raise ValueError("Explicit EEG processing authority required.")
        rows=list(source_recordings)
        if len(rows)<2:raise ValueError("At least two distinct source participants required.")
        xs=[];ys=[];experts=[]
        for windows,labels,reference in rows:
            f=descriptors_for(windows);r=fit_alignment(descriptors_for(reference));y=np.asarray(labels)
            if y.shape!=(len(f[0]),) or set(y)!=set(range(5)):raise ValueError("Invalid source labels.")
            af=align(f,r);xs.append(aligned_vectors(f,r));ys.append(y);experts.append(fit_hierarchy(af,y))
        ref=fit_alignment(descriptors_for(target_reference));f=descriptors_for(target_labeled)
        return cls(fit_adaptive(experts,np.concatenate(xs),np.concatenate(ys),align(f,ref),
                                aligned_vectors(f,ref),target_labels,target_trial_ids),ref,
                   SignalShiftGuard.fit(target_reference))

    def predict(self,windows):
        f=descriptors_for(windows)
        p,labels,ok=self.model.predict(align(f,self.reference),aligned_vectors(f,self.reference))
        ok=ok&self.signal_guard.accept(windows)
        return p,np.where(ok,labels,-1),ok
