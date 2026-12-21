"""Sample-efficient EEG transfer: masked descriptor pretraining and weighted adaptation."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from .command_data import CHANNELS,WINDOW,quality
from .command_model import concat,describe,geometric_features,matpow
from .transfer_model import Alignment,fit_alignment,align

MASK_RATE=.30
SSL_EPOCHS=5
TARGET_WEIGHT=.25
FUSION_WEIGHT=.5
BUDGETS=(0,2,4,"full")


def valid_budget(y,trial,k,classes):
    """Earliest k eligible whole trials per active class. Include only their idle/active windows.

    Five-state task labels 1..4 require both idle=0 and the active label in a trial.
    No test data or evaluation labels are accepted by the caller.
    """
    y=np.asarray(y);trial=np.asarray(trial)
    if y.ndim!=1 or trial.shape!=y.shape or not np.isin(y,np.arange(classes)).all():
        raise ValueError("Invalid labeled calibration windows.")
    if not isinstance(k,int) or k<1 or classes!=5:raise ValueError("Expected positive five-state trial budget.")
    chosen=[]
    for state in range(1,classes):
        ids=[i for i in np.unique(trial[y==state]) if i>=0 and
             set(y[trial==i])=={0,state}]
        if len(ids)<k:raise ValueError("Not enough eligible complete trials for requested budget.")
        chosen.extend(ids[:k])
    return np.isin(trial,chosen)


def aligned_vectors(f,ref):
    a=align(f,ref)
    return geometric_features(a,np.eye(a[0].shape[-1])).astype(np.float32)


def generic_reference(f):
    """Independent generic descriptor alignment for the 3-channel binary benchmark."""
    cov,p=f
    return (matpow(cov.mean(0),-.5),p.mean(0),np.maximum(p.std(0),.1))


def generic_vectors(f,ref):
    c,p=f;w,mean,scale=ref
    a=((w@c@w).astype(np.float32),np.clip((p-mean)/scale,-8,8))
    return geometric_features(a,np.eye(c.shape[-1])).astype(np.float32)


def descriptors_for(windows):
    x=np.asarray(windows)
    if x.ndim!=3 or x.shape[1:]!=(len(CHANNELS),WINDOW) or not len(x) or not quality(x).all():
        raise ValueError("Expected quality-valid 17-channel 375-sample windows in microvolts.")
    return concat([describe(x[i:i+128]) for i in range(0,len(x),128)])


class DescriptorAutoencoder(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,48))
        self.decoder=nn.Sequential(nn.Linear(48,128),nn.GELU(),nn.Linear(128,n))
    def forward(self,x):
        z=self.encoder(x)
        return self.decoder(z)


@dataclass(frozen=True)
class MaskedEncoder:
    scaler: StandardScaler
    network: DescriptorAutoencoder

    @torch.inference_mode()
    def features(self,z):
        z=np.asarray(z)
        if z.ndim!=2 or z.shape[1]!=self.scaler.n_features_in_ or not len(z) or not np.isfinite(z).all():
            raise ValueError("Invalid descriptor vectors.")
        a=np.clip(self.scaler.transform(z),-8,8).astype(np.float32)
        self.network.eval()
        h=np.concatenate([self.network.encoder(torch.from_numpy(a[i:i+512])).numpy()
                          for i in range(0,len(a),512)])
        return np.concatenate((a,h),axis=1)


def fit_masked_encoder(z,*,epochs=SSL_EPOCHS,seed=143):
    """Reconstruct hidden source descriptor entries; labels not used or accepted."""
    z=np.asarray(z)
    if z.ndim!=2 or len(z)<30 or not np.isfinite(z).all() or epochs<1:
        raise ValueError("Expected finite unlabeled source descriptors.")
    scaler=StandardScaler().fit(z)
    a=torch.from_numpy(np.clip(scaler.transform(z),-8,8).astype(np.float32))
    torch.manual_seed(seed);net=DescriptorAutoencoder(z.shape[1])
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        order=torch.randperm(len(a),generator=gen)
        for off in range(0,len(a),256):
            truth=a[order[off:off+256]]
            mask=torch.rand(truth.shape,generator=gen)<MASK_RATE
            observed=truth.masked_fill(mask,0.)
            optimizer.zero_grad(set_to_none=True)
            error=(net(observed)-truth).square()
            loss=(error*mask).sum()/mask.sum().clamp_min(1)
            loss.backward();optimizer.step()
    return MaskedEncoder(scaler,net.eval())


def balanced_weights(y,classes,total):
    y=np.asarray(y)
    if set(y)!=set(range(classes)):raise ValueError("Every class must occur.")
    counts=np.bincount(y.astype(int),minlength=classes)
    return total/(classes*counts[y.astype(int)])


@dataclass(frozen=True)
class WeightedClassifier:
    scaler: StandardScaler
    classifier: LogisticRegression
    classes: int
    def predict(self,z):
        z=np.asarray(z)
        if z.ndim!=2 or z.shape[1]!=self.scaler.n_features_in_ or not len(z) or not np.isfinite(z).all():
            raise ValueError("Invalid prediction vectors.")
        return self.classifier.predict_proba(self.scaler.transform(z))


def fit_weighted(source,sy,target=None,ty=None,*,classes=5,target_weight=TARGET_WEIGHT):
    """Source-only scaling; equal per-class weight within each domain; target receives fixed 25%."""
    source=np.asarray(source);sy=np.asarray(sy)
    if source.ndim!=2 or sy.shape!=(len(source),) or not np.isfinite(source).all():
        raise ValueError("Invalid source data.")
    if not 0<target_weight<1 or (target is None)!=(ty is None):
        raise ValueError("Invalid target specification.")
    scaler=StandardScaler().fit(source)
    if target is None:
        x=scaler.transform(source);y=sy;weights=balanced_weights(sy,classes,len(sy))
    else:
        target=np.asarray(target);ty=np.asarray(ty)
        if target.ndim!=2 or target.shape[1]!=source.shape[1] or ty.shape!=(len(target),) or not np.isfinite(target).all():
            raise ValueError("Invalid target data.")
        n=len(sy)+len(ty)
        x=scaler.transform(np.concatenate([source,target]));y=np.concatenate([sy,ty])
        weights=np.concatenate([balanced_weights(sy,classes,n*(1-target_weight)),
                                balanced_weights(ty,classes,n*target_weight)])
    model=LogisticRegression(C=.02,max_iter=400,random_state=143).fit(x,y,sample_weight=weights)
    return WeightedClassifier(scaler,model,classes)


@dataclass(frozen=True)
class SampleEfficientClassifier:
    """In-memory classification-only API; caller controls source/target separation."""
    encoder: MaskedEncoder
    reference: Alignment
    classifier: WeightedClassifier

    @classmethod
    def fit(cls,source_recordings,target_reference,target_labeled=None,target_labels=None,
            *,consent=False,epochs=SSL_EPOCHS):
        if consent is not True:raise ValueError("Explicit EEG processing authority required.")
        records=list(source_recordings)
        if len(records)<2:raise ValueError("At least two distinct source recordings required.")
        if (target_labeled is None)!=(target_labels is None):raise ValueError("Provide both target windows and labels.")
        xs=[];ys=[];pretrain=[]
        for labeled,y,reference,unlabeled in records:
            ref=fit_alignment(descriptors_for(reference))
            x=aligned_vectors(descriptors_for(labeled),ref);y=np.asarray(y)
            if y.shape!=(len(x),) or not np.isin(y,np.arange(5)).all():raise ValueError("Invalid source labels.")
            xs.append(x);ys.append(y)
            pretrain.append(aligned_vectors(descriptors_for(unlabeled),ref))
        x=np.concatenate(xs);y=np.concatenate(ys)
        enc=fit_masked_encoder(np.concatenate(pretrain),epochs=epochs)
        z=enc.features(x);ref=fit_alignment(descriptors_for(target_reference))
        tz=None if target_labeled is None else enc.features(aligned_vectors(descriptors_for(target_labeled),ref))
        clf=fit_weighted(z,y,tz,target_labels)
        return cls(enc,ref,clf)

    def predict(self,windows):
        z=aligned_vectors(descriptors_for(windows),self.reference)
        return self.classifier.predict(self.encoder.features(z))
