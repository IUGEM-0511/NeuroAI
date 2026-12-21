"""Local experimental EEGNet-style transfer with fixed spatial alignment.

Classification only: no command gate, streaming state, or clinical claims.
"""
from dataclasses import dataclass
import copy
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
import torch
from torch import nn
from torch.nn import functional as F
from .command_data import WINDOW, quality
from .command_model import matpow

SOURCE_EPOCHS=12
PERSONAL_EPOCHS=8
SOURCE_LR=.003
PERSONAL_LR=.001
FUSION_WEIGHT=.5


def preprocess(windows,channels=17):
    """Window-local common-average, 4–30 Hz filtering, 125 Hz and RMS normalization."""
    x=np.asarray(windows,dtype=np.float32)
    if (x.ndim!=3 or x.shape[1:]!=(channels,WINDOW) or not len(x)
            or not quality(x).all()):
        raise ValueError("Expected nonempty quality-valid EEG windows in microvolts.")
    x=x-x.mean(1,keepdims=True);x=x-x.mean(2,keepdims=True)
    x=sosfiltfilt(butter(3,[4,30],fs=250,btype="bandpass",output="sos"),x,axis=-1)
    x=resample_poly(x,1,2,axis=-1).astype(np.float32)
    rms=np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True))
    return np.ascontiguousarray(x/np.maximum(rms,1e-5),dtype=np.float32)


@dataclass(frozen=True)
class NeuralAlignment:
    whitening: np.ndarray


def fit_reference(x):
    """Unlabeled calibration only: shrunk Euclidean mean covariance."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1] not in (3,17) or x.shape[2]!=188 or len(x)<30 or not np.isfinite(x).all():
        raise ValueError("At least 30 valid preprocessed reference windows required.")
    c=x.shape[1]
    cov=np.einsum("nct,ndt->cd",x,x)/(x.shape[0]*x.shape[2])
    cov=.9*cov+.1*np.trace(cov)/c*np.eye(c)
    if np.trace(cov)<1e-8:raise ValueError("Flat reference.")
    return NeuralAlignment(matpow(cov,-.5).astype(np.float32))


def transform(x,ref):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(ref.whitening.shape[0],188) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid preprocessed EEG shape.")
    z=ref.whitening@x
    return np.ascontiguousarray(np.clip(z,-8.,8.),dtype=np.float32)


class TransferEEGNet(nn.Module):
    """Compact EEGNet-style temporal and depthwise spatial filters, log-power head.

    Log-variance pooling emphasizes motor-imagery band power; the two halves
    preserve coarse temporal structure. This is not an exact EEGNet reproduction.
    """
    def __init__(self,channels=17,classes=5):
        super().__init__()
        if channels not in (3,17) or classes not in (2,5):
            raise ValueError("Unsupported montage/classes.")
        self.channels=channels;self.classes=classes
        self.temporal=nn.Sequential(nn.Conv2d(1,8,(1,25),padding=(0,12),bias=False),nn.BatchNorm2d(8))
        self.spatial=nn.Sequential(nn.Conv2d(8,16,(channels,1),groups=8,bias=False),nn.BatchNorm2d(16))
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(48,classes))

    def forward(self,x):
        z=self.spatial(self.temporal(x[:,None])).squeeze(2)
        parts=(z,z[:,:,:94],z[:,:,94:])
        feat=torch.cat([torch.log(q.var(dim=-1,unbiased=False).clamp_min(1e-6)) for q in parts],dim=1)
        return self.head(feat)


def fit_net(x,y,model=None,*,epochs=SOURCE_EPOCHS,lr=SOURCE_LR,seed=79,batch=128):
    x=np.asarray(x,dtype=np.float32);y=np.asarray(y)
    if x.ndim!=3 or x.shape[1] not in (3,17) or x.shape[2]!=188 or not np.isfinite(x).all() or y.shape!=(len(x),):
        raise ValueError("Invalid prepared inputs.")
    classes=len(np.unique(y)) if model is None else model.classes
    if classes not in (2,5) or set(y)!=set(range(classes)):
        raise ValueError("Need every state class.")
    if epochs<1 or lr<=0 or batch<2:raise ValueError("Invalid training settings.")
    torch.manual_seed(seed)
    m=TransferEEGNet(x.shape[1],classes) if model is None else copy.deepcopy(model)
    if m.channels!=x.shape[1]:raise ValueError("Montage mismatch.")
    m.train()
    tx=torch.from_numpy(np.ascontiguousarray(x));ty=torch.from_numpy(y.astype(np.int64))
    counts=np.bincount(y.astype(int),minlength=classes)
    weights=torch.tensor(len(y)/(classes*counts),dtype=torch.float32)
    optimizer=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.002)
    gen=torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order=torch.randperm(len(y),generator=gen)
        for off in range(0,len(y),batch):
            ix=order[off:off+batch]
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(tx[ix]),ty[ix],weight=weights)
            loss.backward()
            optimizer.step()
    return m.eval()


@torch.inference_mode()
def scores(model,x,batch=256):
    x=np.asarray(x,dtype=np.float32)
    if (x.ndim!=3 or x.shape[1:]!=(model.channels,188) or not len(x) or not np.isfinite(x).all()):
        raise ValueError("Invalid prepared windows.")
    model.eval()
    return np.concatenate([model(torch.from_numpy(np.ascontiguousarray(x[i:i+batch]))).softmax(1).numpy()
                           for i in range(0,len(x),batch)])


def fit_source_model(recordings,*,consent=False,epochs=SOURCE_EPOCHS):
    """Each (labeled windows, labels, reference windows) is one distinct source."""
    if consent is not True:raise ValueError("Explicit EEG processing authority required.")
    rows=list(recordings)
    if len(rows)<2:raise ValueError("At least two distinct sources required.")
    xs=[];ys=[]
    for windows,labels,reference in rows:
        x=preprocess(windows);y=np.asarray(labels)
        if y.shape!=(len(x),) or not np.isin(y,np.arange(5)).all():
            raise ValueError("One valid state per source window required.")
        xs.append(transform(x,fit_reference(preprocess(reference))))
        ys.append(y)
    return fit_net(np.concatenate(xs),np.concatenate(ys),epochs=epochs)


@dataclass(frozen=True)
class NeuralTransferClassifier:
    source_model: TransferEEGNet
    reference: NeuralAlignment
    personalized: TransferEEGNet | None=None

    @classmethod
    def calibrate(cls,model,reference_windows,labeled_windows=None,labels=None,*,consent=False):
        if consent is not True:raise ValueError("Explicit EEG processing authority required.")
        if model.channels!=17 or model.classes!=5:raise ValueError("Expected five-state model.")
        if (labeled_windows is None)!=(labels is None):raise ValueError("Supply both labeled windows and labels.")
        ref=fit_reference(preprocess(reference_windows))
        personal=None
        if labeled_windows is not None:
            personal=fit_net(transform(preprocess(labeled_windows),ref),labels,model,
                             epochs=PERSONAL_EPOCHS,lr=PERSONAL_LR)
        return cls(copy.deepcopy(model).eval(),ref,personal)

    def predict(self,windows):
        x=transform(preprocess(windows),self.reference)
        m=self.personalized if self.personalized is not None else self.source_model
        return scores(m,x)
