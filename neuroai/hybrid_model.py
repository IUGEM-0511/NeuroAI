"""Small EEGNet-inspired temporal/depthwise/separable intent classifier."""
import copy
import numpy as np
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F

from .command_data import CHANNELS,WINDOW

NCHAN=len(CHANNELS)
N_TIME=(WINDOW+1)//2


class CompactEEGNet(nn.Module):
    """Four motor-imagery classes; separate activity head remains classical."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(1,8,(1,31),padding=(0,15),bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8,16,(NCHAN,1),groups=8,bias=False),nn.BatchNorm2d(16),
            nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.25),
            nn.Conv2d(16,16,(1,15),padding=(0,7),groups=16,bias=False),
            nn.Conv2d(16,16,1,bias=False),nn.BatchNorm2d(16),
            nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(.25))
        self.classifier=nn.Linear(16*(N_TIME//4//8),4)

    def forward(self,x):
        return self.classifier(self.encoder(x[:,None]).flatten(1))


def preprocess(windows):
    """Common-average reference, per-window centering/RMS, window-local anti-alias."""
    x=np.asarray(windows,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(NCHAN,WINDOW) or not np.isfinite(x).all():
        raise ValueError("Expected finite 17-channel 1.5 s windows.")
    x=x-x.mean(1,keepdims=True)
    x=x-x.mean(2,keepdims=True)
    x=resample_poly(x,1,2,axis=-1).astype(np.float32)
    rms=np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True))
    return (x/np.maximum(rms,1e-5)).astype(np.float32)


def initialize(seed):
    torch.manual_seed(seed)
    return CompactEEGNet()


def fit_net(x,y,model=None,*,epochs=8,lr=.002,seed=73,batch=128):
    """Fixed-epoch training. All y are active classes 1..4; no E labels."""
    y=np.asarray(y,dtype=np.int64)
    if len(x)!=len(y) or set(y)!={1,2,3,4}:raise ValueError("Require four active classes.")
    torch.manual_seed(seed)
    model=initialize(seed) if model is None else copy.deepcopy(model)
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
    tx=torch.from_numpy(np.ascontiguousarray(x));ty=torch.from_numpy(y-1)
    c=np.bincount(y,minlength=5)[1:];weights=torch.tensor(len(y)/(4*c),dtype=torch.float32)
    gen=torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order=torch.randperm(len(y),generator=gen)
        for off in range(0,len(y),batch):
            ix=order[off:off+batch]
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(tx[ix]),ty[ix],weight=weights)
            loss.backward();opt.step()
    return model.eval()


@torch.inference_mode()
def neural_probs(model,x,batch=256,prepared=False):
    x=x if prepared else preprocess(x)
    if not len(x):return np.empty((0,4))
    model.eval()
    return np.concatenate([model(torch.from_numpy(np.ascontiguousarray(x[j:j+batch]))).softmax(1).numpy()
                           for j in range(0,len(x),batch)])


def mix_intent(classical,neural,weight):
    if not 0<=weight<=1:raise ValueError("Invalid neural fusion weight.")
    return (1-weight)*classical+weight*neural
