"""Compact FBCNet-inspired and ShallowConvNet-inspired EEG classifiers."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn

from .eegnet import EEGNet
from .eegnet_data import CHANNELS, FS, SAMPLES

BANDS = ((4,8),(8,13),(13,20),(20,28),(28,35))
MIRROR = tuple(CHANNELS.index(c[:-1]+str(int(c[-1])+1 if int(c[-1])%2 else int(c[-1])-1))
               if c[-1].isdigit() else i for i,c in enumerate(CHANNELS))


def filterbank(x):
    """Fixed, epoch-local filters; no fitting on any cohort."""
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[-1]!=SAMPLES or not np.isfinite(x).all():
        raise ValueError("Expected finite trials x channels x 240 samples.")
    result=np.empty((len(x),len(BANDS),x.shape[1],x.shape[2]),np.float32)
    for j,(lo,hi) in enumerate(BANDS):
        sos=butter(3,[lo,hi],fs=FS,btype="bandpass",output="sos")
        for i in range(0,len(x),128):
            result[i:i+128,j]=sosfiltfilt(sos,x[i:i+128],axis=-1)
    return result


class FBCNet(nn.Module):
    def __init__(self,channels=21,spatial=12,dropout=.35):
        super().__init__()
        self.projection=nn.Conv2d(len(BANDS),len(BANDS)*spatial,(channels,1),
                                  groups=len(BANDS),bias=False)
        self.norm=nn.BatchNorm2d(len(BANDS)*spatial)
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(len(BANDS)*spatial*4,2)
    def forward(self,x):
        z=torch.nn.functional.silu(self.norm(self.projection(x))).squeeze(2)
        z=z.reshape(z.shape[0],z.shape[1],4,-1).var(dim=-1,unbiased=False).clamp_min(1e-6).log()
        return self.classifier(self.dropout(z.flatten(1)))


class ShallowConvNet(nn.Module):
    def __init__(self,channels=21,filters=16,kernel=25,dropout=.5):
        super().__init__()
        self.temporal=nn.Conv2d(1,filters,(1,kernel),padding=(0,kernel//2),bias=False)
        self.spatial=nn.Conv2d(filters,filters,(channels,1),bias=False)
        self.norm=nn.BatchNorm2d(filters)
        self.pool=nn.AvgPool2d((1,40),stride=(1,20))
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(filters*((SAMPLES-40)//20+1),2)
    def forward(self,x):
        z=self.norm(self.spatial(self.temporal(x.unsqueeze(1))))
        z=self.pool(z.square()).clamp_min(1e-6).log()
        return self.classifier(self.dropout(z.flatten(1)))


def build(config,channels=len(CHANNELS)):
    kind=config["kind"]
    if kind=="fbc":
        m=FBCNet(channels,config["spatial"],config["dropout"])
    elif kind=="shallow":
        m=ShallowConvNet(channels,config["filters"],config["kernel"],config["dropout"])
    elif kind=="eegnet":
        m=EEGNet(channels,SAMPLES,config["f1"],config["depth"],config["kernel"],config["dropout"])
    else:
        raise ValueError("Unknown model kind.")
    return m.to(memory_format=torch.channels_last)


@torch.no_grad()
def probabilities(model,x,batch=128):
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i:i+batch])).softmax(1).cpu().numpy()
                           for i in range(0,len(x),batch)])


def choose_weights(preds,y,g,denominator=4):
    """Search a fixed simplex grid using validation predictions ONLY."""
    from .eegnet_benchmark import scores
    n=len(preds)
    best=None
    for nums in itertools.product(range(denominator+1),repeat=n):
        if sum(nums)!=denominator:continue
        w=np.asarray(nums)/denominator
        p=sum(a*b for a,b in zip(w,preds))
        score=scores(y,p.argmax(1),g)["mean_subject_balanced_accuracy"]
        # Prefer fewer components on an exact tie; deterministic ordering.
        rank=(score,-int(np.count_nonzero(w)),nums)
        if best is None or rank>best[0]:best=(rank,w)
    return best[1]


def export_bundle(models,configs,weights,path):
    payload={"format":"neuroai-ensemble-v1","version":"0.4.0","channels":list(CHANNELS),
             "samples":SAMPLES,"fs":FS,"bands":[list(b) for b in BANDS],"labels":{"0":"left","1":"right"},
             "models":[{"config":cfg,"weight":float(w),"state":{k:v.detach().cpu().tolist() for k,v in m.state_dict().items()}}
                       for m,cfg,w in zip(models,configs,weights) if w>0]}
    Path(path).write_text(json.dumps(payload,separators=(",",":"))+"\n")


def load_bundle(path):
    d=json.loads(Path(path).read_text())
    if (d["format"]!="neuroai-ensemble-v1" or d["channels"]!=list(CHANNELS)
            or d["samples"]!=SAMPLES or d["fs"]!=FS or d["bands"]!=[list(b) for b in BANDS]):
        raise ValueError("Incompatible bundle.")
    models,weights,configs=[],[],[]
    for item in d["models"]:
        cfg=item["config"];m=build(cfg)
        state={k:torch.tensor(v,dtype=m.state_dict()[k].dtype) for k,v in item["state"].items()}
        m.load_state_dict(state,strict=True);m.eval()
        models.append(m);weights.append(item["weight"]);configs.append(cfg)
    if not weights or not np.isfinite(weights).all() or min(weights)<=0 or abs(sum(weights)-1)>1e-6:
        raise ValueError("Invalid fusion weights.")
    return models,configs,weights


def predict_bundle(bundle,x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(len(CHANNELS),SAMPLES) or len(x)==0 or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 21 x 240 already-preprocessed epochs.")
    models,configs,weights=bundle
    fb=filterbank(x) if any(c["kind"]=="fbc" for c in configs) else None
    return sum(w*probabilities(m,fb if c["kind"]=="fbc" else x)
               for m,c,w in zip(models,configs,weights))
