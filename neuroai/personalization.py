"""Calibration-only fitted models on a fixed 17-electrode motor-imagery montage."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter,sosfiltfilt
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

from .ensemble import filterbank
from .external_benchmark import COMMON
from .eegnet_data import FS,SAMPLES

COV_BANDS=((8,30),(8,13),(13,20),(20,30))
CANDIDATES=("frozen","neural","csp","tangent","hybrid")
C=len(COMMON)
TRI=np.triu_indices(C)
TRI_SCALE=np.where(TRI[0]==TRI[1],1.,np.sqrt(2))


@dataclass
class Features:
    cov: np.ndarray
    neural: np.ndarray
    base: np.ndarray
    def subset(self,ix):
        return Features(self.cov[ix],self.neural[ix],self.base[ix])


def covariances(x):
    """Epoch-local trace-normalized, regularized SPD covariance matrices."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(C,SAMPLES) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 17 x 240 epochs.")
    out=[]
    for lo,hi in COV_BANDS:
        z=sosfiltfilt(butter(3,[lo,hi],fs=FS,btype="bandpass",output="sos"),x,axis=-1)
        z-=z.mean(axis=-1,keepdims=True)
        cov=z@z.transpose(0,2,1)
        cov/=np.maximum(np.trace(cov,axis1=1,axis2=2)[:,None,None],1e-12)
        out.append(.95*cov+.05*np.eye(C)/C)
    return np.stack(out,axis=1)


@torch.no_grad()
def features(model,x):
    """Frozen network features and probabilities, plus fixed covariance descriptors."""
    cov=covariances(x);fb=filterbank(x);model.eval()
    hs,ps=[],[]
    for i in range(0,len(fb),128):
        z=torch.nn.functional.silu(model.norm(model.projection(torch.from_numpy(fb[i:i+128])))).squeeze(2)
        z=z.reshape(z.shape[0],z.shape[1],4,-1).var(dim=-1,unbiased=False).clamp_min(1e-6).log().flatten(1)
        hs.append(z.cpu().numpy());ps.append(model.classifier(z).softmax(1).cpu().numpy())
    return Features(cov,np.concatenate(hs),np.concatenate(ps))


def symmetric_power(a,power=None,log=False):
    v,u=np.linalg.eigh(a)
    v=np.maximum(v,1e-9)
    v=np.log(v) if log else v**power
    return (u*v[...,None,:])@u.swapaxes(-1,-2)


def csp_fit(cov,y):
    filters=[]
    for b in range(cov.shape[1]):
        a,z=[cov[y==k,b].mean(0) for k in (0,1)]
        w,v=eigh(a,a+z)
        order=np.argsort(abs(w-.5))[::-1][:4]
        filters.append(v[:,order].T)
    return np.stack(filters)


def csp_features(cov,filters):
    p=np.einsum("bfc,nbcd,bfd->nbf",filters,cov,filters)
    return np.log(np.maximum(p,1e-9)).reshape(len(cov),-1)


def tangent_fit(cov):
    # Arithmetic reference, not an exact Riemannian geometric mean.
    return symmetric_power(cov.mean(0),-.5)


def tangent_features(cov,ref):
    log=symmetric_power(ref[None]@cov@ref[None],log=True)
    return (log[...,TRI[0],TRI[1]]*TRI_SCALE).reshape(len(cov),-1)


def fit_linear(x,y,strength):
    scaler=StandardScaler().fit(x)
    clf=LogisticRegression(C=strength,class_weight="balanced",max_iter=1000,random_state=42)
    clf.fit(scaler.transform(x),y)
    return {"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
            "coef":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0])}


def linear_probability(x,state):
    z=(x-np.asarray(state["mean"]))/np.asarray(state["scale"])
    p=expit(z@np.asarray(state["coef"])+state["intercept"])
    return np.column_stack([1-p,p])


def fit(features,y):
    y=np.asarray(y)
    if set(y)!={0,1} or min(np.bincount(y))<2:
        raise ValueError("Calibration requires at least two trials of each class.")
    filters=csp_fit(features.cov,y)
    ref=tangent_fit(features.cov)
    return {"csp_filters":filters.tolist(),"tangent_reference":ref.tolist(),
            "csp":fit_linear(csp_features(features.cov,filters),y,.1),
            "tangent":fit_linear(tangent_features(features.cov,ref),y,.01),
            "neural":fit_linear(features.neural,y,.01)}


def candidates(f,state):
    csp=linear_probability(csp_features(f.cov,np.asarray(state["csp_filters"])),state["csp"])
    tang=linear_probability(tangent_features(f.cov,np.asarray(state["tangent_reference"])),state["tangent"])
    neural=linear_probability(f.neural,state["neural"])
    return {"frozen":f.base,"neural":neural,"csp":csp,"tangent":tang,
            "hybrid":(f.base+neural+csp+tang)/4}


def calibration_indices(y,budget):
    """Take first N retained chronological trials per label; None means all."""
    y=np.asarray(y)
    if set(y)!={0,1}:raise ValueError("Both labels required.")
    if budget is None:return np.arange(len(y))
    if budget<2 or min(np.bincount(y))<budget:raise ValueError("Insufficient calibration trials.")
    return np.sort(np.concatenate([np.flatnonzero(y==k)[:budget] for k in (0,1)]))


def choose_and_fit(f,y,runs):
    """Out-of-fold architecture selection using only the labeled calibration set."""
    y=np.asarray(y);runs=np.asarray(runs)
    if min(np.bincount(y))<4:raise ValueError("Need at least four examples per class for selection.")
    folds=None
    if len(np.unique(runs))>=3:
        proposed=list(StratifiedGroupKFold(3,shuffle=False).split(y,y,runs))
        if all(set(y[a])=={0,1} and set(y[b])=={0,1} for a,b in proposed):
            folds=proposed;method="three-fold run-grouped"
    if folds is None:
        folds=list(StratifiedKFold(3,shuffle=True,random_state=42).split(y,y))
        method="three-fold stratified trial-level (limited run coverage)"
    oof={n:np.zeros((len(y),2)) for n in CANDIDATES}
    for a,b in folds:
        preds=candidates(f.subset(b),fit(f.subset(a),y[a]))
        for n in CANDIDATES:oof[n][b]=preds[n]
    acc={n:float(balanced_accuracy_score(y,oof[n].argmax(1))) for n in CANDIDATES}
    choice=max(CANDIDATES,key=lambda n:acc[n])
    return {"choice":choice,"selection_ba":acc,"selection_method":method,
            "calibration_trials":len(y),"state":fit(f,y)}


def predict_personalized(model,epochs,profile):
    return candidates(features(model,epochs),profile["state"])[profile["choice"]]


def save_profiles(profiles,path):
    Path(path).write_text(json.dumps({"format":"neuroai-calibration-v1","channels":list(COMMON),
                                      "profiles":profiles},separators=(",",":"))+"\n")


def load_profiles(path):
    d=json.loads(Path(path).read_text())
    if d.get("format")!="neuroai-calibration-v1" or d.get("channels")!=list(COMMON):
        raise ValueError("Incompatible personalization profile.")
    return d["profiles"]
