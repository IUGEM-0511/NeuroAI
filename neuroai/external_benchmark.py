"""PhysioNet-to-BNCI 2014-001 zero-shot cross-dataset transfer (two hand classes)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly
import torch

from .eegnet_data import CHANNELS, TRAIN, VALIDATION, FS, SAMPLES, PEAK_LIMIT_UV, load_full
from .ensemble import filterbank, probabilities, MIRROR, build
from .ensemble_benchmark import train
from .eegnet_benchmark import scores

URL="https://bnci-horizon-2020.eu/database/data-sets/001-2014/"
BNCI_CHANNELS=("Fz","FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6",
               "CP3","CP1","CPz","CP2","CP4","P1","Pz","P2","POz","EOG1","EOG2","EOG3")
COMMON=tuple(c for c in CHANNELS if c in BNCI_CHANNELS)
SOURCE_IX=tuple(CHANNELS.index(c) for c in COMMON)
TARGET_IX=tuple(BNCI_CHANNELS.index(c) for c in COMMON)
COMMON_MIRROR=tuple(COMMON.index(CHANNELS[MIRROR[i]]) for i in SOURCE_IX)
CONFIG={"name":"transfer_fbc_12","kind":"fbc","spatial":12,"dropout":.35,"seed":42,"lr":.0015}


def normalize(x):
    x=x-x.mean(axis=-2,keepdims=True)
    x=x-x.mean(axis=-1,keepdims=True)
    rms=np.sqrt(np.mean(x*x,axis=(-1,-2),keepdims=True))
    if not np.isfinite(rms).all() or np.any(rms<1e-6):
        raise ValueError("Flat or invalid signal.")
    return np.clip(x/rms,-8,8).astype(np.float32)


def target_epoch(x,fs):
    x=np.asarray(x,np.float64)
    if x.shape!=(len(COMMON),int(3*fs)) or not np.isfinite(x).all() or np.ptp(x,axis=1).max()>PEAK_LIMIT_UV:
        raise ValueError("Invalid signal.")
    x=x-x.mean(axis=0,keepdims=True)
    x=x-x.mean(axis=1,keepdims=True)
    x=sosfiltfilt(butter(4,[4,35],fs=fs,btype="bandpass",output="sos"),x,axis=-1)
    q=Fraction(FS/fs).limit_denominator(1000)
    x=resample_poly(x,q.numerator,q.denominator,axis=-1)
    if x.shape[-1]!=SAMPLES:raise ValueError("Invalid resampling.")
    return normalize(x)


def download(cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    names=[f"A{s:02d}{session}.mat" for s in range(1,10) for session in "TE"]
    def one(name):
        path=cache/name
        if not path.exists():
            # Separate temporary file; atomic replacement after a successful download.
            tmp=path.with_suffix(".download")
            urlretrieve(URL+name,tmp);tmp.replace(path)
        return path
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(one,names))


def load_target(paths):
    xs,ys,gs,sessions,manifest=[],[],[],[],[]
    for path in paths:
        subject=int(path.name[1:3]);session=path.name[3]
        row={"file":path.name,"subject":subject,"session":session,
             "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size,
             "annotated_hand_trials":0,"excluded_artifact_flag":0,"excluded_quality":0,"retained":0}
        # BNCI trial positions are one-based trial onset; cue starts 2 seconds later.
        for run in np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"]):
            labels=np.atleast_1d(run.y)
            if not labels.size:continue
            trials=np.atleast_1d(run.trial);artifacts=np.atleast_1d(run.artifacts)
            if not len(labels)==len(trials)==len(artifacts):raise ValueError("Misaligned trial labels")
            if int(run.fs)!=250 or run.X.shape[1]!=25:raise ValueError("Unexpected BNCI sample rate or channel count")
            if list(map(str,np.atleast_1d(run.classes)))[:2]!=["left hand","right hand"]:
                raise ValueError(f"Unexpected class definitions {run.classes!r}")
            for trial,label,bad in zip(trials,labels,artifacts):
                if label not in (1,2):continue
                row["annotated_hand_trials"]+=1
                if bad:
                    row["excluded_artifact_flag"]+=1;continue
                start=int(trial)-1+625 # 2.0 s cue onset + 0.5 s offset at 250 Hz
                stop=start+750
                try:
                    ep=target_epoch(run.X[start:stop,TARGET_IX].T,250)
                except ValueError:
                    row["excluded_quality"]+=1;continue
                xs.append(ep);ys.append(int(label)-1);gs.append(subject);sessions.append(session)
                row["retained"]+=1
        manifest.append(row)
        print("BNCI",row["file"],row["retained"],flush=True)
    return np.stack(xs),np.asarray(ys),np.asarray(gs),np.asarray(sessions),manifest


def load_transfer(path):
    """Restore the separate 17-channel model from its numerical JSON weights."""
    payload=json.loads(Path(path).read_text())
    if payload["format"]!="neuroai-transfer-fbc-v1" or payload["channels"]!=list(COMMON):
        raise ValueError("Incompatible transfer model.")
    model=build(payload["config"],len(COMMON))
    model.load_state_dict({k:torch.tensor(v,dtype=model.state_dict()[k].dtype) for k,v in payload["state"].items()})
    model.eval()
    return model


def predict_transfer(model,epochs):
    """Predict from prepared N x 17 x 240 epochs in COMMON electrode order."""
    epochs=np.asarray(epochs,dtype=np.float32)
    if epochs.ndim!=3 or epochs.shape[1:]!=(len(COMMON),SAMPLES) or len(epochs)==0:
        raise ValueError("Expected N x 17 x 240 epochs.")
    return probabilities(model,filterbank(epochs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.4.0")
    p.add_argument("--epochs",type=int,default=24);p.add_argument("--patience",type=int,default=7)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    dest=Path(args.output);dest.mkdir(parents=True,exist_ok=True)
    d=load_full(args.cache);tr=np.isin(d.groups,TRAIN);va=np.isin(d.groups,VALIDATION)
    # Source is the existing normalized cache: common-average re-reference and RMS normalize.
    # Target is processed from raw MAT with the same 17 channels, 4-35 Hz, 80 Hz, 0.5-3.5 s post-cue.
    train_x=filterbank(normalize(d.x[tr][:,SOURCE_IX,:]))
    val_x=filterbank(normalize(d.x[va][:,SOURCE_IX,:]))
    model,validation=train(CONFIG,train_x,d.y[tr],d.groups[tr],val_x,d.y[va],d.groups[va],
                           args.epochs,args.patience,len(COMMON),COMMON_MIRROR)
    del train_x,val_x,d
    state={k:v.detach().cpu().tolist() for k,v in model.state_dict().items()}
    payload={"format":"neuroai-transfer-fbc-v1","version":"0.4.0","channels":list(COMMON),
             "config":CONFIG,"state":state}
    (dest/"transfer_model.json").write_text(json.dumps(payload,separators=(",",":"))+"\n")
    # Model frozen before opening any target dataset files.
    paths=download(Path(args.cache)/"bnci")
    x,y,g,sessions,manifest=load_target(paths)
    if len(manifest)!=18 or sum(a["annotated_hand_trials"] for a in manifest)!=2592:
        raise ValueError("Incomplete 18-session target cohort.")
    fb=filterbank(x)
    probs=probabilities(model,fb)
    restored=load_transfer(dest/"transfer_model.json")
    np.testing.assert_allclose(probs,predict_transfer(restored,x),rtol=1e-5,atol=1e-6)
    preds=probs.argmax(1)
    r={"version":"0.4.0","source_dataset":"PhysioNet EEGMMIDB","target_dataset":"BNCI 2014-001 (BCI Competition IV 2a)",
       "target_url":URL,"channels":list(COMMON),"protocol":"Two hand classes; target never used for training, selection or calibration; 2.5-5.5 s from trial onset; original artifact flags and fixed signal quality screen.",
       "caveat":"Separate 17-channel FBCNet-inspired transfer model, not the primary 21-channel ensemble. Source uses previously clipped prepared epochs re-referenced to the shared montage.",
       "source_validation":validation,"target_all":scores(y,preds,g),
       "target_sessions":{s:scores(y[sessions==s],preds[sessions==s],g[sessions==s]) for s in "TE"},
       "manifest":manifest,"portable_predictions_verified":len(y)}
    (dest/"external_metrics.json").write_text(json.dumps(r,indent=2)+"\n")
    print("External zero-shot mean subject balanced accuracy:",r["target_all"]["mean_subject_balanced_accuracy"],flush=True)

if __name__=="__main__":main()
