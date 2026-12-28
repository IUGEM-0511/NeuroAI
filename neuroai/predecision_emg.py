"""Independent synchronized EMG diagnostic, NOT movement-onset ground truth.

Raw values have undocumented physical units; use only within-record robust
normalization. Onsets are EMG activity proxies, not independently marked events.
"""
import argparse,json,tempfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import periodogram
from .intent_stage_data import fetch,read_tsv

VERSION="nm001684/v2.0.0"
FIT=(1,2,3,4)
HELD=(5,6,7,8)
FS=125
ROOT=Path("data/predecision_v83/emg")
TASK="executionHandOpenClose"

def features(eeg):
    e=np.asarray(eeg,float)
    if e.shape!=(13,64) or not np.isfinite(e).all():raise ValueError("EEG window")
    f,p=periodogram(e,fs=FS,window="hann",detrend="constant",axis=1,scaling="spectrum")
    return np.stack([np.log(np.maximum(p[:,(f>=a)&(f<b)].sum(1),1e-18)) for a,b in ((6,8),(8,12),(12,18),(18,30),(35,55))],axis=1)

def detect(emg):
    """Robust 80-ms block derivative energy, 3 consecutive high blocks.
    
    Median and MAD from the record are used for retrospective labeling only.
    Require 2 seconds with no elevated block before a new onset. No inferred
    onset is used as a real-time command or as a training feature.
    """
    emg=np.asarray(emg,float)
    if emg.ndim!=2 or emg.shape[0]!=3 or not np.isfinite(emg).all():raise ValueError("physical EMG array")
    block=10
    z=np.diff(emg,axis=1,prepend=emg[:,:1]);q=z[:,:z.shape[1]//block*block].reshape(3,-1,block)
    a=np.sqrt(np.mean(q*q,axis=2));med=np.median(a,axis=1,keepdims=True)
    mad=np.median(abs(a-med),axis=1,keepdims=True)
    if (mad<=0).any():return np.empty(0,int)
    score=np.max((a-med)/(1.4826*mad),axis=0)
    high=score>6;quiet=score<3
    out=[]
    for j in range(25,len(high)-3):
        if high[j:j+3].all() and quiet[j-25:j].all():out.append(j*block)
    return np.array(out,int)

def pair_windows(eeg,emg):
    # 512 ms windows end ~200ms and 1.2s before detector onset.
    # Same recording and continuous quiet EMG condition, no post-onset EEG.
    rows=[]
    for a in detect(emg):
        if a-150-64<0:continue
        rows.append((int(a),np.stack([features(eeg[:,a-o-64:a-o]) for o in (150,25)])))
    return np.asarray([x[0] for x in rows],int),np.asarray([x[1] for x in rows]).reshape(-1,2,13,5)

def concurrent_audit(eeg,emg):
    """Offline same-record high/low muscular-energy contrast; not an onset test."""
    starts=np.arange(0,eeg.shape[1]-64+1,64)
    energy=[];spectra=[]
    for t in starts:
        u=emg[:,t:t+64]
        energy.append(np.sqrt(np.mean(np.diff(u,axis=1)**2,axis=1)))
        spectra.append(features(eeg[:,t:t+64]))
    energy=np.asarray(energy);scale=np.median(energy,axis=0)
    if (scale<=0).any():raise ValueError("degenerate EMG")
    score=np.max(energy/scale,axis=1)
    lo,hi=np.quantile(score,[.25,.75]);keep=(score<=lo)|(score>=hi)
    if lo>=hi:raise ValueError("degenerate EMG quantiles")
    return np.asarray(spectra)[keep],(score[keep]>=hi).astype(int),starts[keep]

def extract(p,m,root):
    stem=f"sub-{p:02d}/eeg/sub-{p:02d}_task-{TASK}_acq-setA"
    f,c=fetch(m,stem,("_eeg.eeg","_eeg.vhdr","_eeg.vmrk","_channels.tsv","_events.tsv","_eeg.json"),VERSION,root)
    ch=read_tsv(f["_channels.tsv"]);header=f["_eeg.vhdr"].read_text(encoding="utf-8-sig")
    if len(ch)!=16 or [r["type"] for r in ch].count("EMG")!=3 or [r["type"] for r in ch].count("EEG")!=13:raise ValueError("channel identity")
    if "DataOrientation=MULTIPLEXED" not in header or "BinaryFormat=IEEE_FLOAT_32" not in header or "SamplingInterval=8000" not in header:raise ValueError("native clock/binary")
    # Verify exact channel order from the unprocessed BrainVision header.
    if any(f"Ch{i}={r['name']}," not in header for i,r in enumerate(ch,1)):raise ValueError("header order")
    rows=read_tsv(f["_events.tsv"])
    if len(rows)!=1 or float(rows[0]["onset"])!=0 or float(rows[0]["duration"])!=45 or rows[0]["trial_type"]!=TASK:raise ValueError("recording-level labels")
    data=np.fromfile(f["_eeg.eeg"],dtype="<f4").reshape(-1,16).T
    if data.shape!=(16,5625):raise ValueError("recording length")
    typ=np.array([r["type"] for r in ch]);onset,w=pair_windows(data[typ=="EEG"],data[typ=="EMG"])
    aw,ay,ast=concurrent_audit(data[typ=="EEG"],data[typ=="EMG"])
    return dict(onset=onset,windows=w,audit=aw,audit_y=ay,audit_start=ast),dict(person=p,source=VERSION,checksums=c,license="CC-BY-4.0",events=len(onset),
        audit_windows=len(ay),task=TASK,emg_channels=3,units="undocumented",strict_gate_eligible=False,nominal_hz=FS,
        caveat="algorithmic EMG activity onset, no independently annotated movements/cancellations, no electrode topology or documented units")

def acquire(root=ROOT,workers=8):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as f:m={x["path"]:x for x in json.load(f)}
    def one(p):
        path=root/f"emg-{p}.npz"
        if path.exists() and path.with_suffix(".json").exists() and "audit_windows" in json.loads(path.with_suffix(".json").read_text()):return
        try:
            with tempfile.TemporaryDirectory() as t:z,meta=extract(p,m,Path(t))
            np.savez_compressed(path,**z);path.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
            print(p,len(z["onset"]),flush=True)
        except Exception as e:print("ERROR",p,repr(e),flush=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(one,(*FIT,*HELD)))

def load(root=ROOT):
    out=[]
    for p in (*FIT,*HELD):
        f=Path(root)/f"emg-{p}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        if (m["person"],m["source"],m["strict_gate_eligible"],m["events"])!=(p,VERSION,False,len(x["onset"])) or x["windows"].shape!=(len(x["onset"]),2,13,5) or not np.isfinite(x["windows"]).all():raise ValueError("EMG checkpoint")
        if x["audit"].shape!=(m["audit_windows"],13,5) or len(x["audit_y"])!=m["audit_windows"] or not np.isfinite(x["audit"]).all() or set(x["audit_y"])!={0,1}:raise ValueError("audit checkpoint")
        out.append((p,x,m))
    return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=ROOT);args=a.parse_args();acquire(args.root)
