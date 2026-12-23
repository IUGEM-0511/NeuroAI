"""Pinned v4.5 cue-conditioned offline EEG feature acquisition.
No event identity, subject identity, recording ID or timestamp is a model feature.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import shutil
import time
import numpy as np
from .autonomous_rest import verify_source

ROOT = Path("data/cue_v45")
BASE = {"kaya": "https://data.nemar.org/nm000137/v1.2.0/",
        "sit": "https://data.nemar.org/on005342/v1.0.0/"}
CHANNELS = ("F3","Fz","F4","C3","Cz","C4","P3","Pz","P4")
BANDS = ((4,8),(8,13),(13,20),(20,30))
HOP = .1
WIDTH = .8
SCHEMA = "cue-v45-0.8s-0.1s-9ch-car-v1"
# sub-9 excluded: upstream identifies a duplicate with conflicting task labels.
SPLIT = {"fit": {"kaya":[1,3,5,6,7,8], "sit":list(range(1,9))},
         "validation":{"kaya":[10,11], "sit":list(range(9,13))},
         "audit":{"kaya":[12,13], "sit":list(range(13,21))}}
PAIRED = (6,7,10,11,12,13)
CLASS = {0:"HaLT passive cue",1:"left hand imagery",2:"right hand imagery",
         3:"HaLT other effector imagery",4:"NoMT left visual cue",
         5:"NoMT right visual cue",6:"NoMT other visual cue",
         7:"NoMT background/transitions",8:"sit fixation",9:"sit observation",
         10:"sit idle",11:"sit other effector imagery"}
CUE = {"left_hand":1,"right_hand":2,"passive":3,"left_leg":4,"right_leg":5,"tongue":6}

def records():
    for phase, domains in SPLIT.items():
        for domain, people in domains.items():
            for p in people:
                for task in (("HaLT","NoMT") if p in PAIRED else ("HaLT",)) if domain=="kaya" else ("sitstand",):
                    prefix=(f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-{task}_run-0" if domain=="kaya"
                            else f"sub-{p:03d}/eeg/sub-{p:03d}_task-sitstand")
                    yield phase,domain,p,task,prefix

def number(value):
    return float(value.replace(",","."))

def parse_events(path, task, fs, samples):
    """Use only documented labels, never infer a hand intention from a passive cue."""
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    out=[]; trials=0
    for r in rows:
        start=int(r["sample"]); length=round(number(r["duration"])*fs)
        if start<0 or length<=0 or abs(number(r["onset"])*fs-start)>1.1 or start+length>samples+1:
            raise ValueError("Invalid event bounds")
        if task=="sitstand":
            v=int(r["value"])
            if v==201:
                trials+=1
                if trials>180:break  # first six offline runs only
            if v in (200,203,101,102,103,104):continue
            c={201:8,202:9,1:11,2:10,3:11,4:10}.get(v)
            if c is None:raise ValueError(f"Unexpected sitstand label {v}")
            cue=0
        else:
            s=r["trial_type"];passive=task=="NoMT"
            if s.startswith("cue_")!=passive or length!=round(fs):raise ValueError("Unexpected Kaya cue")
            cue=CUE[s.removeprefix("cue_")]
            c=({1:4,2:5}.get(cue,6) if passive else {1:1,2:2,3:0}.get(cue,3))
        if out and start<out[-1][0]+out[-1][1]-1:raise ValueError("Overlapping scored events")
        out.append((start,length,c,cue))
    if not out:raise ValueError("No labeled events")
    return out

def extract(x,fs):
    """Trailing causal windows with no padding or zero-phase temporal filter."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[0]!=9 or fs not in (200,250):raise ValueError("Unexpected montage/rate")
    w,h=round(WIDTH*fs),round(HOP*fs);start=np.arange(0,x.shape[1]-w+1,h)
    result=np.full((len(start),11,4),np.nan,np.float32);good=np.zeros(len(start),bool)
    freqs=np.fft.rfftfreq(w,1/fs);taper=np.hanning(w)
    for i in range(0,len(start),512):
        a=np.stack([x[:,s:s+w] for s in start[i:i+512]])
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if ok.any():
            v=a[ok];v-=v.mean(1,keepdims=True)
            focal=np.stack([v[:,3]-v[:,[0,4,6]].mean(1),v[:,5]-v[:,[2,4,8]].mean(1)],axis=1)
            v=np.concatenate([v,focal],axis=1);v-=v.mean(2,keepdims=True)
            s=np.abs(np.fft.rfft(v*taper,axis=-1))**2/(taper@taper)
            features=np.stack([np.log(np.maximum(s[:,:,(freqs>=lo)&(freqs<hi)].mean(2),1e-9)) for lo,hi in BANDS],axis=2)
            result[i+np.flatnonzero(ok)]=features
        good[i:i+len(ok)]=ok
    return start,start+w,result,good

def label_windows(start,end,events,task,fs):
    y=np.full(len(start),-1,np.int16);cue=np.zeros(len(start),np.int16);trial=np.full(len(start),-1,np.int32)
    if task=="NoMT":
        # Only the experimental segment, not the pre/post recording setup.
        q=(start>=events[0][0])&(end<=events[-1][0]+events[-1][1])
        y[q]=7;trial[q]=len(events)+start[q]//(10*fs)
    for i,(a,n,c,k) in enumerate(events):
        # Select complete windows within event; straddling a cue is not scored as that cue.
        l=np.searchsorted(start,a);r=np.searchsorted(end,a+n,side="right")
        if r>l:y[l:r]=c;cue[l:r]=k;trial[l:r]=i
    return y,cue,trial

def hashfile(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()

def manifest(domain):
    p=ROOT/(domain+".json")
    if not p.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        with urlopen(BASE[domain]+"manifest.json",timeout=60) as f:p.write_bytes(f.read())
    rows=json.loads(p.read_text())
    return {r["path"]:r for r in rows}

def fetch(domain,row):
    p=ROOT/domain/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    url=row["bytes_url"]
    if url!=BASE[domain]+row["path"]:raise ValueError("Unpinned URL")
    tmp=p.with_suffix(p.suffix+".part")
    for i in range(3):
        try:
            with urlopen(url,timeout=120) as f,tmp.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(i+1)

def prepare(rec,man,download=True):
    import mne
    phase,domain,person,task,prefix=rec
    suffix="_eeg.bdf" if domain=="kaya" else "_eeg.set"
    rr=[man[prefix+s] for s in (suffix,"_eeg.json","_channels.tsv","_events.tsv")]
    dest=ROOT/"features"/f"{domain}-{person}-{task}.npz";dest.parent.mkdir(parents=True,exist_ok=True)
    meta=dest.with_suffix(".json")
    identity=dict(schema=SCHEMA,domain=domain,person=person,task=task,sources=rr)
    if dest.exists() and meta.exists():
        if json.loads(meta.read_text())!=dict(identity,sha256=hashfile(dest)):raise ValueError("Feature cache mismatch")
        return dest
    files=[fetch(domain,r) if download else ROOT/domain/r["path"] for r in rr]
    for p,r in zip(files,rr):verify_source(p,r)
    eeg=json.loads(files[1].read_text())
    if eeg["TaskName"]!=task:raise ValueError("Task metadata mismatch")
    raw=(mne.io.read_raw_bdf(files[0],preload=False,verbose="ERROR") if domain=="kaya" else
         mne.io.read_raw_eeglab(files[0],preload=True,verbose="ERROR"))
    try:
        fs=raw.info["sfreq"]
        if fs!=(200 if domain=="kaya" else 250):raise ValueError("Sampling mismatch")
        e=parse_events(files[3],task,fs,raw.n_times)
        start,end,x,ok=extract(raw.get_data(picks=list(CHANNELS))*1e6,fs)
    finally:raw.close()
    y,cue,trial=label_windows(start,end,e,task,fs)
    # Absolute first 20% of the annotated protocol, not outcome-selected.
    boundary=e[0][0]+int(.2*(e[-1][0]+e[-1][1]-e[0][0]))
    pre=end<=boundary
    audit=start>=boundary
    relevant=(y>=0)&(pre|audit)
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,x=x[relevant],ok=ok[relevant],y=y[relevant],cue=cue[relevant],
                       trial=trial[relevant],tick=(end[relevant]//round(HOP*fs)),pre=pre[relevant])
    tmp.replace(dest);meta.write_text(json.dumps(dict(identity,sha256=hashfile(dest)))+"\n")
    return dest

def run(download):
    ms={d:manifest(d) for d in BASE}
    def one(r):
        p=prepare(r,ms[r[1]],download);print("ready",p,flush=True)
    with ThreadPoolExecutor(4) as ex:list(ex.map(one,records()))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cached-raw",action="store_true")
    run(not p.parse_args().cached_raw)
