"""Public PhysioNet EEG Motor Movement/Imagery, actual imagined hand runs only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib,shutil,time
import numpy as np
from scipy.signal import resample_poly
from .command_data import CHANNELS,quality
from .robust_activity import floor_spectral
from .transfer_risk import TRAIN,AUDIT,TEST,RUNS
URL="https://physionet.org/files/eegmmidb/1.0.0"

def fetch(cache):
    folder=Path(cache)/"physionet_mi";folder.mkdir(parents=True,exist_ok=True)
    def one(it):
        s,r=it;p=folder/f"S{s:03d}R{r:02d}.edf"
        if p.exists():return p
        for i in range(4):
            try:
                tmp=p.with_suffix(".download")
                with urlopen(f"{URL}/S{s:03d}/{p.name}",timeout=90) as src,tmp.open("wb") as f:shutil.copyfileobj(src,f)
                if tmp.stat().st_size<100000:raise ValueError("Invalid EDF size.")
                tmp.replace(p);return p
            except OSError:
                if i==3:raise
                time.sleep(2+i)
    with ThreadPoolExecutor(max_workers=8) as p:return list(p.map(one,[(s,r) for s in (*TRAIN,*AUDIT,*TEST) for r in RUNS]))

def load_record(path,s,run):
    import mne
    raw=mne.io.read_raw_edf(path,preload=True,verbose="ERROR")
    channels={c.rstrip(".").upper():c for c in raw.ch_names}
    if raw.info["sfreq"]!=160 or not all(c.upper() in channels for c in CHANNELS):raise ValueError("Unexpected EDF montage/sampling.")
    x=raw.get_data(picks=[channels[c.upper()] for c in CHANNELS])*1e6
    ends=np.arange(240,x.shape[1]+1,80)
    native=x[:,ends[:,None]-240+np.arange(240)].transpose(1,0,2)
    w=resample_poly(native,25,16,axis=-1).astype(np.float32);ok=quality(w)
    y=np.full(len(ends),-1,int);trial=np.full(len(ends),-1,int)
    for j,(on,dur,desc) in enumerate(zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description)):
        if desc not in ("T0","T1","T2"):raise ValueError("Unexpected imagery annotation.")
        start=round((on-raw.first_time)*160);stop=round((on+dur-raw.first_time)*160)
        # Whole 1.5 s window plus a 0.5 s onset guard for imagined tasks.
        take=(ends-240>=start+(80 if desc!="T0" else 0))&(ends<=stop)
        y[take]=int(desc[1]);trial[take]=j
    if not all((y==c).any() for c in (0,1,2)):raise ValueError(f"No complete label coverage: {path}")
    return dict(person=s,run=run,truth=y,trial=trial,ok=ok,hand=floor_spectral(w[ok]))

def load_people(cache,people,workers=4):
    folder=Path(cache)/"physionet_mi"
    def one(it):
        s,r=it;return load_record(folder/f"S{s:03d}R{r:02d}.edf",s,r)
    with ThreadPoolExecutor(max_workers=workers) as p:return list(p.map(one,[(s,r) for s in people for r in RUNS]))

def manifest(cache):
    folder=Path(cache)/"physionet_mi";out=[]
    for split,people in (("train",TRAIN),("audit",AUDIT),("test",TEST)):
        for s in people:
            for r in RUNS:
                p=folder/f"S{s:03d}R{r:02d}.edf";b=p.read_bytes()
                out.append(dict(split=split,participant=s,run=r,filename=p.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),url=f"{URL}/S{s:03d}/{p.name}"))
    return dict(dataset="PhysioNet EEGMMIDB v1.0.0",source=URL,train=list(TRAIN),audit=list(AUDIT),test=list(TEST),records=out)
