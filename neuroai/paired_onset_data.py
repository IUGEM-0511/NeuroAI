"""Paired EEGMMIDB baseline and imagery protocol, pinned original EDF from NEMAR."""
import argparse,json,shutil,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import effector_rhythm_data as d, delayed_intent_data as dd
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/paired_v51")
URL="https://data.nemar.org/on004362/v1.0.0/"
DEV=tuple(range(61,67))
TEST=tuple(range(71,83))
RUNS=(1,2,4,6,8,10,12,14)
NEW_REST=tuple(range(111,126))
SCHEMA="paired-v51-original-edf-causal-160hz-v1"

def manifest():
    p=ROOT/"manifest.json";p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urlopen(URL+"manifest.json",timeout=60) as r:p.write_bytes(r.read())
    return {x["path"]:x for x in json.loads(p.read_text())}

def source(p,k,m):return m[f"sourcedata/rawdata/S{p:03d}/S{p:03d}R{k:02d}.edf"]
def fetch(row):
    if row["bytes_url"]!=URL+row["path"]:raise ValueError("Unpinned source")
    p=ROOT/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    t=p.with_suffix(".part")
    for i,suffix in enumerate(("","?download=1","?v51=1")):
        try:
            with urlopen(row["bytes_url"]+suffix,timeout=120) as f,t.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(t,row);t.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(1)

def identity(p,k,m):
    return dict(schema=SCHEMA,person=p,run=k,channels=list(d.CHANNELS),bands=[list(x) for x in d.BANDS],source=source(p,k,m))

def path(p,k):return ROOT/"features"/f"paired-{p}-{k}.npz"

def extract(x,starts):
    """Same fine-band CAR/Hann/diagonal shrinkage as v4.9 at native 160 Hz."""
    x=np.asarray(x,float);starts=np.asarray(starts,int);fs=160
    if x.ndim!=2 or x.shape[0]!=15 or (starts<0).any() or (starts+fs>x.shape[1]).any():raise ValueError("Window bounds or montage")
    feat=np.full((len(starts),12,15),np.nan,np.float32);good=np.zeros(len(starts),bool)
    taper=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    for j in range(0,len(starts),128):
        a=np.stack([x[:,s:s+fs] for s in starts[j:j+128]])
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if ok.any():
            v=a[ok];v=v-v.mean(1,keepdims=True);v=v-v.mean(2,keepdims=True)
            f=np.abs(np.fft.rfft(v*taper,axis=2))**2/(taper@taper)
            z=np.stack([f[:,:,(freq>=lo)&(freq<hi)].mean(2) for lo,hi in d.BANDS],axis=1)
            z=.95*z+.05*np.maximum(z.mean(2,keepdims=True),1e-8)
            feat[j+np.flatnonzero(ok)]=z
        good[j:j+len(ok)]=ok
    return feat,good

def plan(n,annotations,k):
    """Continuous native clock, label retrospectively at right window endpoint.
    Every complete window remains in stream. Phases used for fitting only.
    T1/T2 map differently in unilateral/bilateral runs; no imagined onset truth."""
    n=min(n,9600) if k in (1,2) else n
    starts=np.arange(0,n-160+1,40);ends=starts+159
    y=np.full(len(starts),-1,int);trial=np.full(len(starts),-1,int);phase=np.full(len(starts),dd.EARLY,int)
    ev=list(annotations)
    if not ev:raise ValueError("Missing annotations")
    for i,(on,dur,desc) in enumerate(ev):
        if desc not in ("T0","T1","T2"):raise ValueError("Unknown annotation")
        a=round(on*160);b=min(n,round((on+dur)*160))
        if a<0 or b<=a or (i and a<round((ev[i-1][0]+ev[i-1][1])*160)-1):raise ValueError("Invalid annotation")
        c=0 if desc=="T0" else ((1 if desc=="T1" else 2) if k in (4,8,12) else (4 if desc=="T1" else 3))
        if k in (1,2) and c:raise ValueError("Nonrest baseline")
        q=(ends>=a)&(ends<b)
        y[q]=c;trial[q]=i
        phase[q&(starts>=a+int(1.5*160 if c else 0))]=dd.LATE
    if k in (1,2):
        if not (y==0).all():raise ValueError("Incomplete baseline annotation")
    elif (k in (4,8,12) and set(y[y>=0])!={0,1,2}) or (k in (6,10,14) and set(y[y>=0])!={0,3,4}):
        raise ValueError("Missing task labels")
    return starts,y,trial,phase

def load(p,k,m):
    f=path(p,k)
    if json.loads(f.with_suffix(".json").read_text())!=dict(identity(p,k,m),sha256=hashfile(f)):raise ValueError("Feature provenance")
    with np.load(f,allow_pickle=False) as a:r={x:a[x] for x in a.files}
    n=len(r["ok"]);q=r["ok"]
    if r["power"].shape!=(n,12,15) or not np.isfinite(r["power"][q]).all() or (r["power"][q]<=0).any() or not np.array_equal(r["tick"],np.arange(n)):raise ValueError("Feature format")
    return dict(r,person=f"phys-{p}",domain="phys-paired",date=0,run=k)

def prepare(p,k,m,download=False):
    import mne
    f=path(p,k);f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists() and f.with_suffix(".json").exists():return load(p,k,m)
    row=source(p,k,m);src=fetch(row) if download else ROOT/row["path"]
    verify_source(src,row)
    raw=mne.io.read_raw_edf(src,preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=160:raise ValueError("Unexpected sample rate")
        ch={x.rstrip(".").lower():x for x in raw.ch_names}
        if len(ch)!=len(raw.ch_names) or any(c.lower() not in ch for c in d.CHANNELS):raise ValueError("Missing physical channel")
        starts,y,trial,phase=plan(raw.n_times,zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description),k)
        power,ok=extract(raw.get_data(picks=[ch[c.lower()] for c in d.CHANNELS])*1e6,starts)
    finally:raw.close()
    tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,power=power,ok=ok,y=y,trial=trial,phase=phase,tick=np.arange(len(y)))
    tmp.replace(f);f.with_suffix(".json").write_text(json.dumps(dict(identity(p,k,m),sha256=hashfile(f)))+"\n")
    return load(p,k,m)
def acquire(workers=8,download=False):
    m=manifest();bad=[]
    with ThreadPoolExecutor(workers) as ex:
        fs={ex.submit(prepare,p,k,m,download):(p,k) for p in (*DEV,*TEST) for k in RUNS}
        for f in as_completed(fs):
            p,k=fs[f]
            try:r=f.result();print("READY",p,k,len(r["ok"]),r["ok"].sum(),flush=True)
            except Exception as e:bad.append((p,k,repr(e)));print("FAIL",p,k,repr(e),flush=True)
    if bad:raise RuntimeError(bad)
def acquire_iowa(workers=6,download=False):
    import csv
    from . import synchrony_rest_data as rest
    man=rest.manifest()
    row=man["participants.tsv"];p=rest.fetch(row) if download else rest.local(row)
    verify_source(p,row)
    with p.open(encoding="utf-8-sig") as f:
        controls=sorted(int(r["participant_id"][4:]) for r in csv.DictReader(f,delimiter="\t") if r["GROUP"]=="Control")
    if tuple(controls[10:25])!=NEW_REST:raise ValueError("Unexpected new cohort")
    with ThreadPoolExecutor(workers) as ex:
        jobs={ex.submit(rest.prepare,p,man,download):p for p in NEW_REST}
        bad=[]
        for f in as_completed(jobs):
            p=jobs[f]
            try:r=f.result();print("READY IOWA",p,len(r["ok"]),int(r["ok"].sum()),flush=True)
            except Exception as e:bad.append((p,repr(e)));print("FAIL IOWA",p,repr(e),flush=True)
    if bad:raise RuntimeError(bad)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--download",action="store_true");a.add_argument("--workers",type=int,default=8)
    a.add_argument("--iowa",action="store_true",help="Acquire separate new Iowa resting cohort")
    args=a.parse_args()
    (acquire_iowa if args.iowa else acquire)(args.workers,args.download)
