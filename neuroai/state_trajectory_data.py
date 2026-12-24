"""v5.2 verified new EO/EC/passive-viewing EEG; additional continuous Iowa."""
import argparse,csv,json,shutil,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import effector_rhythm_data as spectral, synchrony_rest_data as iowa
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile
from . import delayed_intent_data as dd

ROOT=Path("data/state_v52")
URL="https://data.nemar.org/on008302/v1.0.0/"
PEOPLE=("sub-002","sub-003","sub-005")
IOWA=tuple(range(126,150))
# FCz is the actual reference in this dataset and is not a recorded EEG channel.
CHANNELS=tuple(c for c in spectral.CHANNELS if c!="FCz")
SCHEMA="v52-cognition-14physical-1000hz-v1"
STATES={0:"eo",1:"ec",2:"video"}

def manifest():
    f=ROOT/"cognitive_manifest.json";f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        with urlopen(URL+"manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(f.read_text())}

def sources(p,task,m):
    prefix=f"{p}/eeg/{p}_task-{task}"
    return [m[prefix+s] for s in ("_eeg.set","_eeg.json","_channels.tsv","_events.tsv")]

def fetch(r):
    if r["bytes_url"]!=URL+r["path"]:raise ValueError("Unpinned source")
    p=ROOT/"raw"/r["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,r);return p
    t=p.with_suffix(p.suffix+".part")
    for i,q in enumerate(("","?download=1","?state52=1")):
        try:
            with urlopen(r["bytes_url"]+q,timeout=100) as f,t.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(t,r);t.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(i+1)

def segments(task,events,n,fs=1000):
    """Source-documented 60s EO/EC blocks or passive movie, guard 1s each edge.
    Boundary markers outside retained segments are allowed; interiors are not."""
    e=[(float(v["onset"]),str(v["value"]).replace(" ","")) for v in events]
    if task=="rest":
        q=[(t,1 if k=="S20" else 0) for t,k in e if k in ("S20","S21")]
        if len(q)!=8 or set(c for t,c in q)!={0,1} or any(q[i][1]==q[i+1][1] or not 59<=q[i+1][0]-q[i][0]<=61 for i in range(7)):raise ValueError("Unexpected alternating rest markers")
        out=[(a+1,min(a+59,n/fs-1),c,j) for j,(a,c) in enumerate(q)]
    elif task=="video":
        a=[t for t,k in e if k in ("22","S22")];b=[t for t,k in e if k in ("23","S23")]
        if len(a)!=1 or len(b)!=1 or not 120<b[0]-a[0]<360:raise ValueError("Unexpected video markers")
        out=[(a[0]+1,b[0]-1,2,8)]
    else:raise ValueError("Unknown cognitive state")
    for a,b,c,j in out:
        if not 0<=a<b<=n/fs or any(a<t<b and "boundary" in k.lower() for t,k in e):raise ValueError("Invalid segment boundary")
    return [(int(np.ceil(a*fs)),int(np.floor(b*fs)),c,j) for a,b,c,j in out]

def path(p,task):return ROOT/"features"/f"{p}_{task}.npz"
def identity(p,task,m):return dict(schema=SCHEMA,person=p,task=task,channels=list(CHANNELS),bands=[list(x) for x in spectral.BANDS],source=sources(p,task,m))

def load(p,task,m):
    f=path(p,task)
    if json.loads(f.with_suffix(".json").read_text())!=dict(identity(p,task,m),sha256=hashfile(f)):raise ValueError("Cognitive cache provenance")
    with np.load(f,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    n=len(a["ok"]);good=a["ok"]
    if a["power"].shape!=(n,12,14) or not np.isfinite(a["power"][good]).all() or any(a[k].shape!=(n,) for k in ("state","trial","tick")) or np.any(np.diff(a["tick"])<=0):raise ValueError("Invalid cognitive cache")
    out=[]
    for j in np.unique(a["trial"]):
        q=a["trial"]==j;n=int(q.sum());r={k:v[q] for k,v in a.items()}
        out.append(dict(r,person="cognitive-"+p,domain="video-rest",date=0,run=int(j),y=np.zeros(n,int),phase=np.full(n,dd.LATE),trial=r["tick"]//20))
    return out

def prepare(p,task,m,download=False):
    import mne
    f=path(p,task);f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists() and f.with_suffix(".json").exists():return load(p,task,m)
    rows=sources(p,task,m);fs=[fetch(r) if download else ROOT/"raw"/r["path"] for r in rows]
    for x,r in zip(fs,rows,strict=True):verify_source(x,r)
    meta=json.loads(fs[1].read_text())
    with fs[2].open(encoding="utf-8-sig") as z:ch={r["name"]:r for r in csv.DictReader(z,delimiter="\t")}
    with fs[3].open(encoding="utf-8-sig") as z:ev=list(csv.DictReader(z,delimiter="\t"))
    if meta["SamplingFrequency"]!=1000 or meta["TaskName"]!=task or meta["EEGReference"] not in ("FCz","Fp2") or any(c not in ch or ch[c]["type"]!="EEG" for c in CHANNELS):raise ValueError("Cognitive montage or metadata")
    raw=mne.io.read_raw_eeglab(fs[0],preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=1000 or not all(c in raw.ch_names for c in CHANNELS):raise ValueError("Header mismatch")
        if abs(raw.n_times/1000-meta["RecordingDuration"])>.02:raise ValueError("Duration mismatch")
        arr=raw.get_data(picks=list(CHANNELS))*1e6
        aa=[]
        for a,b,c,j in segments(task,ev,raw.n_times):
            starts=np.arange(a,b-1000+1,250)
            power,ok=spectral.extract(arr,1000,starts,channels=CHANNELS);n=len(ok)
            aa.append(dict(power=power,ok=ok,state=np.full(n,c),trial=np.full(n,j),tick=starts//250))
    finally:raw.close()
    tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,**{k:np.concatenate([r[k] for r in aa]) for k in aa[0]});tmp.replace(f)
    f.with_suffix(".json").write_text(json.dumps(dict(identity(p,task,m),sha256=hashfile(f)))+"\n")
    return load(p,task,m)

def acquire_cognitive(workers=5):
    m=manifest()
    with ThreadPoolExecutor(workers) as ex:
        jobs={ex.submit(prepare,p,k,m,True):(p,k) for p in PEOPLE for k in ("rest","video")}
        bad=[]
        for f in as_completed(jobs):
            key=jobs[f]
            try:r=f.result();print("READY COG",key,sum(len(a["ok"]) for a in r),flush=True)
            except Exception as e:bad.append((key,repr(e)));print("FAIL COG",key,repr(e),flush=True)
        if bad:raise RuntimeError(bad)

def acquire_iowa(workers=12):
    m=iowa.manifest();p=iowa.fetch(m["participants.tsv"])
    with p.open(encoding="utf-8-sig") as f:controls=sorted(int(x["participant_id"][4:]) for x in csv.DictReader(f,delimiter="\t") if x["GROUP"]=="Control")
    if tuple(controls[25:49])!=IOWA:raise ValueError("Iowa cohort mismatch")
    with ThreadPoolExecutor(workers) as ex:
        jobs={ex.submit(iowa.prepare,p,m,True,(63,64)):p for p in IOWA}
        bad=[]
        for f in as_completed(jobs):
            p=jobs[f]
            try:r=f.result();print("READY IOWA",p,len(r["ok"]),int(r["ok"].sum()),flush=True)
            except Exception as e:bad.append((p,repr(e)));print("FAIL IOWA",p,repr(e),flush=True)
        if bad:raise RuntimeError(bad)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--iowa",action="store_true");a.add_argument("--workers",type=int,default=5);v=a.parse_args()
    (acquire_iowa if v.iowa else acquire_cognitive)(v.workers)
