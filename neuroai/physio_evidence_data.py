"""Pinned real EEG for longitudinal physiology and long negative-only replay.
No synthetic signals, no crossing concatenation boundaries, no assumed task timing.
"""
import argparse,json,math,shutil,time
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from . import personal_cognition_data as old
from . import autonomous_rest as verifier
from . import cho_temporal_data as cho
from . import cognitive_data as prev

ROOT=Path("data/physio_v44")
RELEASE={"net":"nm000305/v1.0.1","longrest":"nm001089/v1.0.5"}
SCHEMA="v44-15-physical-channel-car-2s-halfsec-v1"
CHANNELS=("FC3","FC4","C3","C4","CP3","CP4","Cz","F3","F4","Fz","P3","P4","Pz","O1","O2")
PAIRS=(("FC3","FC4"),("C3","C4"),("CP3","CP4"),("F3","F4"),("P3","P4"),("O1","O2"))
DAYS=("01","02","04")
RUNS=("01","02")
LONG_N=20

def manifest(domain):
    ROOT.mkdir(exist_ok=True,parents=True);p=ROOT/(domain+".json")
    url="https://data.nemar.org/"+RELEASE[domain]+"/"
    if not p.exists():
        with urlopen(url+"manifest.json",timeout=60) as r:p.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(p.read_bytes())},url

def sources(domain):
    m,url=manifest(domain);out={}
    if domain=="net":
        people=sorted({k.split("/")[0] for k in m if k.startswith("sub-")},key=lambda s:int(s.split("-")[-1]))
        for p in people:
            for d in DAYS:
                for r in RUNS:
                    pre=f"{p}/ses-{d}/eeg/{p}_ses-{d}_task-imagery_run-{r}"
                    out[p,d,r]=[m[pre+s] for s in ("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv")]
        if len(people)!=19:raise ValueError("Unexpected NETBCI cohort")
    elif domain=="longrest":
        for i in range(1,LONG_N+1):
            p=f"sub-{i:02d}";pre=f"{p}/eeg/{p}_task-rest"
            out[p,"single","rest"]=[m[pre+s] for s in ("_eeg.set","_eeg.fdt","_eeg.json")]
    else:raise ValueError("Unknown dataset")
    if any(r["bytes_url"]!=url+r["path"] for rows in out.values() for r in rows):raise ValueError("Manifest source")
    return out

def fetch(domain,row):
    p=ROOT/domain/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verifier.verify_source(p,row);return p
    t=p.with_suffix(p.suffix+".part")
    for i in range(4):
        try:
            with urlopen(row["bytes_url"],timeout=120) as u,t.open("wb") as f:shutil.copyfileobj(u,f,1024*1024)
            verifier.verify_source(t,row);t.replace(p);return p
        except Exception:
            if i==3:raise
            time.sleep(i+1)

def physical_picks(names):
    lookup={}
    for n in names:
        if n.casefold() in lookup:raise ValueError("Duplicate channel name")
        lookup[n.casefold()]=n
    if any(c.casefold() not in lookup for c in CHANNELS):raise ValueError("Missing physical electrode")
    return [lookup[c.casefold()] for c in CHANNELS]

def window_features(x,rate=250):
    if rate!=250 or x.ndim!=2 or x.shape[0]!=len(CHANNELS):raise ValueError("Unexpected signal shape/rate")
    width=2*rate;start=np.arange(0,x.shape[1]-width+1,rate//2);end=start/rate+2.
    if len(end)<8:raise ValueError("Insufficient timeline")
    features=[];good=[]
    for z in np.array_split(start,max(1,math.ceil(len(start)/64))):
        w=np.stack([x[:,i:i+width] for i in z])
        q=np.isfinite(w).all((1,2))&(np.ptp(w,axis=-1).max(1)<=300)&(np.std(w,axis=-1).min(1)>=.05)
        v=np.full((len(w),4*(2*len(CHANNELS)+2*len(PAIRS))),np.nan)
        if q.any():
            a=w[q]-w[q].mean(axis=1,keepdims=True)
            v[q]=old.features(a,rate,CHANNELS,PAIRS)
        features.append(v);good.append(q)
    return dict(x=np.concatenate(features).astype(np.float32),ok=np.concatenate(good),end=end)

def net_labels(end,events):
    if set(e["trial_type"] for e in events)!={"right_hand","rest"}:raise ValueError("NET label mismatch")
    for i,e in enumerate(events):
        dur=float(e["duration"]);on=float(e["onset"])
        # A terminal annotation can be truncated by the recording boundary.
        # Retain its actual duration, never pad it to the nominal five seconds.
        clipped=i==len(events)-1 and 4.5<=dur<5 and abs(on+dur-end[-1])<=.5
        if (abs(dur-5)>1e-4 and not clipped) or abs(float(e["sample"])/250-on)>.005:raise ValueError("NET timing")
    y,trial,on=prev.event_labels(end,events,{"rest":0,"right_hand":3},2.)
    if len(events)<25 or len(events)>32:raise ValueError("Unexpected NET trial count")
    return y,trial,on

def rest_segments(annotations,n,rate=250):
    # EEGLAB original source retains markers S111/S131/S151 and boundary.
    wanted=("S111","S131","S151");found={}
    for onset,desc in annotations:
        key="".join(str(desc).split())
        if key in wanted:
            if key in found:raise ValueError("Duplicate rest onset")
            found[key]=float(onset)
    if set(found)!=set(wanted):raise ValueError("Missing actual rest onset markers")
    out=[]
    for i,k in enumerate(wanted):
        a=found[k];b=a+300.
        if a<0 or b>n/rate+.01 or (i<2 and b>found[wanted[i+1]]+.01):raise ValueError("Rest segment bounds")
        if any(a+.01<float(t)<b-.01 and "boundary" in str(d).lower() for t,d in annotations):raise ValueError("Discontinuous rest epoch")
        out.append((round(a*rate),min(round(b*rate),n)))
    return out

def cache_path(domain,p,day,run):
    return ROOT/"features"/domain/f"{p}_{day}_{run}.npz"

def prepare(domain,p,day,run,rows):
    dest=cache_path(domain,p,day,run);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.with_suffix(".json").exists():return load(domain,p,day,run,rows)
    f=[fetch(domain,r) for r in rows]
    import mne
    if domain=="net":
        meta=json.loads(f[1].read_text());chs={r["name"]:r for r in prev.read_tsv(f[2])}
        picks=physical_picks(chs)
        if any(chs[k]["type"]!="EEG" or chs[k].get("status","good")!="good" for k in picks):raise ValueError("NET bad/missing channels")
        raw=mne.io.read_raw_edf(f[0],include=picks,preload=False,verbose="ERROR")
    else:
        meta=json.loads(f[2].read_text());raw=mne.io.read_raw_eeglab(f[0],preload=False,verbose="ERROR")
        picks=physical_picks(raw.ch_names)
    try:
        if abs(raw.info["sfreq"]-250)>.01 or abs(float(meta["SamplingFrequency"])-250)>.01:raise ValueError("Sample rate mismatch")
        x=raw.get_data(picks=picks)*1e6
        annotations=list(zip(raw.annotations.onset,raw.annotations.description))
    finally:raw.close()
    data={}
    if domain=="net":
        v=window_features(x);y,tr,on=net_labels(v["end"],prev.read_tsv(f[3]));data.update(v,y=y,trial=tr,on=on)
    else:
        for i,(a,b) in enumerate(rest_segments(annotations,x.shape[1])):
            v=window_features(x[:,a:b]);end=v["end"]
            v.update(y=np.zeros(len(end),int),trial=(end//10).astype(int),on=np.zeros(len(end)))
            data.update({f"{k}{i}":val for k,val in v.items()})
    tmp=dest.with_suffix(".part.npz");np.savez_compressed(tmp,**data);tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(schema=SCHEMA,domain=domain,person=p,day=day,run=run,source=rows,sha256=cho.hashfile(dest)))+"\n")
    return load(domain,p,day,run,rows)

def load(domain,p,day,run,rows):
    dest=cache_path(domain,p,day,run);meta=json.loads(dest.with_suffix(".json").read_text())
    if meta!=dict(schema=SCHEMA,domain=domain,person=p,day=day,run=run,source=rows,sha256=cho.hashfile(dest)):raise ValueError("Cache provenance")
    with np.load(dest,allow_pickle=False) as z:
        rr=[{k:z[k] for k in ("x","ok","end","y","trial","on")}] if domain=="net" else [{k:z[f"{k}{i}"] for k in ("x","ok","end","y","trial","on")} for i in range(3)]
    for i,r in enumerate(rr):
        n=len(r["end"])
        if r["x"].shape!=(n,4*(2*len(CHANNELS)+2*len(PAIRS))) or any(r[k].shape!=(n,) for k in ("ok","y","trial","on")) or not np.allclose(np.diff(r["end"]),.5) or not np.isfinite(r["x"][r["ok"]]).all():raise ValueError("Bad cache")
        r.update(domain=domain,person=p,session=day if domain=="net" else str(i),task=run if domain=="net" else f"segment{i}")
    return rr

def acquire(domain,workers=16):
    spec=sources(domain)
    with ThreadPoolExecutor(workers) as ex:
        for i,q in enumerate(as_completed([ex.submit(fetch,domain,r) for rows in spec.values() for r in rows]),1):
            q.result()
            if i%40==0:print(domain,"verified",i,flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i,q in enumerate(as_completed([ex.submit(prepare,domain,*k,v) for k,v in spec.items()]),1):
            q.result()
            if i%10==0 or i==len(spec):print(domain,"features",i,len(spec),flush=True)

def records(domain):
    return [r for k,s in sources(domain).items() for r in load(domain,*k,s)]

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("domain",choices=RELEASE);p.add_argument("--workers",type=int,default=16);a=p.parse_args();acquire(a.domain,a.workers)
