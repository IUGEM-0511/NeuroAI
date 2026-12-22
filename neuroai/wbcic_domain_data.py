"""New WBCIC-SHU three-class cohort, first session only, pinned BIDS.

No explicit rest class: pre-cue no-cue windows are a separately disclosed
idle proxy. Foot-hooking is an out-of-scope movement, never a rest label.
No evaluation labels enter reference estimation or fitting.
"""
import argparse,csv,json,shutil,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
from . import cho_temporal_data as cho
from . import cross_day as cd
from . import device_quality as dq

URL="https://data.nemar.org/nm001382/v1.0.0/"
CACHE=Path("data/wbcic_v36_cache");SCHEMA="wbcic-shu-3c-session1-nine-v1"
AUDIT=tuple(range(1,9));TEST=(9,10,11);PEOPLE=AUDIT+TEST
FS=1000;WIN=1500;PREFIX=60*FS
LABELS={"left_hand_grasping":1,"right_hand_grasping":2,"foot_hooking":3}
SUFFIXES=("_channels.tsv","_eeg.json","_events.tsv","_eeg.bdf")

def prefix(p):
    if p not in PEOPLE:raise ValueError("Unknown subject")
    name=f"sub-3C{p:03d}"
    return f"{name}/ses-01/eeg/{name}_ses-01_task-motorimagery"

def manifest(cache):
    path=cache/"pinned_manifest.json";expected={prefix(p)+s for p in PEOPLE for s in SUFFIXES}
    if not path.exists():
        with urlopen(URL+"manifest.json",timeout=60) as r:rows=[v for v in json.load(r) if v["path"] in expected]
        path.write_text(json.dumps(rows,indent=2))
    rows=json.loads(path.read_text())
    if len(rows)!=len(expected) or {v["path"] for v in rows}!=expected or any(v["bytes_url"]!=URL+v["path"] for v in rows):raise ValueError("Incorrect pinned manifest")
    return {v["path"]:v for v in rows}

def labels(path,n):
    out=[];end=0
    with path.open(encoding="utf-8-sig") as f:
        for i,r in enumerate(csv.DictReader(f,delimiter="\t")):
            s=int(round(float(r["onset"])*FS));dur=float(r["duration"]);kind=r["trial_type"]
            if s<0 or s<end or s+int(round(dur*FS))>n:raise ValueError("Overlapping or invalid annotation")
            if kind not in LABELS:
                # Block markers and other events forbid a crossing no-cue window.
                end=s+int(round(dur*FS));continue
            y=LABELS[kind]
            if int(r["value"])!=y or abs(dur-4)>1e-6:raise ValueError("Unexpected cue")
            if s-2*WIN>=max(PREFIX,end):out.append((i,0,(s-2*WIN,s-WIN)))
            if s+FS//2>=PREFIX:out.append((i,y,(s+FS//2,s+FS//2+WIN)))
            end=s+4*FS
    if not {1,2,3}.issubset({v[1] for v in out}):raise ValueError("Missing task class")
    return out

def chunks(x,starts):
    a=np.stack([x[:,s:s+WIN] for s in starts])
    if a.shape[1:]!=(cd.N,WIN):raise ValueError("Incomplete window")
    return a

def cov(a,mask):
    out=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
    if mask.any():out[mask]=cd.covariance(resample_poly(a[mask],1,4,axis=-1))
    return out

def extract(root,p):
    import mne
    path=root/prefix(p);meta=json.loads(Path(str(path)+"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=FS or "Three-class motor imagery" not in meta["TaskDescription"]:raise ValueError("Unexpected acquisition")
    with Path(str(path)+"_channels.tsv").open(encoding="utf-8-sig") as f:ch={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(k not in ch or ch[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Missing shared EEG channels")
    good=all(ch[k]["status"]=="good" for k in cd.CHANNELS)
    raw=mne.io.read_raw_bdf(str(path)+"_eeg.bdf",include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=FS or abs(raw.n_times/FS-meta["RecordingDuration"])>2:raise ValueError("Invalid length")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    pre=chunks(x,range(0,PREFIX,WIN));profile=dq.calibrate(pre) if good else None
    ph,re=dq.assess(pre,profile);ph&=good;re&=good
    ps=int(ph.sum())>=30;rs=int(re.sum())>=30
    eye=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    ref=cd.reference(cov(pre,ph)[ph]) if ps else eye
    rr=cd.reference(cov(pre,re)[re]) if rs else eye
    events=labels(Path(str(path)+"_events.tsv"),x.shape[-1])
    cc=[];pp=[];qq=[]
    for i in range(0,len(events),64):
        a=chunks(x,[s for _,_,pair in events[i:i+64] for s in pair])
        m,r=dq.assess(a,profile);m&=good;r&=good
        cc.append(cov(a,m|r).reshape(-1,2,len(cd.BANDS),cd.N,cd.N))
        pp.append(m.reshape(-1,2).all(1));qq.append(r.reshape(-1,2).all(1))
    return dict(p=p,c=np.concatenate(cc),y=np.array([y for _,y,_ in events]),trial=np.array([i for i,_,_ in events]),
                ok=np.concatenate(pp),relative=np.concatenate(qq),ref=ref,ref_ok=ps,relative_ref=rr,relative_ref_ok=rs,
                prefix_good=int(ph.sum()),relative_prefix_good=int(re.sum()),n_samples=x.shape[-1])

def paths(cache,p):return cache/f"wbcic-{p:02d}.npz",cache/f"wbcic-{p:02d}.json"

def load(cache,p,rows=None,relative=False):
    rows=manifest(cache) if rows is None else rows;a,b=paths(cache,p)
    m=json.loads(b.read_text())
    if m!=dict(schema=SCHEMA,sha256=cho.hashfile(a),source=[rows[prefix(p)+s] for s in SUFFIXES]):raise ValueError("Cache provenance mismatch")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if int(z["p"])!=p:raise ValueError("Wrong cache participant")
    z["p"]=p;z["ref_ok"]=bool(z["ref_ok"])
    if relative:z["ok"]=z["relative"];z["ref"]=z["relative_ref"];z["ref_ok"]=bool(z["relative_ref_ok"])
    if not z["ref_ok"]:z["ok"]=np.zeros_like(z["ok"])
    return z

def fetch(cache,p,rows):
    a,b=paths(cache,p)
    if a.exists() and b.exists():load(cache,p,rows);return
    selected=[rows[prefix(p)+s] for s in SUFFIXES];root=cache/"temporary_raw"
    for row in selected:
        f=root/row["path"];f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            for attempt in range(4):
                try:
                    tmp=f.with_suffix(f.suffix+".part")
                    with urlopen(row["bytes_url"],timeout=120) as r,tmp.open("wb") as w:shutil.copyfileobj(r,w,1024*1024)
                    cho.verify(tmp,row);tmp.replace(f);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2+attempt)
        cho.verify(f,row)
    z=extract(root,p);tmp=a.with_suffix(".part.npz");np.savez_compressed(tmp,**z);tmp.replace(a)
    tmp=b.with_suffix(".part.json");tmp.write_text(json.dumps(dict(schema=SCHEMA,sha256=cho.hashfile(a),source=selected)));tmp.replace(b)
    load(cache,p,rows)
    for row in selected:(root/row["path"]).unlink()

def acquire(cache=CACHE,workers=8):
    cache.mkdir(parents=True,exist_ok=True);rows=manifest(cache);fail=[]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={ex.submit(fetch,cache,p,rows):p for p in PEOPLE}
        for i,f in enumerate(as_completed(jobs),1):
            try:f.result();print(f"Verified new record {i}/{len(jobs)}",flush=True)
            except Exception as e:fail.append((jobs[f],str(e)));print("Failure",jobs[f],str(e),flush=True)
    if fail:raise RuntimeError(f"Acquisition failure: {fail}")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=8);a=p.parse_args();acquire(a.cache,a.workers)
if __name__=="__main__":main()
