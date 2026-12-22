"""Pinned Weibo2014 external dataset, three in-scope tasks and OOD challenges.

The NEMAR derivative is already bandpass filtered/downsampled; quality checks
refer to observed stored data, not original unfiltered hardware measurements.
Use explicit labeled rest, never assume inter-cue gaps are resting. No target
labels enter source-only fitting, thresholds, or reference calibration.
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

URL="https://data.nemar.org/nm000146/v1.0.3/"
CACHE=Path("data/weibo_v35_cache")
SCHEMA="weibo2014-200hz-nine-channel-v1"
AUDIT=tuple(range(1,8));TEST=(8,9,10);PEOPLE=AUDIT+TEST
FS=200;WIN=300;PREFIX=60*FS
LABELS={"rest":(5,0),"left_hand":(3,1),"right_hand":(6,2),"feet":(1,3),"hands":(2,4),"left_hand_right_foot":(4,5),"right_hand_left_foot":(7,6)}
SUFFIXES=cho.SUFFIXES

def prefix(p):
    if p not in PEOPLE:raise ValueError("Unknown subject")
    return f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-0"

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
            value,y=LABELS[r["trial_type"]];s=int(r["sample"]);dur=float(r["duration"])
            if int(r["value"])!=value or abs(dur-4)>1e-6 or abs(s-float(r["onset"])*FS)>1 or s<end or s+4*FS>n:
                raise ValueError("Invalid cue annotations")
            end=s+4*FS
            # Use 0.5–3.5 s of the annotated 4 s interval; reserve earlier
            # unlabeled reference and never cross adjacent trials.
            if s+FS//2>=PREFIX:out.append((i,y,(s+FS//2,s+FS//2+WIN)))
    if not {0,1,2}.issubset({v[1] for v in out}):raise ValueError("Missing supported task")
    return out

def chunks(x,starts):
    a=np.stack([x[:,s:s+WIN] for s in starts])
    if a.shape[1:]!=(cd.N,WIN):raise ValueError("Incomplete window")
    return a

def cov(a,mask):
    out=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
    if mask.any():out[mask]=cd.covariance(resample_poly(a[mask],5,4,axis=-1))
    return out

def extract(root,p):
    import mne
    path=root/prefix(p);meta=json.loads(Path(str(path)+"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=FS or "bandpass" not in str(meta["SoftwareFilters"]):raise ValueError("Unexpected source protocol")
    with Path(str(path)+"_channels.tsv").open(encoding="utf-8-sig") as f:ch={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(k not in ch or ch[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Missing shared channel")
    good=all(ch[k]["status"]=="good" for k in cd.CHANNELS)
    raw=mne.io.read_raw_bdf(str(path)+"_eeg.bdf",include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=FS or abs(raw.n_times/FS-meta["RecordingDuration"])>2:raise ValueError("Invalid duration")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    pre=chunks(x,range(0,PREFIX,WIN));profile=dq.calibrate(pre) if good else None
    ph,re=dq.assess(pre,profile);ph&=good;re&=good
    # Physical-observed mask and calibrated-relative research mask kept distinct.
    ps=int(ph.sum())>=30;rs=int(re.sum())>=30
    eye=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    ref=cd.reference(cov(pre,ph)[ph]) if ps else eye
    rr=cd.reference(cov(pre,re)[re]) if rs else eye
    events=labels(Path(str(path)+"_events.tsv"),x.shape[-1])
    a=chunks(x,[s for _,_,pair in events for s in pair])
    phys,rel=dq.assess(a,profile);phys&=good;rel&=good
    c=cov(a,phys|rel).reshape(-1,2,len(cd.BANDS),cd.N,cd.N)
    return dict(p=p,c=c,y=np.array([y for _,y,_ in events]),trial=np.array([i for i,_,_ in events]),ok=phys.reshape(-1,2).all(1),
                relative=rel.reshape(-1,2).all(1),ref=ref,ref_ok=ps,relative_ref=rr,relative_ref_ok=rs,prefix_good=int(ph.sum()),relative_prefix_good=int(re.sum()),n_samples=x.shape[-1])

def paths(cache,p):return cache/f"weibo-{p:02d}.npz",cache/f"weibo-{p:02d}.json"

def load(cache,p,rows=None,relative=False):
    rows=manifest(cache) if rows is None else rows;a,b=paths(cache,p)
    m=json.loads(b.read_text())
    if m!=dict(schema=SCHEMA,sha256=cho.hashfile(a),source=[rows[prefix(p)+s] for s in SUFFIXES]):raise ValueError("Cache provenance mismatch")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if int(z["p"])!=p:raise ValueError("Wrong cache identity")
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
    v=extract(root,p);tmp=a.with_suffix(".part.npz");np.savez_compressed(tmp,**v);tmp.replace(a)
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
