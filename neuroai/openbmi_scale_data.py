"""Bounded-disk, resumable OpenBMI data acquisition for v3.0.

Only public BIDS recordings in pinned NEMAR release. The local feature caches
are not committed. Each full BDF is hashed before extraction; only temporary
downloads created by this script are removed after successful cache write.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import numpy as np
from . import cross_day as cd
from . import openbmi_benchmark as ob

DONOR=(1,2,3,4)
DEV=tuple(range(5,13))
AUDIT=tuple(range(13,49))
TEST=tuple(range(49,55))
JOBS=tuple((p,d) for p in range(1,55) for d in ((1,) if p in DONOR else (1,2)))
CACHE=Path("data/openbmi_v30_cache")
REPORT=Path("reports/v3.0.0")
SCHEMA=1
OLD_MANIFEST=Path("benchmarks/v2.9.0/openbmi_manifest.json")
NEW_MANIFEST=Path("benchmarks/v3.0.0/openbmi_manifest.json")

def digest_rows(path):
    if not path.exists():return {}
    return {r["url"]:(r["bytes"],r["sha256"]) for r in json.loads(path.read_text())}

def paths(cache,p,d):
    base=cache/f"sub-{p:02d}-day-{d}"
    return base.with_suffix(".npz"),base.with_suffix(".json")

def verify(rows,expected):
    for r in rows:
        if r["url"] in expected and (r["bytes"],r["sha256"])!=expected[r["url"]]:
            raise ValueError(f"Source digest mismatch {r['url']}")

def load_cache(cache,p,d,expected=None):
    data,meta=paths(cache,p,d)
    if not data.exists() or not meta.exists():raise FileNotFoundError(data)
    info=json.loads(meta.read_text())
    if info["schema"]!=SCHEMA or info["sha256"]!=ob.sha(data):raise ValueError("Invalid feature cache checksum/schema")
    rows=info["manifest"]
    if [(r["subject"],r["day"],r["url"]) for r in rows]!=[(p,d,ob.URL+ob.prefix(p,d)+s) for s in ob.SUFFIXES]:raise ValueError("Cache source identity mismatch")
    verify(rows,expected or {})
    with np.load(data,allow_pickle=False) as blob:
        z={k:blob[k] for k in blob.files}
    for k in ("p","day","prefix_good","n_samples"):z[k]=int(z[k])
    z["ref_ok"]=bool(z["ref_ok"])
    if z["p"]!=p or z["day"]!=d:raise ValueError("Cache identity mismatch")
    return z,rows

def inspect_windows(x,starts):
    """Compute non-exclusive raw quality flags and RMS for each native window."""
    flags=[]; rms=[]
    for s in starts:
        v=x[:,s:s+1500];finite=np.isfinite(v).all()
        flag=(not finite, bool(finite and np.ptp(v,axis=-1).max()>300.), bool(finite and np.std(v,axis=-1).min()<.1))
        flags.append(flag)
        rms.append(float(np.median(np.std(v,axis=-1))) if finite else 0.)
    return np.asarray(flags,bool),np.asarray(rms,float)

def extract(root,p,d,resolve=ob.dest):
    import mne
    path=resolve(root,p,d,"_eeg.bdf")
    meta=json.loads(resolve(root,p,d,"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=1000. or "black fixation cross" not in meta["Instructions"]:raise ValueError("Unverified protocol")
    with resolve(root,p,d,"_channels.tsv").open(encoding="utf-8-sig") as f:
        channels={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(ch not in channels or channels[ch]["type"]!="EEG" or channels[ch]["status"]!="good" for ch in cd.CHANNELS):raise ValueError("Required EEG channels absent or bad")
    raw=mne.io.read_raw_bdf(path,include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=1000 or abs(raw.n_times/1000-meta["RecordingDuration"])>2:raise ValueError("BDF sample count mismatch")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    prefix=list(range(0,60000,1500));pc,pg=cd.windows(x,prefix);pf,pr=inspect_windows(x,prefix)
    if not np.array_equal(pg,~pf.any(1)):raise ValueError("Quality flag mismatch")
    ref_ok=int(pg.sum())>=30
    ref=cd.reference(pc[pg]) if ref_ok else np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    segments=[];prev=0
    for t,(sample,label) in enumerate(ob.events(resolve(root,p,d,"_events.tsv"))):
        imagery,fix=cd.segment_starts(sample,prev,x.shape[-1]);prev=sample+4000
        if imagery is not None:segments.append((t,label,imagery))
        if fix is not None:segments.append((t,0,fix))
    starts=[i for _,_,pair in segments for i in pair]
    c,good=cd.windows(x,starts);flags,_=inspect_windows(x,starts)
    if not np.array_equal(good,~flags.any(1)):raise ValueError("Quality flag mismatch")
    c=c.reshape(-1,2,*c.shape[1:]);good=good.reshape(-1,2).all(1)
    flags=flags.reshape(-1,2,3).any(1)
    return dict(p=p,day=d,c=c,ok=good,y=np.array([v for _,v,_ in segments]),trial=np.array([t for t,_,_ in segments]),ref=ref,prefix_good=int(pg.sum()),ref_ok=ref_ok,n_samples=x.shape[-1],
                prefix_rms=float(np.median(pr[pg])) if pg.any() else 0.,prefix_flags=pf.sum(0),flags=flags)

def fetch_one(cache,p,d,expected):
    data,meta=paths(cache,p,d)
    if data.exists() and meta.exists():return load_cache(cache,p,d,expected)[1]
    root=cache/"temporary_raw"
    rows=ob.obtain(root,p,d)
    # Keep published manifests portable, never store environment-specific paths.
    rows=[{k:v for k,v in r.items() if k!="path"} for r in rows]
    verify(rows,expected)
    z=extract(root,p,d)
    tmp=data.with_suffix(".part.npz")
    np.savez_compressed(tmp,**z);tmp.replace(data)
    inf={"schema":SCHEMA,"sha256":ob.sha(data),"manifest":rows}
    tmpmeta=meta.with_suffix(".part.json");tmpmeta.write_text(json.dumps(inf));tmpmeta.replace(meta)
    load_cache(cache,p,d,expected)
    # This directory is solely owned by this downloader; only this job's five
    # acquired files are removed, after successful verified feature caching.
    for s in ob.SUFFIXES:ob.dest(root,p,d,s).unlink()
    return rows

def acquire(cache,workers,jobs=JOBS):
    cache.mkdir(parents=True,exist_ok=True)
    expected={**digest_rows(OLD_MANIFEST),**digest_rows(NEW_MANIFEST)}
    failures=[];done=0;t=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        futures={pool.submit(fetch_one,cache,p,d,expected):(p,d) for p,d in jobs}
        for f in as_completed(futures):
            p,d=futures[f]
            try:
                rows=f.result();done+=1
                print(f"OK {p:02d} day{d} {done}/{len(jobs)} {sum(r['bytes'] for r in rows)/1e6:.1f} MB {time.monotonic()-t:.1f}s",flush=True)
            except Exception as e:
                failures.append((p,d,str(e)));print(f"FAIL {p:02d} day{d} {type(e).__name__}: {e}",flush=True)
    if failures:raise RuntimeError(f"{len(failures)} recordings failed: {failures}")
    print("ALL COMPLETE",done,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=12);a=p.parse_args();acquire(a.cache,a.workers)

if __name__=="__main__":main()
