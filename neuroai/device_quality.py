"""Separate physical quality, label-free reference calibration, and research masks.

Raw amplitudes remain in microvolts. A dimensionless calibrated mask can refine
a research analysis but cannot override the physical veto or authorize commands.
"""
from pathlib import Path
import argparse, json, shutil, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import urlopen
import numpy as np
from . import cho_temporal_data as cho
from . import cross_day as cd

CACHE=Path("data/cho_v34_quality_cache")
SCHEMA="cho2017-prefix-channel-quality-v1"
MIN=30

def measures(w):
    w=np.asarray(w,float)
    if w.ndim!=3 or w.shape[1]!=cd.N or w.shape[2]<2:
        raise ValueError("Expected complete channel windows")
    finite=np.isfinite(w).all((1,2))
    # Invalid samples are explicitly vetoed, never filled for scoring.
    z=np.where(np.isfinite(w),w,0.)
    return np.ptp(z,axis=-1),np.std(z,axis=-1),finite

def calibrate(prefix):
    pp,sd,valid=measures(prefix)
    # Each complete prefix window has no evaluation labels. Reject flat windows.
    valid &= (pp>0).all(1)&(sd>0).all(1)
    if valid.sum()<MIN:return None
    p=np.median(pp[valid],0);s=np.median(sd[valid],0)
    # Shared robust excursion limit on per-channel reference-normalized amplitude.
    ratios=(pp[valid]/p).max(1)
    limit=float(np.clip(np.quantile(ratios,.95)+.5,1.5,3.))
    return dict(p2p=p,std=s,limit=limit,valid=int(valid.sum()))

def assess(w,profile):
    pp,sd,finite=measures(w)
    physical=finite&(pp.max(1)<=300.)&(sd.min(1)>=.1)
    relative=np.zeros(len(w),bool)
    if profile is not None:
        relative=finite&((pp/profile["p2p"]).max(1)<=profile["limit"])&((sd/profile["std"]).min(1)>=.05)
    return physical,relative

def segments(x,starts):
    a=np.stack([x[:,s:s+cho.WIN] for s in starts])
    if a.shape[1:]!=(cd.N,cho.WIN):raise ValueError("Incomplete window")
    return a

def extract(root,p):
    import mne
    from csv import DictReader
    path=root/cho.prefix(p)
    meta=json.loads(Path(str(path)+"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=cho.FS or "kinesthetic finger movements" not in meta["Instructions"]:raise ValueError("Wrong acquisition protocol")
    with Path(str(path)+"_channels.tsv").open(encoding="utf-8-sig") as f:
        ch={r["name"]:r for r in DictReader(f,delimiter="\t")}
    if any(k not in ch or ch[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Missing matching channels")
    channel_ok=all(ch[k]["status"]=="good" for k in cd.CHANNELS)
    raw=mne.io.read_raw_bdf(str(path)+"_eeg.bdf",include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=cho.FS or abs(raw.n_times/cho.FS-meta["RecordingDuration"])>2:raise ValueError("Recording length mismatch")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    prefix=segments(x,list(range(0,cho.PREFIX,cho.WIN)))
    profile=calibrate(prefix) if channel_ok else None
    scalar=cho.relative_scale(x)
    ph0,re0=assess(prefix,profile)
    events=cho.labels(Path(str(path)+"_events.tsv"));z=cho.starts(events,x.shape[-1])
    ph=[];re=[];prior=[]
    for i in range(0,len(z),64):
        a=segments(x,[s for _,_,pair in z[i:i+64] for s in pair])
        q,r=assess(a,profile);ph.extend(q.reshape(-1,2).all(1));re.extend(r.reshape(-1,2).all(1))
        if scalar is None:prior.extend(np.zeros(len(q)//2,bool))
        else:
            q,_=assess(a*(100./scalar),None);prior.extend(q.reshape(-1,2).all(1))
    return dict(p=p,y=np.array([y for _,y,_ in z]),trial=np.array([t for t,_,_ in z]),
                physical=np.array(ph,bool)&channel_ok,relative=np.array(re,bool)&channel_ok,
                prior_relative=np.array(prior,bool)&channel_ok,prefix_physical=int(ph0.sum()) if channel_ok else 0,
                prefix_relative=int(re0.sum()) if channel_ok else 0,profile_ok=profile is not None,
                scale=float(scalar) if scalar is not None else np.nan,
                channel_p2p=profile["p2p"] if profile is not None else np.full(cd.N,np.nan),
                channel_std=profile["std"] if profile is not None else np.full(cd.N,np.nan),
                limit=profile["limit"] if profile is not None else np.nan)

def paths(cache,p):
    return cache/f"quality-{p:02d}.npz",cache/f"quality-{p:02d}.json"

def load(cache,p,rows=None):
    rows=cho.manifest(cache) if rows is None else rows
    a,b=paths(cache,p);m=json.loads(b.read_text())
    if m!=dict(schema=SCHEMA,sha256=cho.hashfile(a),source=[rows[cho.prefix(p)+s] for s in cho.SUFFIXES]):raise ValueError("Quality cache provenance mismatch")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if int(z["p"])!=p:raise ValueError("Quality identity mismatch")
    return z

def fetch(cache,p,rows):
    a,b=paths(cache,p)
    if a.exists() and b.exists():load(cache,p,rows);return
    root=cache/"temporary_raw";selected=[rows[cho.prefix(p)+s] for s in cho.SUFFIXES]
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

def acquire(cache=CACHE,workers=12):
    cache.mkdir(parents=True,exist_ok=True);rows=cho.manifest(cache);fail=[]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={ex.submit(fetch,cache,p,rows):p for p in cho.PEOPLE}
        for i,f in enumerate(as_completed(jobs),1):
            try:f.result();print(f"Verified quality record {i}/{len(jobs)}",flush=True)
            except Exception as e:fail.append((jobs[f],str(e)));print("Failed quality record",jobs[f],str(e),flush=True)
    if fail:raise RuntimeError(f"Quality acquisition failures: {fail}")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=12);a=p.parse_args();acquire(a.cache,a.workers)
if __name__=="__main__":main()
