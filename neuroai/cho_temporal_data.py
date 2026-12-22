"""Acquire and validate a new independent Cho2017 cross-dataset cohort.

NEMAR nm000245 v1.0.2 BIDS. Only the nine matching EEG channels, cue
segments and preceding cue-free gaps are used; never access questionnaires.
Gaps are an idle proxy, not verified absence of internal motor intention.
Raw files and derived covariances stay in private cache.
"""
import argparse,csv,hashlib,json,shutil,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
from . import cross_day as cd

URL="https://data.nemar.org/nm000245/v1.0.2/"
AUDIT=tuple(range(1,43))
TEST=tuple(range(43,53))
PEOPLE=AUDIT+TEST
CACHE=Path("data/cho_v33_cache")
RELATIVE_CACHE=Path("data/cho_v33_relative_cache")
SCHEMA="cho2017-nine-bandcov-v1"
FS=512
WIN=768
PREFIX=60*FS
SUFFIXES=("_events.tsv","_events.json","_channels.tsv","_eeg.json","_eeg.bdf")

def prefix(p):
    if p not in PEOPLE:raise ValueError("Unknown cohort identity")
    return f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-0"

def hashfile(p,algorithm="sha256"):
    h=hashlib.new(algorithm)
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def manifest(cache):
    path=cache/"pinned_manifest.json"
    if not path.exists():
        with urlopen(URL+"manifest.json",timeout=60) as r:rows=json.load(r)
        selected=[r for r in rows if r["path"] in {prefix(p)+s for p in PEOPLE for s in SUFFIXES}]
        if len(selected)!=len(PEOPLE)*len(SUFFIXES):raise ValueError("Incomplete pinned source manifest")
        path.write_text(json.dumps(selected,indent=2))
    rows=json.loads(path.read_text())
    expected={prefix(p)+s for p in PEOPLE for s in SUFFIXES}
    if len(rows)!=len(expected) or {r["path"] for r in rows}!=expected or any(r["bytes_url"]!=URL+r["path"] for r in rows):
        raise ValueError("Unexpected pinned manifest identities")
    return {r["path"]:r for r in rows}

def verify(p,row):
    if p.stat().st_size!=row["size"]:raise ValueError("Source size mismatch")
    alg=row["checksum_algorithm"]
    if alg=="sha256":h=hashfile(p)
    elif alg=="git":
        b=p.read_bytes();h=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
    else:raise ValueError("Unexpected source hash algorithm")
    if h!=row["checksum"]:raise ValueError("Source checksum mismatch")

def labels(path):
    with path.open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f,delimiter="\t"))
    out=[]
    for r in rows:
        c={"left_hand":1,"right_hand":2}.get(r["trial_type"])
        if c is None or int(r["value"])!=c or abs(float(r["duration"])-3)>1e-6:
            raise ValueError("Unexpected BIDS cue label or duration")
        sample=int(r["sample"])
        if abs(sample-float(r["onset"])*FS)>1 or (out and sample<out[-1][0]+3*FS):
            raise ValueError("Incorrect event timing")
        out.append((sample,c))
    if not {c for _,c in out}=={1,2}:raise ValueError("Missing hand class")
    return out

def starts(events,n):
    """One nonoverlapping two-window cue and one preceding no-cue proxy.

    Cho uses a 3 s cue, unlike OpenBMI's 4 s cue. Never extend beyond cue
    or across another cue; reserve first 60 seconds for unlabeled reference.
    """
    out=[];end=0
    for i,(sample,c) in enumerate(events):
        if sample<0 or sample+2*WIN>n:raise ValueError("Cue out of recording")
        if sample-2*WIN>=max(PREFIX,end):out.append((i,0,(sample-2*WIN,sample-WIN)))
        if sample>=PREFIX:out.append((i,c,(sample,sample+WIN)))
        end=sample+2*WIN
    return out

def windows(x,start):
    a=np.stack([x[:,s:s+WIN] for s in start])
    if a.shape[1:]!=(cd.N,WIN):raise ValueError("Incomplete window")
    ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=-1).max(1)<=300)&(np.std(a,axis=-1).min(1)>=.1)
    c=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
    if ok.any():c[ok]=cd.covariance(resample_poly(a[ok],125,256,axis=-1))
    return c,ok

def relative_scale(x):
    """Research-only dimensionless quality comparison using preceding prefix.

    This does not certify physical microvolt amplitude. No cue labels used.
    """
    a=np.stack([x[:,s:s+WIN] for s in range(0,PREFIX,WIN)])
    good=np.isfinite(a).all((1,2))
    if good.sum()<30:return None
    scale=float(np.median(np.ptp(a[good],axis=-1).max(1)))
    return scale if np.isfinite(scale) and scale>0 else None

def extract(root,p,relative=False):
    import mne
    path=root/prefix(p)
    meta=json.loads(Path(str(path)+"_eeg.json").read_text())
    if meta["SamplingFrequency"]!=FS or "kinesthetic finger movements" not in meta["Instructions"]:
        raise ValueError("Unexpected protocol metadata")
    with Path(str(path)+"_channels.tsv").open(encoding="utf-8-sig") as f:
        ch={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(k not in ch or ch[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Missing common channels")
    # A marked bad channel disables all outputs; preserve protocol denominators.
    channel_ok=all(ch[k]["status"]=="good" for k in cd.CHANNELS)
    raw=mne.io.read_raw_bdf(str(path)+"_eeg.bdf",include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=FS or abs(raw.n_times/FS-meta["RecordingDuration"])>2:
            raise ValueError("Recording length mismatch")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    scale=relative_scale(x) if relative else None
    if relative:
        if scale is None:channel_ok=False
        else:x=x*(100./scale)
    pc,pg=windows(x,list(range(0,PREFIX,WIN)))
    pg&=channel_ok
    support=int(pg.sum())>=30
    ref=cd.reference(pc[pg]) if support else np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    events=labels(Path(str(path)+"_events.tsv"));z=starts(events,x.shape[-1])
    if not z:raise ValueError("No scored segments")
    c,ok=windows(x,[s for _,_,pair in z for s in pair]);c=c.reshape(-1,2,len(cd.BANDS),cd.N,cd.N)
    ok=ok.reshape(-1,2).all(1)&channel_ok
    return dict(p=p,c=c,y=np.array([c for _,c,_ in z]),trial=np.array([t for t,_,_ in z]),ok=ok,ref=ref,
                ref_ok=support,prefix_good=int(pg.sum()),n_samples=x.shape[-1])

def paths(cache,p):
    a=cache/f"cho-{p:02d}";return a.with_suffix(".npz"),a.with_suffix(".json")

def load(cache,p,rows=None,relative=False):
    if rows is None:rows=manifest(cache)
    a,b=paths(cache,p);m=json.loads(b.read_text())
    expected=[rows[prefix(p)+s] for s in SUFFIXES]
    if m["schema"]!=(SCHEMA+"-relative" if relative else SCHEMA) or m["sha256"]!=hashfile(a) or m["source"]!=expected:raise ValueError("Cache provenance mismatch")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if int(z["p"])!=p:raise ValueError("Cache identity mismatch")
    z["p"]=p;z["ref_ok"]=bool(z["ref_ok"]);z["prefix_good"]=int(z["prefix_good"]);z["n_samples"]=int(z["n_samples"])
    return z

def fetch(cache,p,rows,relative=False):
    a,b=paths(cache,p)
    if a.exists() and b.exists():load(cache,p,rows,relative);return
    root=cache/"temporary_raw";expected=[rows[prefix(p)+s] for s in SUFFIXES]
    for row in expected:
        f=root/row["path"];f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            for attempt in range(4):
                try:
                    tmp=f.with_suffix(f.suffix+".part")
                    with urlopen(row["bytes_url"],timeout=120) as r,tmp.open("wb") as dest:shutil.copyfileobj(r,dest,1024*1024)
                    verify(tmp,row);tmp.replace(f);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2+attempt)
        verify(f,row)
    z=extract(root,p,relative)
    tmp=a.with_suffix(".part.npz");np.savez_compressed(tmp,**z);tmp.replace(a)
    tmp=b.with_suffix(".part.json");tmp.write_text(json.dumps(dict(schema=SCHEMA+"-relative" if relative else SCHEMA,sha256=hashfile(a),source=expected)));tmp.replace(b)
    load(cache,p,rows,relative)
    for row in expected:(root/row["path"]).unlink()

def acquire(cache=CACHE,workers=12,relative=False):
    cache.mkdir(parents=True,exist_ok=True);rows=manifest(cache);fail=[];done=0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={ex.submit(fetch,cache,p,rows,relative):p for p in PEOPLE}
        for f in as_completed(jobs):
            try:f.result();done+=1;print(f"Verified recording {done}/{len(PEOPLE)}",flush=True)
            except Exception as e:fail.append((jobs[f],str(e)));print("Acquisition failed",jobs[f],type(e).__name__,str(e),flush=True)
    if fail:raise RuntimeError(f"Failed pinned cohort acquisitions: {fail}")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=12);p.add_argument("--relative-diagnostic",action="store_true");a=p.parse_args();acquire(RELATIVE_CACHE if a.relative_diagnostic and a.cache==CACHE else a.cache,a.workers,a.relative_diagnostic)
if __name__=="__main__":main()
