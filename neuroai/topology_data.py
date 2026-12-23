"""v4.8 pinned 15-channel covariance features from original Zhou BDF.

Data acquisition is pinned to NEMAR nm000237 v1.1.0. No imputed missing channels.
Each covariance feature is confined to the same complete 1-s window as v4.6.
"""
import argparse,csv,json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import shutil
import numpy as np
from . import delayed_intent_data as d
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/topology_v48")
CHANNELS=("FC3","FC1","FCz","FC2","FC4","C3","C1","Cz","C2","C4","CP3","CP1","CPz","CP2","CP4")
BANDS=((8,12),(12,16),(16,22),(22,30))
N=len(CHANNELS)
TRI=np.triu_indices(N)
SCHEMA="topology-v48-15ch-4band-covariance-v1"
SPLIT={"fit":tuple(range(1,5)),"validation":tuple(range(5,8)),"replay":tuple(range(8,13)),"fresh":tuple(range(13,21))}
# Prior metadata exclusions; all other source validation is preflight only.
EXCLUDED={(2,6,2):"38/unbalanced trials",(10,0,0):"overlapping/incomplete events",(10,4,2):"overlapping events"}
def calibration_day(person):return 1 if person in (17,20) else 0

def records(group=None,dates=None,include_excluded=False):
    for part,people in SPLIT.items():
        if group is not None and part!=group:continue
        for p in people:
            ds=(calibration_day(p),5 if p==20 else 6)+((3,4) if part=="replay" else ())
            for day in sorted(ds):
                if dates is not None and day not in dates:continue
                for run in range(3):
                    if not include_excluded and (p,day,run) in EXCLUDED:continue
                    prefix=f"sub-{p}/ses-{day}/eeg/sub-{p}_ses-{day}_task-imagery_run-{run}"
                    yield part,p,day,run,prefix

def identity(rec,man):
    _,p,j,run,prefix=rec
    return dict(schema=SCHEMA,person=p,date=j,run=run,channels=list(CHANNELS),bands=[list(b) for b in BANDS],
                sources=[man[prefix+s] for s in ("_eeg.bdf","_eeg.json","_channels.tsv","_events.tsv")])

def fetch(row):
    if row["bytes_url"]!=d.BASE["zhou"]+row["path"]:raise ValueError("Unpinned source")
    p=d.ROOT/"zhou"/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    tmp=p.with_suffix(p.suffix+".v48fetch")
    for i,q in enumerate(("","?download=1","?v48=1")):
        try:
            with urlopen(row["bytes_url"]+q,timeout=120) as f,tmp.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(1)

def path(rec):
    _,p,j,run,_=rec
    return ROOT/"features"/f"zhou-{p}-{j}-{run}.npz"

def unpack(x):
    if x.shape[-1]!=len(TRI[0]):raise ValueError("Invalid packed covariance")
    c=np.zeros(x.shape[:-1]+(N,N),dtype=x.dtype)
    c[...,TRI[0],TRI[1]]=x
    c[...,TRI[1],TRI[0]]=x
    return c

def extract(x,fs,starts):
    """Real part of multitaper-like band cross-spectrum (single Hann taper);
    retain absolute band power and full spatial covariance, 5% SPD shrinkage.
    No filter state from other windows, no future samples.
    """
    x=np.asarray(x,float);starts=np.asarray(starts,int)
    if x.ndim!=2 or x.shape[0]!=N or fs!=500:raise ValueError("Montage/rate")
    if (starts<0).any() or (starts+fs>x.shape[1]).any():raise ValueError("Window bounds")
    cov=np.full((len(starts),len(BANDS),len(TRI[0])),np.nan,np.float32)
    good=np.zeros(len(starts),bool);freq=np.fft.rfftfreq(fs,1/fs);taper=np.hanning(fs);eye=np.eye(N)
    for j in range(0,len(starts),128):
        a=np.stack([x[:,s:s+fs] for s in starts[j:j+128]])
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if ok.any():
            v=a[ok];v=v-v.mean(1,keepdims=True);v=v-v.mean(2,keepdims=True)
            f=np.fft.rfft(v*taper,axis=2)/np.sqrt(taper@taper)
            cs=[]
            for lo,hi in BANDS:
                q=f[:,:,(freq>=lo)&(freq<hi)]
                c=np.real(q@np.swapaxes(q.conj(),-1,-2))/q.shape[-1]
                tr=np.trace(c,axis1=-2,axis2=-1)/N
                c=.95*c+.05*np.maximum(tr,1e-8)[:,None,None]*eye
                cs.append(c[:,TRI[0],TRI[1]])
            ix=j+np.flatnonzero(ok);cov[ix]=np.stack(cs,axis=1)
        good[j:j+len(ok)]=ok
    return cov,good

def load(rec,man):
    p=path(rec);meta=json.loads(p.with_suffix(".json").read_text())
    if meta!=dict(identity(rec,man),sha256=hashfile(p)):raise ValueError("Feature provenance")
    with np.load(p,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    q=r["ok"];n=len(q)
    if r["cov"].shape!=(n,len(BANDS),len(TRI[0])) or not np.isfinite(r["cov"][q]).all() or any(r[k].shape!=(n,) for k in ("y","phase","trial","tick")) or np.any(np.diff(r["tick"])<=0):raise ValueError("Feature validation")
    r.update(person=f"zhou-{rec[1]}",domain="zhou",date=rec[2],run=rec[3])
    return r

def prepare(rec,man,download=False):
    import mne
    out=path(rec);out.parent.mkdir(parents=True,exist_ok=True)
    idn=identity(rec,man)
    if out.exists() and out.with_suffix(".json").exists():load(rec,man);return out
    paths=[fetch(r) if download else d.ROOT/"zhou"/r["path"] for r in idn["sources"]]
    for p,r in zip(paths,idn["sources"]):verify_source(p,r)
    eeg=json.loads(paths[1].read_text())
    if eeg["TaskName"]!="imagery" or eeg["SamplingFrequency"]!=500:raise ValueError("Unexpected metadata")
    with paths[2].open(encoding="utf-8-sig",newline="") as f:chs={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(chs.get(c,{}).get("type")!="EEG" or chs[c].get("status")!="good" for c in CHANNELS):raise ValueError("Missing/bad common montage")
    raw=mne.io.read_raw_bdf(paths[0],preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=500:raise ValueError("Sampling mismatch")
        events=d.parse_events(paths[3],"zhou",500,raw.n_times)
        s,y,phase,trial,tick=d.window_plan(events,"zhou",500,raw.n_times)
        c,ok=extract(raw.get_data(picks=list(CHANNELS))*1e6,500,s)
    finally:raw.close()
    tmp=out.with_suffix(".part.npz");np.savez_compressed(tmp,cov=c,ok=ok,y=y,phase=phase,trial=trial,tick=tick)
    tmp.replace(out);out.with_suffix(".json").write_text(json.dumps(dict(idn,sha256=hashfile(out)))+"\n")
    return out

def preflight(man):
    """Only source manifest, exact metadata/class counts, chronology. No model scores."""
    bad={}
    for rec in records():
        _,p,j,run,_=rec
        try:
            rows=identity(rec,man)["sources"]
            paths=[d.ROOT/"zhou"/z["path"] for z in rows[1:]]
            for q,z in zip(paths,rows[1:]):verify_source(q,z)
            d.parse_events(paths[2],"zhou",500,10**9)
            with paths[1].open(encoding="utf-8-sig",newline="") as f:chs={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
            if any(chs.get(c,{}).get("type")!="EEG" or chs[c].get("status")!="good" for c in CHANNELS):raise ValueError("Missing/bad montage")
        except Exception as ex:bad[f"{p}-{j}-{run}"]=str(ex)
    return bad

def main():
    p=argparse.ArgumentParser();p.add_argument("--download",action="store_true");p.add_argument("--workers",type=int,default=4);p.add_argument("--group",choices=list(SPLIT));args=p.parse_args()
    m=d.manifest("zhou")
    failed=[]
    with ThreadPoolExecutor(args.workers) as pool:
        f={pool.submit(prepare,r,m,args.download):r for r in records(args.group)}
        for q in as_completed(f):
            r=f[q]
            try:print("READY",q.result(),flush=True)
            except Exception as ex:
                failed.append(r[1:4]);print("FAIL",r[1:4],repr(ex),flush=True)
    if failed:raise RuntimeError(f"Failed source/feature verification: {failed}")

if __name__=="__main__":main()
