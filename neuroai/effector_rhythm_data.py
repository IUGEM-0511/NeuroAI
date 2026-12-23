"""Pinned v4.9 fine-band EEG features. Source metadata checked before fitting."""
import argparse,csv,json,time,shutil
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from . import topology_data as prev, delayed_intent_data as old
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/rhythm_v49")
BASE={"zhou":old.BASE["zhou"],"wang":"https://data.nemar.org/nm000325/v1.0.0/"}
CHANNELS=prev.CHANNELS
BANDS=tuple((i,i+2) for i in range(6,30,2))
SCHEMA="rhythm-v49-15ch-2hz-power-v1"
PEOPLE={"fit":tuple(range(1,5)),"validation":tuple(range(5,8)),"replay":tuple(range(8,21)),"external":tuple(range(1,16))}
EXCLUDED={(2,6,2):"prior unbalanced events",(10,0,0):"prior overlapping events",(3,4,1):"overlapping trial timing",(4,4,0):"overlapping trial timing"}
def first(p):return prev.calibration_day(p)
def last(p):return 5 if p==20 else 6
def records(group=None):
    for part,pp in PEOPLE.items():
        if group is not None and part!=group:continue
        for p in pp:
            if part=="external":
                for j in (0,1):yield part,"wang",p,j,0,f"sub-{p}/ses-{j}/eeg/sub-{p}_ses-{j}_task-imagery_acq-calib_run-0"
                continue
            dates=(first(p),last(p)) if part=="fit" else (first(p),3,4,last(p))
            for j in dates:
                for k in range(2 if j in (3,4) else 3):
                    if (p,j,k) not in EXCLUDED:
                        yield part,"zhou",p,j,k,f"sub-{p}/ses-{j}/eeg/sub-{p}_ses-{j}_task-imagery_run-{k}"

def manifest(dom):
    if dom=="zhou":return old.manifest(dom)
    p=ROOT/"wang.json";p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urlopen(BASE[dom]+"manifest.json",timeout=60) as f:p.write_bytes(f.read())
    return {r["path"]:r for r in json.loads(p.read_text())}

def rawroot(dom):return old.ROOT/"zhou" if dom=="zhou" else ROOT/"wang"

def identity(rec,m):
    _,dom,p,j,k,prefix=rec
    return dict(schema=SCHEMA,domain=dom,person=p,date=j,run=k,channels=list(CHANNELS),bands=[list(a) for a in BANDS],
      sources=[m[prefix+s] for s in (("_eeg.bdf" if dom=="zhou" else "_eeg.edf"),"_eeg.json","_channels.tsv","_events.tsv")])

def fetch(dom,row):
    if row["bytes_url"]!=BASE[dom]+row["path"]:raise ValueError("Unpinned path")
    p=rawroot(dom)/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    tmp=p.with_suffix(p.suffix+".rhythm-part")
    for i,q in enumerate(("","?download=1","?v49=1")):
        try:
            with urlopen(row["bytes_url"]+q,timeout=120) as f,tmp.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(1)

def parse_wang(path,n):
    """Wang BIDS epochs concatenated: EDGE markers are boundaries, not trials."""
    labels={"left_hand":1,"right_hand":2,"feet":3,"tongue":4};events=[];edges=[]
    with path.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            a=int(r["sample"]);dur=round(float(r["duration"])*256)
            if abs(float(r["onset"])*256-a)>1.1 or a<0 or a>=n:raise ValueError("Unexpected timing")
            if r["trial_type"]=="EDGE boundary":
                if dur!=0:raise ValueError("Boundary duration")
                edges.append(a);continue
            if r["trial_type"] not in labels or dur!=1023 or a+dur>n:raise ValueError("Unexpected Wang event")
            if events and a<events[-1][0]+1023:raise ValueError("Overlapping Wang trials")
            events.append((a,labels[r["trial_type"]]))
    if len(events)!=240 or any(sum(y==c for _,y in events)!=60 for c in (1,2,3,4)):raise ValueError("Expected 240 balanced Wang trials")
    if any(a+1.5*256<=b<a+1023 for a,_ in events for b in edges):raise ValueError("Boundary inside imagery window")
    return events

def wang_windows(events,n):
    # No reliable blank/idle samples: analyze only complete late imagery windows.
    s=[];y=[];ph=[];tid=[];ticks=[];k=0
    for i,(a,c) in enumerate(events):
        for j in range(a+384,a+1023-256+1,64):
            if j+256>n:raise ValueError("Out of recording")
            s.append(j);y.append(c);ph.append(old.LATE);tid.append(i);ticks.append(k);k+=1
        k+=4
    return tuple(np.asarray(z,int) for z in (s,y,ph,tid,ticks))

def extract(x,fs,starts,channels=CHANNELS):
    x=np.asarray(x,float);starts=np.asarray(starts,int)
    if x.ndim!=2 or x.shape[0]!=len(channels) or fs not in (256,500,1000):raise ValueError("Montage/rate")
    if (starts<0).any() or (starts+fs>x.shape[1]).any():raise ValueError("Window bounds")
    feat=np.full((len(starts),len(BANDS),len(channels)),np.nan,np.float32);good=np.zeros(len(starts),bool)
    taper=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    for j in range(0,len(starts),128):
        a=np.stack([x[:,s:s+fs] for s in starts[j:j+128]])
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if ok.any():
            v=a[ok];v=v-v.mean(1,keepdims=True);v=v-v.mean(2,keepdims=True)
            f=np.abs(np.fft.rfft(v*taper,axis=2))**2/(taper@taper)
            z=np.stack([f[:,:,(freq>=lo)&(freq<hi)].mean(2) for lo,hi in BANDS],axis=1)
            # Same diagonal shrinkage as v4.8; weighted fine bands reconstruct broad power.
            z=.95*z+.05*np.maximum(z.mean(2,keepdims=True),1e-8)
            feat[j+np.flatnonzero(ok)]=z
        good[j:j+len(ok)]=ok
    return feat,good

def path(rec):
    _,dom,p,j,k,_=rec
    return ROOT/"features"/f"{dom}-{p}-{j}-{k}.npz"

def metadata(rec,m):
    _,dom,p,j,k,_=rec
    rows=identity(rec,m)["sources"];paths=[rawroot(dom)/r["path"] for r in rows]
    for p,r in zip(paths[1:],rows[1:]):verify_source(p,r)
    fs=500 if dom=="zhou" else 256;eeg=json.loads(paths[1].read_text())
    if eeg["TaskName"]!="imagery" or eeg["SamplingFrequency"]!=fs:raise ValueError("Unexpected sampling/task")
    with paths[2].open(encoding="utf-8-sig",newline="") as f:chs={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(chs.get(c,{}).get("type")!="EEG" or chs[c].get("status")!="good" for c in CHANNELS):raise ValueError("Missing/bad montage")
    return fs,(old.parse_events(paths[3],"zhou",fs,10**9) if dom=="zhou" else parse_wang(paths[3],10**9))

def load(rec,m):
    p=path(rec);meta=json.loads(p.with_suffix(".json").read_text())
    if meta!=dict(identity(rec,m),sha256=hashfile(p)):raise ValueError("Feature provenance")
    with np.load(p,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    q=r["ok"];n=len(q)
    if r["power"].shape!=(n,len(BANDS),len(CHANNELS)) or not np.isfinite(r["power"][q]).all() or (r["power"][q]<=0).any() or any(r[k].shape!=(n,) for k in ("y","phase","trial","tick")) or np.any(np.diff(r["tick"])<=0):raise ValueError("Feature validation")
    r.update(person=f"{rec[1]}-{rec[2]}",domain=rec[1],date=rec[3],run=rec[4])
    return r

def prepare(rec,m,download=False):
    import mne
    out=path(rec);out.parent.mkdir(parents=True,exist_ok=True);idn=identity(rec,m)
    if out.exists() and out.with_suffix(".json").exists():load(rec,m);return out
    paths=[fetch(rec[1],r) if download else rawroot(rec[1])/r["path"] for r in idn["sources"]]
    for p,r in zip(paths,idn["sources"]):verify_source(p,r)
    fs,_=metadata(rec,m)
    raw=getattr(mne.io,"read_raw_bdf" if rec[1]=="zhou" else "read_raw_edf")(paths[0],preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=fs:raise ValueError("Sampling mismatch")
        if rec[1]=="zhou":
            ev=old.parse_events(paths[3],"zhou",fs,raw.n_times);s,y,phase,trial,tick=old.window_plan(ev,"zhou",fs,raw.n_times)
        else:
            ev=parse_wang(paths[3],raw.n_times);s,y,phase,trial,tick=wang_windows(ev,raw.n_times)
        power,ok=extract(raw.get_data(picks=list(CHANNELS))*1e6,fs,s)
    finally:raw.close()
    tmp=out.with_suffix(".part.npz");np.savez_compressed(tmp,power=power,ok=ok,y=y,phase=phase,trial=trial,tick=tick)
    tmp.replace(out);out.with_suffix(".json").write_text(json.dumps(dict(idn,sha256=hashfile(out)))+"\n")
    return out

def key(rec):return f"{rec[1]}-{rec[2]}-{rec[3]}-{rec[4]}"

def preflight():
    """This is ONLY source metadata; freeze exclusions before seeing any features."""
    mans={k:manifest(k) for k in BASE};bad={}
    for rec in records():
        try:metadata(rec,mans[rec[1]])
        except Exception as e:bad[key(rec)]=str(e)
    return bad

def main():
    p=argparse.ArgumentParser();p.add_argument("--download",action="store_true");p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    mans={k:manifest(k) for k in BASE};fail=[]
    with ThreadPoolExecutor(a.workers) as ex:
        futures={ex.submit(prepare,r,mans[r[1]],a.download):r for r in records()}
        for f in as_completed(futures):
            r=futures[f]
            try:print("READY",f.result(),flush=True)
            except Exception as e:fail.append(key(r));print("FAIL",key(r),repr(e),flush=True)
    if fail:raise RuntimeError(fail)

if __name__=="__main__":main()
