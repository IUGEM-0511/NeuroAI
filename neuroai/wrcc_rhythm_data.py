"""WRCC2023 MI-A: independently sourced three-effector, single-date EEG.
Each EDF is a separate four-second trial. Never concatenate raw epochs.
"""
import argparse,csv,json,shutil,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import effector_rhythm_data as d, delayed_intent_data as old
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

BASE="https://data.nemar.org/nm000297/v1.0.0/"
ROOT=d.ROOT/"wrcc"
PEOPLE=tuple(range(1,10))
CHANNELS=tuple(c for c in d.CHANNELS if c!="CPz")
LABELS={"left_hand":1,"right_hand":2,"feet":3}
def manifest():
    p=d.ROOT/"wrcc.json";p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urlopen(BASE+"manifest.json",timeout=60) as f:p.write_bytes(f.read())
    return {r["path"]:r for r in json.loads(p.read_text())}
def sources(p,m):
    for k in range(90):
        prefix=f"sub-{p}/ses-0/eeg/sub-{p}_ses-0_task-imagery_run-{k}"
        yield [m[prefix+s] for s in ("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv")]
def identity(p,m):
    return dict(schema=d.SCHEMA,domain="wrcc",person=p,date=0,run=0,channels=list(CHANNELS),
                bands=[list(b) for b in d.BANDS],sources=[r for group in sources(p,m) for r in group])
def local(row):
    return ROOT/row["path"] if row["path"].endswith("_eeg.edf") else ROOT/"metadata"/row["checksum"]
def fetch(row):
    if row["bytes_url"]!=BASE+row["path"]:raise ValueError("Unpinned source")
    p=local(row)
    if p.exists():verify_source(p,row);return p
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".download")
    with urlopen(row["bytes_url"],timeout=120) as f,tmp.open("wb") as o:shutil.copyfileobj(f,o,2**20)
    verify_source(tmp,row);tmp.replace(p);return p
def metadata(rows):
    paths=[local(r) for r in rows]
    for p,r in zip(paths[1:],rows[1:]):verify_source(p,r)
    e=json.loads(paths[1].read_text())
    if e["TaskName"]!="imagery" or e["SamplingFrequency"]!=1000:raise ValueError("Wrong task/rate")
    with paths[2].open(encoding="utf-8-sig") as f:ch={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    if any(ch.get(c,{}).get("type")!="EEG" or ch[c].get("status")!="good" for c in CHANNELS):raise ValueError("Missing montage")
    with paths[3].open(encoding="utf-8-sig") as f:ev=list(csv.DictReader(f,delimiter="\t"))
    if len(ev)!=1 or float(ev[0]["onset"])!=0 or float(ev[0]["duration"])!=3.999 or int(ev[0]["sample"])!=0:raise ValueError("Unexpected trial metadata")
    return LABELS[ev[0]["trial_type"]]
def path(p):return d.ROOT/"features"/f"wrcc-{p}-0-0.npz"
def load(p,m):
    f=path(p);z=json.loads(f.with_suffix(".json").read_text())
    if z!=dict(identity(p,m),sha256=hashfile(f)):raise ValueError("Provenance mismatch")
    with np.load(f,allow_pickle=False) as a:r={k:a[k] for k in a.files}
    q=r["ok"];n=len(q)
    if n!=540 or r["power"].shape!=(n,12,14) or not np.isfinite(r["power"][q]).all() or (r["power"][q]<=0).any() or np.any(np.diff(r["tick"])<=0):raise ValueError("Invalid features")
    if any(set(r["y"][r["trial"]==i]) not in ({1},{2},{3}) for i in range(90)):raise ValueError("Trial label mismatch")
    return dict(r,person=f"wrcc-{p}",domain="wrcc",date=0,run=0)
def prepare(p,m,download=False):
    import mne
    f=path(p);f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists() and f.with_suffix(".json").exists():load(p,m);return f
    power=[];ys=[];oks=[];trials=[];ticks=[]
    s=np.arange(1500,3000,250)
    for k,rows in enumerate(sources(p,m)):
        if download:
            for row in rows:fetch(row)
        y=metadata(rows);rawpath=local(rows[0]);verify_source(rawpath,rows[0])
        raw=mne.io.read_raw_edf(rawpath,preload=False,verbose="ERROR")
        try:
            if raw.info["sfreq"]!=1000 or raw.n_times not in (3999,4000):raise ValueError(f"Recording shape {raw.n_times}")
            a,q=d.extract(raw.get_data(picks=list(CHANNELS))*1e6,1000,s,CHANNELS)
        finally:raw.close()
        power.extend(a);oks.extend(q);ys.extend([y]*len(s));trials.extend([k]*len(s));ticks.extend(np.arange(len(s))+k*(len(s)+4))
    for a,b,n in ((0,45,15),(45,60,5),(60,90,10)):
        if any(sum(ys[k*len(s)]==c for k in range(a,b))!=n for c in (1,2,3)):raise ValueError("Unexpected trial split")
    tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,power=np.asarray(power),ok=np.asarray(oks),y=np.asarray(ys),phase=np.full(len(ys),old.LATE),trial=np.asarray(trials),tick=np.asarray(ticks))
    tmp.replace(f);f.with_suffix(".json").write_text(json.dumps(dict(identity(p,m),sha256=hashfile(f)))+"\n")
    return f
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--download",action="store_true");parser.add_argument("--people",nargs="+",type=int,default=PEOPLE);args=parser.parse_args()
    m=manifest()
    for p in args.people:print("READY",prepare(p,m,args.download),flush=True)

def donor14(rec,man):
    """Re-extract 14-channel CAR from raw donor EEG; no fabricated CPz."""
    import mne
    meta=d.identity(rec,man);meta["channels"]=list(CHANNELS)
    f=d.ROOT/"features"/("donor14-"+d.key(rec)+".npz")
    if f.exists() and f.with_suffix(".json").exists():
        if json.loads(f.with_suffix(".json").read_text())!=dict(meta,sha256=hashfile(f)):raise ValueError("Donor provenance")
        with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    else:
        paths=[d.rawroot(rec[1])/row["path"] for row in meta["sources"]]
        for path,row in zip(paths,meta["sources"]):verify_source(path,row)
        fs,_=d.metadata(rec,man)
        raw=mne.io.read_raw_bdf(paths[0],preload=False,verbose="ERROR")
        try:
            if raw.info["sfreq"]!=fs:raise ValueError("Unexpected sampling")
            ev=old.parse_events(paths[3],"zhou",fs,raw.n_times);s,y,phase,trial,tick=old.window_plan(ev,"zhou",fs,raw.n_times)
            power,ok=d.extract(raw.get_data(picks=list(CHANNELS))*1e6,fs,s,CHANNELS)
        finally:raw.close()
        r=dict(power=power,ok=ok,y=y,phase=phase,trial=trial,tick=tick);np.savez_compressed(f,**r)
        f.with_suffix(".json").write_text(json.dumps(dict(meta,sha256=hashfile(f)))+"\n")
    return dict(r,person=f"zhou-{rec[2]}",domain="zhou",date=rec[3],run=rec[4])

def donor_rows():
    man=d.manifest("zhou")
    return [donor14(r,man) for r in d.records("fit") if r[3] in (d.first(r[2]),d.last(r[2]))]

if __name__=="__main__":main()
