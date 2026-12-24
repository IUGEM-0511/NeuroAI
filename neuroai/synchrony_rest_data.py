"""Pinned independent eyes-open continuous EEG (Iowa resting control cohort).
No labels from target rest recordings used for model/threshold selection.
"""
import argparse,csv,json,shutil,time
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from . import effector_rhythm_data as d, delayed_intent_data as old
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/sync_v50")
BASE="https://data.nemar.org/on004584/v1.0.0/"
PEOPLE=tuple(range(101,111))
SCHEMA="sync-v50-iowa-15ch-contiguous-v1"
SUFFIXES=("_eeg.set","_eeg.fdt","_eeg.json","_channels.tsv","_events.tsv")
def manifest():
    f=ROOT/"on004584.json";f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        with urlopen(BASE+"manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(f.read_text())}
def local(row):return ROOT/"on004584"/row["path"]
def fetch(row):
    if row["bytes_url"]!=BASE+row["path"]:raise ValueError("Unpinned source")
    p=local(row);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    tmp=p.with_suffix(p.suffix+".part")
    for i,q in enumerate(("","?download=1","?sync50=1")):
        try:
            with urlopen(row["bytes_url"]+q,timeout=120) as r,tmp.open("wb") as out:shutil.copyfileobj(r,out,2**20)
            verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(i+1)
def sources(p,m):
    sub=f"sub-{p:03d}";prefix=f"{sub}/eeg/{sub}_task-Rest"
    return [m[prefix+s] for s in SUFFIXES]
def cohort(m):
    row=m["participants.tsv"];p=fetch(row)
    with p.open(encoding="utf-8-sig") as f:control=sorted(int(r["participant_id"][4:]) for r in csv.DictReader(f,delimiter="\t") if r["GROUP"]=="Control")
    if tuple(control[:len(PEOPLE)])!=PEOPLE:raise ValueError("Control cohort differs")
    return PEOPLE
def metadata(p,m,allowed_counts=(63,)):
    rows=sources(p,m);files=[local(r) for r in rows]
    for f,r in zip(files[2:],rows[2:]):verify_source(f,r)
    meta=json.loads(files[2].read_text())
    if meta["TaskName"]!="Rest" or meta["RecordingType"]!="continuous" or meta["SamplingFrequency"]!=500 or meta["EEGChannelCount"] not in allowed_counts:raise ValueError("Unexpected protocol")
    with files[3].open(encoding="utf-8-sig") as f:ch=list(csv.DictReader(f,delimiter="\t"))
    names=[r["name"] for r in ch]
    if len(names)!=meta["EEGChannelCount"] or len(set(names))!=len(names) or not all(c in names for c in d.CHANNELS):raise ValueError("Missing physical channels")
    with files[4].open(encoding="utf-8-sig") as f:ev=list(csv.DictReader(f,delimiter="\t"))
    # Only the initial boundary is supported. Do not merge fragments.
    if len(ev)!=1 or float(ev[0]["onset"])!=0 or float(ev[0]["sample"])!=0 or ev[0]["value"]!="boundary":raise ValueError("Non-contiguous or ambiguous recording")
    return meta
def identity(p,m):return dict(schema=SCHEMA,person=p,channels=list(d.CHANNELS),bands=[list(b) for b in d.BANDS],sources=sources(p,m),cohort=m["participants.tsv"])
def path(p):return ROOT/"features"/f"rest-{p}.npz"
def load(p,m):
    f=path(p);z=json.loads(f.with_suffix(".json").read_text())
    if z!=dict(identity(p,m),sha256=hashfile(f)):raise ValueError("Rest provenance")
    with np.load(f,allow_pickle=False) as a:r={k:a[k] for k in a.files}
    n=len(r["ok"]);q=r["ok"]
    if n<240 or r["power"].shape!=(n,12,15) or not np.isfinite(r["power"][q]).all() or (r["power"][q]<=0).any() or not np.array_equal(r["tick"],np.arange(n)):raise ValueError("Rest shape")
    return dict(r,person=f"iowa-{p}",domain="iowa-rest",date=0,run=0)
def prepare(p,m,download=False,allowed_counts=(63,)):
    import mne
    f=path(p);f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists() and f.with_suffix(".json").exists():return load(p,m)
    rows=sources(p,m);fs=[fetch(r) if download else local(r) for r in rows]
    for v,r in zip(fs,rows):verify_source(v,r)
    meta=metadata(p,m,allowed_counts)
    raw=mne.io.read_raw_eeglab(fs[0],preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=500 or abs(raw.n_times/500-meta["RecordingDuration"])>.01 or any(raw.ch_names.count(c)!=1 for c in d.CHANNELS):raise ValueError("Header mismatch")
        # EEGLAB reader uses SI volts; source EEG channel types/units are n/a,
        # so physical scaling follows the EEGLAB reader convention explicitly.
        if any(raw.get_channel_types(picks=[c])[0]!="eeg" for c in d.CHANNELS):raise ValueError("Non-EEG type")
        if any(float(a)>1e-8 for a in raw.annotations.onset):raise ValueError("Interior annotation")
        x=raw.get_data(picks=list(d.CHANNELS))*1e6
        s=np.arange(0,x.shape[1]-500+1,125)
        power,ok=d.extract(x,500,s)
    finally:raw.close()
    n=len(ok);tmp=f.with_suffix(".part.npz")
    np.savez_compressed(tmp,power=power,ok=ok,tick=np.arange(n),phase=np.full(n,old.LATE),trial=np.zeros(n,int),y=np.zeros(n,int))
    tmp.replace(f);f.with_suffix(".json").write_text(json.dumps(dict(identity(p,m),sha256=hashfile(f)))+"\n")
    return load(p,m)
def acquire(workers=8):
    m=manifest();pp=cohort(m);failed=[]
    with ThreadPoolExecutor(workers) as ex:
        fs={ex.submit(prepare,p,m,True):p for p in pp}
        for f in as_completed(fs):
            p=fs[f]
            try:
                r=f.result();print("READY",p,len(r["ok"]),int(r["ok"].sum()),flush=True)
            except Exception as e:failed.append(p);print("FAIL",p,repr(e),flush=True)
    if failed:raise RuntimeError(f"Missing verified recordings: {failed}")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--workers",type=int,default=8);acquire(a.parse_args().workers)
