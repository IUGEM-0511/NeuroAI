"""Pinned new cohorts. CMx7 is a cross-source blocked-task challenge, not a
randomized identical-stimulus MI/nonmotor intervention. EEG only, private cache."""
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,json,shutil,tempfile
import numpy as np
from . import independent_intent_data as dd,physio_trajectory_data as td,conditional_intent_data as ff,coexistence_data as cd
from .spatial_ocular_benchmark import sha_file

VERSION="on007554/v1.0.0"
SCHEMA="reliability-v78-cmx-postcue-v1"
ROOT=Path("data/reliability_v78")
NEW_SIT=(16,17,18,19,20)
NEW_CMX=(1,2,3)
NEW_FORENZO=(12,13)
SESSIONS=(1,2)
TASKS=("motorimagery","mentalarithmetic")

def targets(path,n,fs):
    with Path(path).open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
    a=np.array([float(r["onset"]) for r in rows]);d=np.array([float(r["duration"]) for r in rows])
    if not np.isfinite(a).all() or not np.isfinite(d).all() or (a<0).any() or (d<=0).any() or (np.diff(a)<=0).any():raise ValueError("event clock")
    if (a+d>n/fs+1/fs).any():raise ValueError("annotation extends beyond record")
    target=np.array([r["trial_type"]=="target" for r in rows]);start=np.rint((a[target]+.5)*fs).astype(int)
    ref=np.rint((a[target]-1)*fs).astype(int)
    # Never use a window crossing the next annotated event, even if at a
    # record boundary; target duration is cue duration, not confirmed MI length.
    nxt=np.r_[a[1:],n/fs][target];q=(start+round(fs)<=np.rint(nxt*fs).astype(int))&(ref>=0)&(start+round(fs)<=n)
    return start[q],ref[q],np.flatnonzero(target)[q],int(target.sum())

def files(manifest,p,s,k,root):
    stem=f"sub-{p:03d}/ses-{s:02d}/eeg/sub-{p:03d}_ses-{s:02d}_task-{k}"
    checks={};out={}
    for ext in ("_eeg.edf","_channels.tsv","_eeg.json","_events.tsv"):
        rel=stem+ext;row=manifest[rel];url="https://data.nemar.org/"+VERSION+"/"+rel
        if row["bytes_url"]!=url:raise ValueError("unpinned source URL")
        dest=Path(root)/Path(rel).name
        with urlopen(url,timeout=90) as z,dest.open("wb") as f:shutil.copyfileobj(z,f)
        sha_file(dest,row);out[ext]=dest;checks[rel]=row["checksum"]
    return out,checks

def cmx(p,s,k,manifest,root):
    import mne
    f,checks=files(manifest,p,s,k,root);meta=json.loads(f["_eeg.json"].read_text())
    units=dd.declared_microvolts(f["_channels.tsv"])
    if meta["TaskName"]!=k or not set(dd.CHANNELS)<=set(units):raise ValueError("source labels/channels")
    with mne.io.read_raw_edf(f["_eeg.edf"],preload=True,verbose="ERROR") as raw:
        fs=float(raw.info["sfreq"]);declared=float(meta["SamplingFrequency"])
        if abs(fs-declared)>.05 or abs(fs-round(fs))>.05 or round(fs)!=250 or set(raw.ch_names)-set(units)!={"Status"} or not set(units)<=set(raw.ch_names) or abs(fs-250)*raw.n_times/fs>1:
            raise ValueError("source clock/channels")
        # EDF export uses integer-Hz sample grid; retain source clock and reject
        # substantial mismatch. Event onsets are seconds, rounded to nearest sample.
        if fs!=250:
            data=raw.get_data(picks=list(dd.CHANNELS));clock=fs
            with mne.io.RawArray(data,mne.create_info(list(dd.CHANNELS),250,"eeg"),verbose="ERROR") as rr:
                start,ref,tr,n=targets(f["_events.tsv"],rr.n_times,fs);power=dd.sample_power(rr,start);base=dd.sample_power(rr,ref)
        else:
            clock=fs;start,ref,tr,n=targets(f["_events.tsv"],raw.n_times,250);power=dd.sample_power(raw,start);base=dd.sample_power(raw,ref)
    if n<10 or len(start)<10:raise ValueError("insufficient annotated targets")
    size=len(start);record=f"cmx-{p}-{s}-{k}"
    r=dd.make_rows(power,base,np.full_like(power,np.nan),np.full(size,int(k=="motorimagery")),np.full(size,k),
      tr,np.zeros(size,int),p,s,np.full(size,record),start/250/216,"cmx",np.full(size,TASKS.index(k)))
    m=dict(schema=SCHEMA,source=VERSION,person=p,session=s,task=k,checksums=checks,annotated_targets=n,eligible=len(start),
      source_clock=clock,metadata_clock=declared,task_description=meta["TaskDescription"],strict_gate_eligible=False,
      limitation="README and task path define source condition; conflicting MI sidecar description, distinct auditory cues and separate randomized task blocks. Not true same-stimulus or confirmed per-window intention.")
    return r,m

def acquire(root=ROOT,tmpdir=None):
    root=Path(root)
    for k in ("sit","cmx","forenzo"):(root/k).mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as z: manifest={x["path"]:x for x in json.load(z)}
    def one(item):
        source,p,s,k=item;dest=root/source/(f"sit-{p}.npz" if source=="sit" else f"cmx-{p}-{s}-{k}.npz")
        if dest.exists() and dest.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:
                r,m=dd.sit(p,Path(d),True) if source=="sit" else cmx(p,s,k,manifest,Path(d))
            np.savez_compressed(dest,**r);dest.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(dest.name,len(r["y"]),flush=True)
        except Exception as e: print("ERROR",dest.name,repr(e),flush=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(one,[("sit",p,0,"") for p in NEW_SIT]+[("cmx",p,s,k) for p in NEW_CMX for s in SESSIONS for k in TASKS]))

def acquire_forenzo(root=ROOT,tmpdir=None):
    root=Path(root)/"forenzo";root.mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+ff.VERSION+"/manifest.json",timeout=60) as z:manifest=z.read()
    def one(item):
        p,s,k=item;dst=root/f"forenzo-{p}-{s}-{k}.npz"
        if dst.exists() and dst.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:
                d=Path(d);(d/"manifest.json").write_bytes(manifest);r,m=ff.extract(p,s,k,d,True)
            np.savez_compressed(dst,**r);dst.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(dst.name,len(r["y"]),flush=True)
        except Exception as e:print("ERROR",dst.name,repr(e),flush=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(one,[(p,s,k) for p in NEW_FORENZO for s in ff.SESSIONS for k in ff.MODES]))

def load(root=ROOT,source="sit"):
    if source=="forenzo":return cd.load(NEW_FORENZO,Path(root)/source,cd.HISTORICAL)
    root=Path(root)/source;rows=[];meta=[]
    items=[(p,0,"") for p in NEW_SIT] if source=="sit" else [(p,s,k) for p in NEW_CMX for s in SESSIONS for k in TASKS]
    for p,s,k in items:
        f=root/(f"sit-{p}.npz" if source=="sit" else f"cmx-{p}-{s}-{k}.npz")
        m=json.loads(f.with_suffix(".json").read_text())
        if (m["schema"],m["source"],m["person"])!=(dd.SCHEMA if source=="sit" else SCHEMA,dd.VERSIONS["sit"] if source=="sit" else VERSION,p) or not m["checksums"]:raise ValueError("source provenance")
        with np.load(f,allow_pickle=False) as z:r={a:z[a] for a in z.files}
        if not (r["person"]==p).all() or not (r["domain"]==source).all():raise ValueError("record identity")
        if source=="sit":
            if len(r["y"])!=m["trials"]*3 or np.unique(r["run"]).size!=6:raise ValueError("sit annotations")
        elif (m["session"],m["task"],m["strict_gate_eligible"])!=(s,k,False) or not (r["session"]==s).all() or not (r["task"]==k).all() or not (r["y"]==int(k=="motorimagery")).all() or len(r["y"])!=m["eligible"]:raise ValueError("cmx annotations")
        rows.append(r);meta.append(m)
    return td.concat(rows),meta

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--tmpdir");a=p.parse_args();acquire(a.root,a.tmpdir);acquire_forenzo(a.root,a.tmpdir)
