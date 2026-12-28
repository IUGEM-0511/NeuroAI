"""Pinned pre/post temporal evidence. Never interpret a cue reference as rest."""
import argparse,csv,json,shutil,tempfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import conditional_intent_data as ff,independent_intent_data as dd,physio_trajectory_data as td
from .spatial_ocular_benchmark import sha_file
ROOT=Path("data/temporal_v81")
NET_VERSION="nm000305/v1.0.1"
ST_VERSION="nm000339/v1.0.4"
PEOPLE={"forenzo2d":(21,22,23),"netbci":(1,2,3),"stieger":(60,39)}
SOURCE_EXCLUSIONS={"forenzo2d:20":"day 3 MIOSA embedded provenance disagrees with filename; entire person excluded before scoring", "netbci:3:1:3":"native event annotation violates strict clock/label validation; run omitted before scoring"}
NET_SUFFIX=("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv","_events.json")
def tasks(source):
    if source=="forenzo2d":
        return [(p,s,k,r) for p in PEOPLE[source] for s in (1,2,3) for r in ((1,2,3) if s==1 else (1,)) for k in ff.MODES]
    if source=="netbci":return [(p,s,"imagery",r) for p in PEOPLE[source] for s in (1,2,3,4) for r in (1,2,3) if (p,s,r)!=(3,1,3)]
    if source=="stieger":return [(p,s,"imagery",1) for p in PEOPLE[source] for s in (1,2,3,4)]
    raise ValueError("source")
def filename(source,p,s,k,r):return f"{source}-{p}-{s}-{k}-R{r:02d}.npz"

def acquire(source,root=ROOT,workers=5):
    version={"forenzo2d":ff.VERSION,"netbci":NET_VERSION,"stieger":ST_VERSION}[source]
    with urlopen("https://data.nemar.org/"+version+"/manifest.json",timeout=60) as z:manifest=z.read()
    mapping={x["path"]:x for x in json.loads(manifest)}
    root=Path(root)/source;root.mkdir(parents=True,exist_ok=True)
    def one(item):
        p,s,k,r=item;f=root/filename(source,*item)
        if f.exists() and f.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory() as a:
                a=Path(a)
                if source=="forenzo2d":
                    (a/"manifest.json").write_bytes(manifest)
                    x,m=ff.extract(p,s,k,a,True,run=r,axis="2D",temporal=True)
                elif source=="netbci":x,m=net_extract(p,s,r,mapping,a)
                else:x,m=stieger_extract(p,s,mapping,a)
            np.savez_compressed(f,**x);f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(f.name,len(x["y"]),int(np.isfinite(x["power"]).all((1,2)).sum()),flush=True)
        except Exception as err:print("ERROR",item,repr(err),flush=True)
    with ThreadPoolExecutor(workers) as ex:list(ex.map(one,tasks(source)))

def fetch(mapping,stem,suffixes,version,root):
    files={};checks={}
    for ext in suffixes:
        rel=stem+ext;row=mapping[rel];url="https://data.nemar.org/"+version+"/"+rel
        if row["bytes_url"]!=url:raise ValueError("unpinned URL")
        path=root/Path(rel).name
        with urlopen(url,timeout=120) as z,path.open("wb") as f:shutil.copyfileobj(z,f)
        sha_file(path,row);files[ext]=path;checks[rel]=row["checksum"]
    return files,checks

def net_trials(rows,n,fs=250):
    # Event name is authoritative, rather than the reversed numeric labels in README.
    a=np.array([int(r["sample"]) for r in rows]);on=np.array([float(r["onset"]) for r in rows]);dur=np.array([float(r["duration"]) for r in rows])
    task=np.array([r["trial_type"] for r in rows]);codes=np.array([r["value"] for r in rows])
    if len(a)<25 or len(a)>32 or set(task)!={"right_hand","rest"} or not np.isfinite(on).all() or not np.isfinite(dur).all() or np.any(np.abs(on*fs-a)>1.25) or np.any(np.diff(a)<=0) or np.any((dur<4.5)|(dur>5.001)) or np.any(a<0) or np.any(a+np.rint(dur*fs)>n+1):raise ValueError("NET labels/clock")
    if any(len(set(codes[task==k]))!=1 for k in set(task)) or len(set(codes))!=2:raise ValueError("NET event code conflict")
    end=a+np.rint(dur*fs).astype(int)
    if np.any(a[1:]<end[:-1]):raise ValueError("overlap")
    # At least a complete immediate pre-second, no crossing previous annotated task.
    q=(a-fs>=np.r_[0,end[:-1]])&(a+2*fs<=end)&(a+2*fs<=n)
    return a[q],task[q],np.flatnonzero(q)

def net_extract(p,s,r,mapping,root):
    import mne
    stem=f"sub-{p}/ses-{s:02d}/eeg/sub-{p}_ses-{s:02d}_task-imagery_run-{r:02d}"
    f,checks=fetch(mapping,stem,NET_SUFFIX,NET_VERSION,root)
    meta=json.loads(f["_eeg.json"].read_text());events=json.loads(f["_events.json"].read_text())
    if meta["TaskName"]!="imagery" or meta["SamplingFrequency"]!=250 or set(events["trial_type"]["HED"])!={"right_hand","rest"}:raise ValueError("NET sidecar")
    with f["_channels.tsv"].open(encoding="utf-8-sig") as z:ch={x["name"].upper():x for x in csv.DictReader(z,delimiter="\t")}
    for k in dd.CHANNELS:
        v=ch[k.upper()]
        if v["type"]!="EEG" or v["units"].lower() not in ("uv","µv","μv","microv") or v["status"]!="good" or float(v["sampling_frequency"])!=250:raise ValueError("NET physical conditions")
    with f["_events.tsv"].open(encoding="utf-8-sig") as z:rows=list(csv.DictReader(z,delimiter="\t"))
    with mne.io.read_raw_edf(f["_eeg.edf"],preload=True,verbose="ERROR") as raw:
        if raw.info["sfreq"]!=250:raise ValueError("NET clock")
        a,k,tr=net_trials(rows,raw.n_times)
        cur=dd.sample_power(raw,a);ref=dd.sample_power(raw,a-250);late=dd.sample_power(raw,a+250)
    n=len(a);record=f"netbci-{p}-{s}-{r}"
    x=dd.make_rows(cur,ref,np.full_like(cur,np.nan),(k=="right_hand").astype(int),k,tr,np.zeros(n,int),p,s,np.full(n,record),tr/len(rows),"netbci",np.full(n,r-1,int))
    # Inter-trial interval is only one second; do not label a previous
    # trial's motor activity as a second neutral baseline.
    x.update(pre_early=np.full_like(ref,np.nan),pre_late=ref.copy(),post_late=late)
    return x,dict(schema="temporal-v81-net-v1",source=NET_VERSION,person=p,session=s,source_run=r,checksums=checks,eligible_trials=n,annotated_trials=len(rows),strict_gate_eligible=False,
                  limitation="previously studied subjects (v4.4); one pre-cue second only; class-specific visual targets and feedback, not identical stimuli")

def load(source,root=ROOT):
    rows=[];records=[]
    for p,s,k,r in tasks(source):
        f=Path(root)/source/filename(source,p,s,k,r)
        m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        if m["person"]!=p or m["session"]!=s or m["source_run"]!=r or not np.all(x["domain"]==source) or not np.all(x["person"]==p) or not np.all(x["session"]==s) or not np.all(x["run"]==r-1) or m["strict_gate_eligible"] is not False or len(x["y"])!=m["eligible_trials"]:raise ValueError("identity/protocol")
        if source=="forenzo2d":
            if (m["schema"],m["source"],m["axis"],m["mode"])!=("temporal-v81-forenzo-v1",ff.VERSION,"2D",k) or len(m["checksum"])!=64 or not np.all(x["task"]==k) or not np.isin(x["target"],[1,2,3,4]).all() or not np.all(x["y"]==int(k!="OSA")):raise ValueError("Forenzo source")
        elif source=="netbci":
            if (m["schema"],m["source"])!=("temporal-v81-net-v1",NET_VERSION) or len(m["checksums"])!=5 or not np.isin(x["task"],["right_hand","rest"]).all() or not np.all(x["y"]==(x["task"]=="right_hand")):raise ValueError("NET source")
        elif (m["schema"],m["source"])!=("temporal-v81-stieger-v1",ST_VERSION) or len(m["checksums"])!=5 or not np.isin(x["task"],["right_hand","left_hand","both_hand","rest"]).all() or not np.all(x["y"]==(x["task"]!="rest")):raise ValueError("Stieger source")
        for key in ("power","reference","pre_early","pre_late","post_late"):
            if x[key].shape!=(len(x["y"]),7,5):raise ValueError("temporal feature shape")
        rows.append(x);records.append(m)
    return td.concat(rows),records
def stieger_trials(rows,n,fs=1000):
    a=np.array([int(r["sample"]) for r in rows]);on=np.array([float(r["onset"]) for r in rows]);dur=np.array([float(r["duration"]) for r in rows]);length=np.array([float(r["triallength"]) for r in rows])
    task=np.array([r["trial_type"] for r in rows]);codes=np.array([r["value"] for r in rows])
    if len(a)<10 or not np.isin(task,["right_hand","left_hand","both_hand","rest"]).all() or len(set(task))<2 or not np.isfinite(on).all() or not np.isfinite(dur).all() or not np.isfinite(length).all() or np.any(np.abs(on*fs-a)>1.25) or np.any(np.diff(a)<=0) or np.any(dur<2) or np.any(length<dur) or np.any(a<0) or np.any(a+np.rint(dur*fs)>n+1):raise ValueError("Stieger labels/clock")
    if any(len(set(codes[task==k]))!=1 for k in set(task)) or len(set(codes))!=len(set(task)):raise ValueError("Stieger event code")
    end=a+np.rint(length*fs).astype(int)
    q=(a-2*fs>=np.r_[0,end[:-1]])&(a+2*fs<=n)
    # Pre-marker may already be cue presentation; no neutral baseline claim.
    return a[q],task[q],np.flatnonzero(q)

def stieger_extract(p,s,mapping,root):
    import mne
    stem=f"sub-{p}/ses-{s}/eeg/sub-{p}_ses-{s}_task-imagery_run-0"
    suffixes=("_eeg.bdf","_eeg.json","_channels.tsv","_events.tsv","_events.json")
    f,checks=fetch(mapping,stem,suffixes,ST_VERSION,root)
    meta=json.loads(f["_eeg.json"].read_text());events=json.loads(f["_events.json"].read_text())
    if meta["TaskName"]!="imagery" or meta["SamplingFrequency"]!=1000 or set(events["trial_type"]["HED"])!={"right_hand","left_hand","both_hand","rest"}:raise ValueError("Stieger sidecar")
    with f["_channels.tsv"].open(encoding="utf-8-sig") as z:ch={x["name"].upper():x for x in csv.DictReader(z,delimiter="\t")}
    picks=[]
    for k in dd.CHANNELS:
        v=ch[k.upper()]
        if v["type"]!="EEG" or v["units"].lower() not in ("v","uv","µv","μv","microv") or v["status"]!="good" or float(v["sampling_frequency"])!=1000:raise ValueError("Stieger physical conditions")
        picks.append(v["name"])
    with f["_events.tsv"].open(encoding="utf-8-sig") as z:rows=list(csv.DictReader(z,delimiter="\t"))
    with mne.io.read_raw_bdf(f["_eeg.bdf"],include=picks,preload=True,verbose="ERROR") as raw:
        if raw.info["sfreq"]!=1000:raise ValueError("Stieger clock")
        a,k,tr=stieger_trials(rows,raw.n_times)
        # Batch four chronological windows for the same trial, single signal read.
        w=dd.sample_power(raw,(a[:,None]+np.array([-2000,-1000,0,1000])).ravel()).reshape(-1,4,7,5)
    n=len(a);record=f"stieger-{p}-{s}"
    ref=w[:,:2].mean(1)
    x=dd.make_rows(w[:,2],ref,np.full_like(ref,np.nan),(k!="rest").astype(int),k,tr,np.zeros(n,int),p,s,np.full(n,record),tr/len(rows),"stieger",np.zeros(n,int))
    x.update(pre_early=w[:,0],pre_late=w[:,1],post_late=w[:,3])
    return x,dict(schema="temporal-v81-stieger-v1",source=ST_VERSION,person=p,session=s,source_run=1,checksums=checks,eligible_trials=n,annotated_trials=len(rows),strict_gate_eligible=False,license="CC-BY-NC-4.0; noncommercial research only",limitation="cue content and task geometry differ; pre-marker may already include class information; deleted unannotated trials possible; no true neutral baseline or identical stimuli")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",choices=tuple(PEOPLE));p.add_argument("--workers",type=int,default=5);p.add_argument("--root",type=Path,default=ROOT);a=p.parse_args();acquire(a.source,a.root,a.workers)
