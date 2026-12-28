"""v7.2 physical EEG and protocol-aware, completed window extraction.

No inferred missing electrodes, event code or cue content as decision features.
Triana detection has matched timing, not identically rendered cues.
Kaya's identical cue *content* is between sessions and is diagnostic only.
"""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen
import shutil
import numpy as np
from scipy.signal import resample_poly
from . import ocular_correction as oc, physio_trajectory_data as td
from .spatial_ocular_benchmark import sha_file

SCHEMA="independent-intent-v72-physical-complete-windows-v1"
CHANNELS=("C3","Cz","C4","F3","F4","P3","P4")
VERSIONS={"sit":"on005342/v1.0.0","kaya":"nm000137/v1.2.0","lowcost":"on003810/v1.0.2"}
CACHE=Path("data/intent_v72/features")
ROOT=Path("data/intent_v72/raw")
FIT={"sit":(1,2,3,4),"scherer":(1,2,4,5,7,8)}
TUNE={"sit":(9,10),"scherer":(3,)}
CHECK={"sit":(11,12),"scherer":(6,)}
HOLD={"sit":tuple(range(21,33)),"scherer":(9,)}
KAYA=(6,7,10,11,12,13)

def source_manifest(domain,root,prepare):
    path=Path(root)/VERSIONS[domain].split("/")[0]/"manifest.json"
    if not path.exists():
        if not prepare:raise FileNotFoundError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen("https://data.nemar.org/"+VERSIONS[domain]+"/manifest.json",timeout=60) as z:path.write_bytes(z.read())
    return {x["path"]:x for x in json.loads(path.read_text())}

def files(domain,stem,ext,root,prepare):
    m=source_manifest(domain,root,prepare);out={};checks={}
    for suffix in (ext,"_events.tsv","_channels.tsv","_eeg.json"):
        rel=stem+suffix;row=m[rel];url="https://data.nemar.org/"+VERSIONS[domain]+"/"+rel
        if row["bytes_url"]!=url:raise ValueError("unpinned file")
        path=Path(root)/VERSIONS[domain].split("/")[0]/rel
        if not path.exists():
            if not prepare:raise FileNotFoundError(path)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(path.suffix+".part")
            with urlopen(url,timeout=180) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w)
            sha_file(tmp,row);tmp.replace(path)
        sha_file(path,row);out[suffix]=path;checks[rel]=row["checksum"]
    return out,checks

def logbands(p):
    """Input linear two-Hz bin power, [examples, bins, channels]."""
    return np.stack([np.log(np.maximum(p[:,(lo-6)//2:(hi-6)//2].mean(1),1e-12))
                     for lo,hi in td.BANDS],axis=-1).astype(np.float32)

def sample_power(raw,starts,channels=CHANNELS):
    fs=int(raw.info["sfreq"]);names={x.upper():x for x in raw.ch_names}
    starts=np.asarray(starts,int)
    if fs!=raw.info["sfreq"] or fs<100 or not set(c.upper() for c in channels)<=set(names):
        raise ValueError("physical channels or clock unavailable")
    if (starts<0).any() or (starts+fs>raw.n_times).any():raise ValueError("window bounds")
    u,inv=np.unique(starts,return_inverse=True)
    x=raw.get_data(picks=[names[c.upper()] for c in channels])*1e6
    g=np.gcd(fs,250)
    v=resample_poly(oc.center(oc.windows(x,u,fs)),250//g,fs//g,axis=2,padtype="line")
    # Same independent physical channel screen as v7.1.
    p=np.concatenate([oc.power(v[:,j:j+1],250,False) for j in range(len(channels))],axis=2)
    return logbands(p)[inv]

def events(path,fs,n):
    with Path(path).open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f,delimiter="\t"))
    def num(x):return float(x.replace(",","."))
    out=[]
    for row in rows:
        a=int(row["sample"]);dur=num(row["duration"])
        if a<0 or a>=n or abs(num(row["onset"])*fs-a)>1.1 or dur<0:raise ValueError("invalid event clock")
        out.append((a,dur,row["value"],row.get("trial_type","")))
    if any(b[0]<a[0] for a,b in zip(out,out[1:])):raise ValueError("nonchronological events")
    return out

def sit_trials(ev,fs):
    """Six offline runs, distinguished from online by the actual event clocks."""
    trials=[]
    for i,row in enumerate(ev):
        if row[2]!="201":continue
        group=ev[i:i+5]
        # Online trials have distinct shorter clocks and feedback markers.
        # Incomplete aborted trials are excluded, never filled or relabeled.
        if len(group)!=5 or [x[2] for x in group[:3]]!=["201","202","203"] or group[3][2] not in ("1","2","3","4") or group[4][2]!="200":continue
        fix,obs,obs2,task,rest=[x[0] for x in group]
        durations=np.diff([fix,obs,obs2,task,rest])/fs
        if not np.all(np.abs(durations-[4,2,1,4])<=.2):continue
        code=int(group[3][2]);trials.append((fix,obs,task,int(code in (1,3)),(code-1)//2))
    a=np.array(trials);out=[]
    if len(a) not in (179,180):raise ValueError("expected 180 offline trials or one incomplete trial")
    if np.any(np.diff(a[:,4])<0):raise ValueError("posture chronology")
    for posture in (0,1):
        z=a[a[:,4]==posture]
        if len(z) not in (89,90):raise ValueError("offline posture count")
        for j in range(3):
            block=z[j*30:(j+1)*30];counts=np.bincount(block[:,3],minlength=2)
            if len(block) not in (29,30) or not np.isin(counts,[14,15]).all():raise ValueError("offline class balance")
            out.extend(np.c_[block,np.full(len(block),3*posture+j),np.arange(len(block))])
    return np.array(out)

def make_rows(cur,ref,cue,y,task,trial,phase,person,session,record,slot,domain,run,visual_ref=None):
    n=len(y)
    return dict(power=cur,reference=ref,cue=cue,visual_ref=ref.copy() if visual_ref is None else visual_ref,
        y=np.asarray(y,int),task=np.asarray(task),trial=np.asarray(trial,int),phase=np.asarray(phase,int),
        person=np.full(n,person),session=np.full(n,session),record=np.asarray(record),slot=np.asarray(slot,float),
        domain=np.full(n,domain),run=np.asarray(run,int))

def sit(person,root=ROOT,prepare=False):
    import mne
    stem=f"sub-{person:03d}/eeg/sub-{person:03d}_task-sitstand"
    f,sources=files("sit",stem,"_eeg.set",root,prepare)
    with mne.io.read_raw_eeglab(f["_eeg.set"],preload=True,verbose="ERROR") as raw:
        fs=int(raw.info["sfreq"])
        if fs!=250 or json.loads(f["_eeg.json"].read_text())["SamplingFrequency"]!=fs:raise ValueError("sit sampling")
        a=sit_trials(events(f["_events.tsv"],fs,raw.n_times),fs)
        tr=np.repeat(np.arange(len(a)),3);ph=np.tile(np.arange(3),len(a))
        cur=sample_power(raw,a[tr,2]+ph*fs)
        refs=sample_power(raw,np.ravel(a[:,0,None]+np.array([1,2])*fs)).reshape(-1,2,7,5).mean(1)
        cue=sample_power(raw,a[:,1])
    runs=a[tr,5];rec=np.array([f"sit-{person}-run-{k}" for k in runs])
    r=make_rows(cur,refs[tr],cue[tr],a[tr,3],np.where(a[tr,3]==1,"leg","idle"),tr,ph,person,0,rec,a[tr,6]/30,"sit",runs)
    return r,dict(schema=SCHEMA,source=VERSIONS["sit"],checksums=sources,person=person,trials=len(a),runs=6,
                  cue="same timing and posture; rendered instruction may differ")

def scherer(path):
    """Previously validated physical post-symbol features; historical replay only."""
    with np.load(path,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    central=r["current"][:,3:6];n=len(central)
    a=r["abs_cognitive"][:,:72].reshape(n,12,6)[:,:,:4]
    nuisance=logbands(np.exp(a))
    cur=np.concatenate([central,nuisance],axis=1)
    ref=np.concatenate([r["reference"][:,3:6],np.full((n,4,5),np.nan)],axis=1)
    records=r["record"];runs=np.array([int(x.rsplit("-",1)[-1]) for x in records])
    out=make_rows(cur,ref,np.full_like(cur,np.nan),(r["task"]=="right").astype(int),r["task"],r["trial"],r["phase"],
                  int(r["person"][0]),int(r["session"][0]),records,r["slot"],"scherer",runs)
    # Feet are a genuine movement, not a nonmotor negative.
    keep=np.isin(out["task"],["right","word","subtraction","navigation"])
    return {k:v[keep] for k,v in out.items()}

def kaya(person,task,root=ROOT,prepare=False):
    import mne
    stem=f"sub-{person}/ses-0/eeg/sub-{person}_ses-0_task-{task}_run-0"
    f,sources=files("kaya",stem,"_eeg.bdf",root,prepare)
    with mne.io.read_raw_bdf(f["_eeg.bdf"],preload=False,verbose="ERROR") as raw:
        fs=int(raw.info["sfreq"])
        if fs!=200:raise ValueError("kaya sampling")
        ev=events(f["_events.tsv"],fs,raw.n_times)
        # Same left/right visual symbol, same complete labeled second.
        rows=[(a,t.removeprefix("cue_")) for a,d,_,t in ev if t.removeprefix("cue_") in ("left_hand","right_hand") and abs(d-1)<.01 and t.startswith("cue_")==(task=="NoMT")]
        if not rows:raise ValueError("no hand cue events")
        start=np.array([a for a,_ in rows]);name=np.array([t for _,t in rows]);power=sample_power(raw,start)
    n=len(start);rec=np.full(n,f"kaya-{person}-{task}");ref=np.full_like(power,np.nan)
    r=make_rows(power,ref,ref.copy(),np.full(n,int(task=="HaLT")),name,np.arange(n),np.zeros(n,int),person,0,rec,np.arange(n)/n,"kaya",np.full(n,int(task=="HaLT")))
    return r,dict(schema=SCHEMA,source=VERSIONS["kaya"],checksums=sources,person=person,task=task,trials=n,
                  cue="same content, separately recorded task sessions; not deconfounded")

def declared_microvolts(path):
    """BIDS units are authoritative when the source EDF dimension is blank.
    Do not infer scale from classification performance or amplitude."""
    with Path(path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f,delimiter="\t"))
    if not rows or any(row["type"]!="EEG" or row["units"].lower() not in ("microv","uv","µv","μv") for row in rows):
        raise ValueError("unverified lowcost physical EEG units")
    names=[row["name"] for row in rows]
    if len(set(names))!=len(names):raise ValueError("duplicate channel names")
    return {name:"uV" for name in names}


def lowcost(person,root=ROOT,prepare=False):
    """Independent low-cost hardware; different visual cues, diagnostic only."""
    import mne
    m=source_manifest("lowcost",root,prepare)
    eventfile="task-MIvsRest_events.json";row=m[eventfile]
    meta=Path(root)/"on003810"/eventfile
    if not meta.exists():
        if not prepare:raise FileNotFoundError(meta)
        with urlopen(row["bytes_url"],timeout=60) as z:meta.write_bytes(z.read())
    sha_file(meta,row)
    levels=json.loads(meta.read_text())["value"]["Levels"]
    if not levels["7"].startswith("MI trial") or not levels["9"].startswith("Rest trial"):raise ValueError("lowcost label code")
    rows=[];all_sources={eventfile:row["checksum"]}
    for run in range(1,5):
        stem=f"sub-{person:02d}/eeg/sub-{person:02d}_task-MIvsRest_run-{run}"
        f,sources=files("lowcost",stem,"_eeg.edf",root,prepare);all_sources.update(sources)
        units=declared_microvolts(f["_channels.tsv"])
        with mne.io.read_raw_edf(f["_eeg.edf"],preload=False,verbose="ERROR",units=units) as raw:
            fs=int(raw.info["sfreq"]);ev=events(f["_events.tsv"],fs,raw.n_times)
            if set(raw.ch_names)!=set(units) or fs!=125 or any(v not in ("7","9") or d<3.0 for _,d,v,_ in ev):raise ValueError("lowcost clock or labels")
            start=np.array([a for a,_,_,_ in ev]);y=np.array([int(v=="7") for _,_,v,_ in ev])
            if (start<3*fs).any() or np.any(np.diff(start)<7*fs) or min(np.bincount(y,minlength=2))<3:raise ValueError("lowcost trial bounds")
            tr=np.repeat(np.arange(len(y)),3);ph=np.tile(np.arange(3),len(y))
            cur=sample_power(raw,start[tr]+ph*fs)
            ref=sample_power(raw,np.ravel(start[:,None]-np.array([3,2])*fs)).reshape(-1,2,7,5).mean(1)
            rec=np.full(len(tr),f"lowcost-{person}-run-{run}")
            rows.append(make_rows(cur,ref[tr],np.full_like(cur,np.nan),y[tr],np.where(y[tr]==1,"hand","rest"),tr,ph,person,0,rec,tr/len(y),"lowcost",np.full(len(tr),run-1)))
    return td.concat(rows),dict(schema=SCHEMA,source=VERSIONS["lowcost"],checksums=all_sources,person=person,runs=4,cue="arrow versus absent cue; not matched content",units="BIDS channels.tsv microvolts (EDF dimension blank)")


def cache_one(domain,person,task=None,root=ROOT,cache=CACHE,prepare=False):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    f=cache/f"{domain}-{person}{'-'+task if task else ''}.npz"
    if not f.exists():
        r,m=sit(person,root,prepare) if domain=="sit" else lowcost(person,root,prepare) if domain=="lowcost" else kaya(person,task,root,prepare)
        tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,**r);tmp.replace(f);f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
    if json.loads(f.with_suffix(".json").read_text())["schema"]!=SCHEMA:raise ValueError("cache schema")
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--prepare",action="store_true");p.add_argument("--domain",choices=("sit","kaya","lowcost"),default="sit")
    args=p.parse_args()
    people=sorted(set(FIT["sit"]+TUNE["sit"]+CHECK["sit"]+HOLD["sit"])) if args.domain=="sit" else KAYA if args.domain=="kaya" else tuple(int(x[4:]) for x in sorted({k.split("/")[0] for k in source_manifest("lowcost",args.root,args.prepare) if k.startswith("sub-")}))
    for n in people:
        for task in (("HaLT","NoMT") if args.domain=="kaya" else (None,)):
            try:
                r=cache_one(args.domain,n,task,args.root,args.cache,args.prepare);print("ready",args.domain,n,task,len(r["y"]),flush=True)
            except Exception as e:print("FAILED",args.domain,n,task,repr(e),flush=True)
