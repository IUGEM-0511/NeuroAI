"""Independent basketball MO/MI blocked diagnostic, not randomized evidence.

CC0 OpenNeuro ds007327/NEMAR on007327 pinned v1.0.3; use original raw dribble.
Only explicit A11 / A22 labels are used. No source reconstruction or baseline
invented from unrelated recording phases.
"""
import argparse,csv,json,shutil
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import independent_intent_data as dd
from .spatial_ocular_benchmark import sha_file

VERSION="on007327/v1.0.3"
SCHEMA="orthogonal-intent-v73-basketball-blocked-v1"
PEOPLE=(1,2,3,4)
CACHE=Path("data/orthogonal_v73/features")

def manifest(root,prepare):
    path=Path(root)/"manifest.json"
    if not path.exists():
        if not prepare:raise FileNotFoundError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as z:path.write_bytes(z.read())
    return {r["path"]:r for r in json.loads(path.read_text())}

def source(root,m,rel,prepare):
    row=m[rel];url="https://data.nemar.org/"+VERSION+"/"+rel
    if row["bytes_url"]!=url:raise ValueError("unpinned source")
    path=Path(root)/rel
    if not path.exists():
        if not prepare:raise FileNotFoundError(path)
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".part")
        with urlopen(url,timeout=300) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w)
        sha_file(tmp,row);tmp.replace(path)
    sha_file(path,row)
    return path,row["checksum"]

def trials(rows,fs,n):
    """One completed second, no duplicate/overlapping analyzed windows.

    The source uses ~one-second marker spacing WITHIN whole condition blocks.
    A slightly early next marker of the same label is not a label transition.
    Never compare within-block classes that do not exist.
    """
    labels={"A11":"MO","A22":"MI"}
    all_events=[]
    for r in rows:
        onset=float(r["onset"]);duration=float(r["duration"]);val=r["value"];typ=r["trial_type"]
        start=int(round(onset*fs))
        if not np.isfinite(onset) or start<0 or start>=n or not np.isfinite(duration) or duration<0:raise ValueError("event time")
        if val in labels and (typ!=labels[val] or abs(duration-1)>.001):raise ValueError("MO/MI label mismatch")
        all_events.append((start,val,typ))
    if any(b[0]<a[0] for a,b in zip(all_events,all_events[1:])):raise ValueError("nonchronological markers")
    out=[];last_end=-1;block=-1;previous=None
    simultaneous={}
    for a,v,_ in all_events:simultaneous.setdefault(a,set()).add(v)
    for i,(start,val,typ) in enumerate(all_events):
        if previous is None or val!=previous[1] or start-previous[0]>3*fs:block+=1
        previous=(start,val,typ)
        if val not in labels or len(simultaneous[start])!=1 or start<last_end or start+fs>n:continue
        # Reject label-boundary crossings and conflicting simultaneous events.
        if any(v!=val for a,v,_ in all_events[i+1:] if start<=a<start+fs):continue
        out.append((start,int(val=="A22"),block));last_end=start+fs
    a=np.asarray(out,dtype=int)
    if a.ndim!=2 or min(np.bincount(a[:,1],minlength=2))<20:raise ValueError("insufficient pure-state trials")
    for b in np.unique(a[:,2]):
        if np.unique(a[a[:,2]==b,1]).size!=1:raise ValueError("expected pure-state block")
    return a

def verify_annotations(rows,onsets,codes,fs):
    """Match both source event lists with a one-sample export-rounding tolerance."""
    target={"A11","A22"}
    a=sorted((int(round(float(t)*fs)),str(v)) for t,v in zip(onsets,codes) if v in target)
    b=sorted((int(round(float(r["onset"])*fs)),r["value"]) for r in rows if r["value"] in target)
    if len(a)!=len(b) or any(v!=w or abs(t-u)>1 for (t,v),(u,w) in zip(a,b)):
        raise ValueError("BIDS and raw annotation clocks disagree")
    # Set physical marker sample from raw annotations, after checking source order.
    remap={}
    for (t,v),(u,w) in zip(a,b):remap.setdefault((u,w),[]).append(t)
    adjusted=[]
    for r in rows:
        k=(int(round(float(r["onset"])*fs)),r["value"])
        if r["value"] in target:
            r=dict(r,onset=str(remap[k].pop(0)/fs))
        adjusted.append(r)
    return adjusted

def extract(person,root,cache,prepare=False):
    import mne
    root=Path(root);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    m=manifest(root,prepare);stem=f"sub-{person:03d}/eeg/sub-{person:03d}_task-dribble"
    p={};checks={}
    for suffix in ("_eeg.set","_events.tsv","_events.json","_eeg.json","_channels.tsv"):
        p[suffix],checks[stem+suffix]=source(root,m,stem+suffix,prepare)
    meta=json.loads(p["_eeg.json"].read_text())
    if meta["SamplingFrequency"]!=1000 or meta["TaskName"]!="dribble" or not {"MO","MI"}<=set(meta["Conditions"]):raise ValueError("unexpected source protocol")
    with p["_events.tsv"].open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f,delimiter="\t"))
    with p["_channels.tsv"].open(encoding="utf-8-sig") as f:ch={r["name"].upper():r["type"] for r in csv.DictReader(f,delimiter="\t")}
    if not all(ch.get(c.upper())=="EEG" for c in dd.CHANNELS):raise ValueError("physical channel schema")
    # EEGLAB standard microvolt convention in MNE; BIDS channels.tsv unit n/a.
    # The amplitude screen is unchanged; no retrospective gain fitting.
    with mne.io.read_raw_eeglab(p["_eeg.set"],preload=True,verbose="ERROR") as raw:
        fs=int(raw.info["sfreq"])
        if fs!=1000:raise ValueError("clock")
        verified=verify_annotations(rows,raw.annotations.onset,raw.annotations.description,fs)
        a=trials(verified,fs,raw.n_times)
        boundaries=np.rint(raw.annotations.onset[np.asarray(raw.annotations.description)=="boundary"]*fs).astype(int)
        a=a[~np.any((a[:,0,None]<=boundaries)&(boundaries<a[:,0,None]+fs),axis=1)]
        if min(np.bincount(a[:,1],minlength=2))<20:raise ValueError("insufficient discontinuity-free support")
        power=dd.sample_power(raw,a[:,0])
    n=len(a);blank=np.full_like(power,np.nan);y=a[:,1];record=np.array([f"basket-{person}-block-{b}" for b in a[:,2]])
    r=dd.make_rows(power,blank,blank.copy(),y,np.where(y==1,"imagery","observation"),np.arange(n),np.zeros(n,int),
                   person,0,record,a[:,0]/max(1,a[-1,0]),"basket",a[:,2])
    f=cache/f"basket-{person}.npz";tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,**r);tmp.replace(f)
    f.with_suffix(".json").write_text(json.dumps(dict(schema=SCHEMA,source=VERSION,checksums=checks,person=person,windows=n,
        blocks=int(len(np.unique(a[:,2]))),unit="MNE EEGLAB microvolt convention; BIDS units n/a",
        randomized_identical_stimulus=False,reason="contiguous pure-state blocks, stimulus matching not documented"),indent=2)+"\n")
    return r

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--cache",type=Path,default=CACHE);a.add_argument("--prepare",action="store_true");args=a.parse_args()
    for p in PEOPLE:
        try:
            r=extract(p,args.root,args.cache,args.prepare);print("verified basket",p,len(r["y"]),flush=True)
        except Exception as e:print("excluded",p,type(e).__name__,str(e),flush=True)
