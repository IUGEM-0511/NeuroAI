"""v6.5 pinned real MI/SSVEP/P300 source windows, feature-only output.

Task labels are experimental assignments, not a causal ground truth for intent.
No ocular labels, no target sessions used in fitting.
"""
from pathlib import Path
from urllib.request import urlopen
import json,shutil
import numpy as np
from . import ocular_event_data as eye, spatial_ocular_benchmark as sb, source_demix_data as dm
from . import cognitive_evidence as ce

ROOT=Path("data/separability_v64")
SOURCES={"ssvep":("nm000310","v1.0.1"),"p300":("nm000136","v1.0.1")}
# Whole source-number blocks are held out conservatively even though
# identity linkage between native and MOABB-derived exports is not proven.
FIT_MI=(2,4,5,14,15,16,17,18,23)
FIT_COG=(2,4,5)
TUNE=(7,)
CHECK=(8,)
HELD_MI=((6,1),(10,1),(10,2),(11,1),(19,1),(20,1))
HELD_COG={"ssvep":(6,10,11),"p300":(6,10,11,19,20)}

def manifest(task,root,prepare):
    ds,ver=SOURCES[task];f=root/f"{ds}-{ver}.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(f"https://data.nemar.org/{ds}/{ver}/manifest.json",timeout=60) as z:f.write_bytes(z.read())
    return {r["path"]:r for r in json.loads(f.read_text())}

def fetch(task,root,row,prepare):
    ds,ver=SOURCES[task];p=root/row["path"]
    if row["bytes_url"]!=f"https://data.nemar.org/{ds}/{ver}/"+row["path"]:raise ValueError("unpinned URL")
    if not p.exists():
        if not prepare:raise FileNotFoundError(p)
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
        with urlopen(row["bytes_url"],timeout=240) as o,tmp.open("wb") as f:shutil.copyfileobj(o,f,2**20)
        sb.sha_file(tmp,row);tmp.replace(p)
    sb.sha_file(p,row);return p

def events_windows(onset,duration,task,n,fs):
    """SSVEP within stimulus epochs. P300 nonoverlapping 1s flash-containing
    windows within clusters (gap >2s starts a new cluster). No repeated ERP
    windows are treated as independent observations."""
    onset=np.asarray(onset,float);duration=np.asarray(duration,float)
    if len(onset)!=len(duration) or not len(onset) or not np.isfinite(onset).all() or not np.isfinite(duration).all() or np.any(np.diff(onset)<=0) or np.any(duration<0):raise ValueError("event timing")
    starts=[];groups=[];phase=[]
    if task=="ssvep":
        for i,a in enumerate(onset):
            end=min(a+duration[i],onset[i+1] if i+1<len(onset) else n/fs)
            for ph in range(max(0,int(np.floor(end-a+1e-8)))):
                st=int(round((a+ph)*fs))
                if st>=0 and st+fs<=n:starts.append(st);groups.append(i);phase.append(ph)
    elif task=="p300":
        breaks=np.r_[0,np.flatnonzero(np.diff(onset)>2.)+1,len(onset)]
        for k,(l,r) in enumerate(zip(breaks[:-1],breaks[1:])):
            a=onset[l];end=min(onset[r-1]+1.,onset[r] if r<len(onset) else n/fs)
            for ph in range(max(0,int(np.floor(end-a+1e-8)))):
                st=int(round((a+ph)*fs))
                if st>=0 and st+fs<=n and np.any((onset[l:r]>=st/fs-1e-8)&(onset[l:r]<st/fs+1-1e-8)):
                    starts.append(st);groups.append(k);phase.append(ph)
    else:raise ValueError("task")
    if not starts or np.any(np.diff(starts)<fs):raise ValueError("overlapping/absent windows")
    return np.array(starts),np.array(groups),np.array(phase)

def from_raw(raw,starts,y,kind,trial,phase,person,session,domain):
    # Identical physical EEG montage across tasks. Optional measured HEO
    # is an audit covariate only; never impute a missing ocular channel.
    from scipy.signal import resample_poly
    from . import ocular_correction as oc
    names={k.upper():k for k in raw.ch_names};montage=(*eye.NAMES,"O1","Oz","O2")
    if not all(k.upper() in names for k in montage):raise ValueError("Montage missing")
    fs=int(raw.info["sfreq"])
    if fs not in (1000,160) or fs!=raw.info["sfreq"]:raise ValueError("sample rate")
    x=raw.get_data(picks=[names[k.upper()] for k in montage])*1e6
    starts=np.asarray(starts,int);n=len(starts)
    g=np.gcd(fs,250)
    x=oc.windows(x,starts,fs)
    x=resample_poly(oc.center(x),250//g,fs//g,axis=2,padtype="line")
    eog=np.full(n,np.nan)
    if "HEO" in names:
        e=raw.get_data(picks=[names["HEO"]])*1e6
        e=resample_poly(oc.center(oc.windows(e,starts,fs)),250//g,fs//g,axis=2,padtype="line")
        eog=np.sqrt(np.mean(e**2,axis=(1,2)))
    z=ce.features(x,montage,250)
    z.update(y=np.asarray(y,int),kind=np.asarray(kind),trial=np.asarray(trial,int),phase=np.asarray(phase,int),start=starts/fs,
        person=np.full(n,person),session=np.full(n,session),domain=np.full(n,domain),record=np.full(n,f"{domain}-{person}-{session}"),
        eog_rms=eog)
    z["valid"]=np.isfinite(z["motor"]).all(1)&np.isfinite(z["local"]).all(1)&np.isfinite(z["topo"]).all(1)
    return z

def motor(person,day,prepare=False,extractor=None):
    import mne
    m=eye.manifest(prepare)
    prefix=f"sourcedata/S{person:02d}/Sess{day:02d}/"
    files=[k for k in m if k.startswith(prefix) and k.endswith(".bdf")]
    if len(files)!=1:raise ValueError(f"MI native source {person}:{day}")
    bdf=files[0];ann=bdf[:-4]+"_annotations.json"
    p=eye.fetch(m,bdf,prepare);a=eye.fetch(m,ann,prepare)
    raw=mne.io.read_raw_bdf(p,verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"]);n=raw.n_times
        if fs!=1000 or raw.info["meas_date"] is None:raise ValueError("MI sample clock")
        allann=json.loads(a.read_text());imag=[v for v in allann if v["phase"]=="imagery"]
        ts=np.rint(np.array([v["onset"] for v in imag])*fs).astype(int);ys=np.array([v["event_code"] for v in imag],int)
        q=np.isin(raw.annotations.description,["left_hand","right_hand"])
        if len(ts)!=40 or not np.array_equal(np.rint(raw.annotations.onset[q]*fs).astype(int),ts) or not np.array_equal(np.where(raw.annotations.description[q]=="left_hand",1,2),ys) or any((ys==k).sum()!=20 for k in (1,2)) or any(v["duration"]!=4 for v in imag):raise ValueError("MI cue labels")
        starts=[];y=[];kind=[];tr=[];phase=[]
        for j,(a,c) in enumerate(zip(ts,ys,strict=True)):
            last=ts[j+1]-2*fs if j+1<len(ts) else n
            rest=next(v["duration"] for v in allann if v["trial_count"]==imag[j]["trial_count"] and v["phase"]=="rest")
            for ph in range(-2,5):
                st=a+ph*fs
                if st<0 or st+fs>min(last,n) or (ph==4 and rest<1):continue
                starts.append(st);tr.append(j);phase.append(ph);y.append(0 if ph<0 or ph>=4 else c)
                kind.append("fixation" if ph<0 else "rest" if ph>=4 else "hand")
        z=(from_raw if extractor is None else extractor)(raw,np.array(starts),y,kind,tr,phase,person,day,"mi")
        return z,dict(dataset=eye.DS,version=eye.VER,person=person,day=day,date=raw.info["meas_date"].date().isoformat(),source={bdf:m[bdf]["checksum"],ann:m[ann]["checksum"]},events=len(ts))
    finally:raw.close()

def cognitive(task,person,session,root=ROOT,prepare=False,extractor=None):
    import mne,pandas as pd
    root=Path(root);ds,ver=SOURCES[task];m=manifest(task,root,prepare)
    stem=f"sub-{person}/ses-{session}/eeg/sub-{person}_ses-{session}_task-{task}_run-0"
    suff=("_eeg.bdf","_events.tsv","_channels.tsv","_eeg.json")
    paths={s:fetch(task,root,m[stem+s],prepare) for s in suff}
    raw=mne.io.read_raw_bdf(paths["_eeg.bdf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"])
        if fs!=1000:raise ValueError("cognitive sample rate")
        ev=pd.read_csv(paths["_events.tsv"],sep="\t")
        expected=[1,2,3,4] if task=="ssvep" else [1,2]
        if not len(ev) or not np.isin(ev.value,expected).all() or not np.array_equal(np.rint(ev.onset*fs).astype(int),ev["sample"].to_numpy()):raise ValueError("cognitive event schema")
        # BDF and event table must agree on the complete recorded event list.
        if not np.array_equal(np.rint(raw.annotations.onset*fs).astype(int),ev["sample"].to_numpy()):raise ValueError("BDF/event onset mismatch")
        starts,tr,phase=events_windows(ev.onset,ev.duration,task,raw.n_times,fs)
        z=(from_raw if extractor is None else extractor)(raw,starts,np.zeros(len(starts),int),np.full(len(starts),task),tr,phase,person,session,task)
        return z,dict(dataset=ds,version=ver,person=person,session=session,events=len(ev),
            event_counts={str(k):int((ev.value==k).sum()) for k in expected},source={s:m[stem+s]["checksum"] for s in suff})
    finally:raw.close()

EXT_DS="on004362";EXT_VER="v2.0.0"
EXT_PEOPLE=(103,104,107);EXT_RUNS=(1,2,4,6,8,10,12,14)
def external(person,run,root=Path("data/cognitive_v65"),prepare=False,extractor=None):
    """Independent EEGMMIDB device and study. Rest, left/right MI and
    both-fists/feet MI as non-target tasks; no physical EOG channel."""
    import mne,pandas as pd
    root=Path(root);f=root/f"{EXT_DS}-{EXT_VER}.json";base=f"https://data.nemar.org/{EXT_DS}/{EXT_VER}"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(base+"/manifest.json",timeout=60) as z:f.write_bytes(z.read())
    manifest={r["path"]:r for r in json.loads(f.read_text())}
    stem=f"sub-{person:03d}/eeg/sub-{person:03d}_task-motion_run-{run}"
    suf=("_eeg.set","_events.tsv","_channels.tsv","_eeg.json")
    paths={}
    for s in suf:
        k=stem+s;r=manifest[k];p=root/EXT_DS/k
        if r["bytes_url"]!=base+"/"+k:raise ValueError("external source URL")
        if not p.exists():
            if not prepare:raise FileNotFoundError(p)
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
            with urlopen(r["bytes_url"],timeout=180) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w,2**20)
            sb.sha_file(tmp,r);tmp.replace(p)
        sb.sha_file(p,r);paths[s]=p
    raw=mne.io.read_raw_eeglab(paths["_eeg.set"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"]);n=raw.n_times
        if fs!=160:raise ValueError("EEGMMIDB rate")
        ev=pd.read_csv(paths["_events.tsv"],sep="\t")
        if not len(ev) or not np.array_equal(np.rint(ev.onset*fs).astype(int),ev["sample"].to_numpy()):raise ValueError("external events")
        expected="BASE"+str(run)+"T" if run in (1,2) else "TASK2T" if run in (4,8,12) else "TASK4T"
        values=np.array([str(x) for x in ev.value])
        if not np.array_equal(np.rint(raw.annotations.onset*fs).astype(int),ev["sample"].to_numpy()) or not np.array_equal(raw.annotations.description,values):raise ValueError("external annotation mismatch")
        if not all(k.startswith(expected) and k[-1] in "012" for k in values):raise ValueError("external code")
        starts=[];y=[];kind=[];tr=[];phase=[]
        for i,(st,v) in enumerate(zip(ev["sample"],values,strict=True)):
            end=int(ev["sample"].iloc[i+1]) if i+1<len(ev) else n
            code=int(v[-1]);label=code if run in (4,8,12) else 0
            name=("eyes_open" if run==1 else "eyes_closed") if run in (1,2) else "rest" if code==0 else "hand" if label>0 else "both_hands" if code==1 else "feet"
            # For active MI segments take the first 4 complete one-second
            # windows to match the MI trial metric; use all baseline rest.
            for ph in range(min((end-int(st))//fs,4) if code else (end-int(st))//fs):
                starts.append(int(st)+ph*fs);y.append(label);kind.append(name);tr.append(i);phase.append(ph)
        if not starts or np.any(np.diff(starts)<fs):raise ValueError("external window order")
        z=(from_raw if extractor is None else extractor)(raw,np.array(starts),y,kind,tr,phase,person,run,"external")
        return z,dict(dataset=EXT_DS,version=EXT_VER,person=person,run=run,events=len(ev),source={s:manifest[stem+s]["checksum"] for s in suf})
    finally:raw.close()
