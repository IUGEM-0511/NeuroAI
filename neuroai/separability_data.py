"""Pinned novel SSVEP non-MI challenge, no claim of optical source labels."""
import json,shutil
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import spatial_ocular_benchmark as sb, source_demix_data as dm
DS="nm000310";VER="v1.0.1";BASE=f"https://data.nemar.org/{DS}/{VER}"
def fetch(root,row,prepare):
    p=root/row["path"]
    if row["bytes_url"]!=BASE+"/"+row["path"]:raise ValueError("unpinned URL")
    if not p.exists():
        if not prepare:raise FileNotFoundError(p)
        p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+".part")
        with urlopen(row["bytes_url"],timeout=180) as r,temp.open("wb") as w:shutil.copyfileobj(r,w,2**20)
        sb.sha_file(temp,row);temp.replace(p)
    sb.sha_file(p,row);return p
def ssvep(person,session,root,prepare=False):
    import mne,pandas as pd
    root=Path(root);f=root/f"{DS}-{VER}.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(BASE+"/manifest.json",timeout=60) as z:f.write_bytes(z.read())
    manifest={r["path"]:r for r in json.loads(f.read_text())}
    stem=f"sub-{person}/ses-{session}/eeg/sub-{person}_ses-{session}_task-ssvep_run-0"
    suffixes=("_eeg.bdf","_events.tsv","_channels.tsv","_eeg.json")
    paths={s:fetch(root,manifest[stem+s],prepare) for s in suffixes}
    raw=mne.io.read_raw_bdf(paths["_eeg.bdf"],verbose="ERROR")
    try:
        names={k.upper():k for k in raw.ch_names}
        needed=[*dm.eye.NAMES,"HEO"]
        if not all(k.upper() in names for k in needed):raise ValueError("SSVEP montage differs: "+str(raw.ch_names))
        fs=int(raw.info["sfreq"])
        if fs!=1000:raise ValueError("SSVEP sample rate")
        x=raw.get_data(picks=[names[k.upper()] for k in dm.eye.NAMES])*1e6
        e=raw.get_data(picks=[names["HEO"]])*1e6
        events=pd.read_csv(paths["_events.tsv"],sep="\t")
        if not (0<len(events)<=48) or not np.isfinite(events.onset).all() or not np.isfinite(events.duration).all() or not np.all(np.diff(events.onset)>0) or not np.isin(events.value,[1,2,3,4]).all() or not np.array_equal(np.rint(events.onset*fs).astype(int),events["sample"]):raise ValueError("unexpected SSVEP event schema")
        # Fixed one-second nonoverlapping windows fully within recorded stimulation epochs.
        starts=[];tr=[];phase=[]
        for i,row in enumerate(events.itertuples()):
            stop=min(row.onset+row.duration,events.onset.iloc[i+1] if i+1<len(events) else raw.n_times/fs)
            for ph in range(max(0,int(np.floor(stop-row.onset+1e-8)))):
                start=round((row.onset+ph)*fs)
                if start>=0 and start+fs<=raw.n_times:
                    starts.append(start/fs);tr.append(i);phase.append(ph)
        if not starts or np.any(np.diff(starts)<1-1e-8):raise ValueError("SSVEP epochs absent or overlap")
        n=len(starts);r=dm.make_rows(x,e,fs,starts,np.full(n,-1),np.zeros((n,250)),extra=dict(y=np.zeros(n,int),kind=np.full(n,"ssvep"),trial=np.array(tr),phase=np.array(phase),run=np.full(n,session)))
    finally:raw.close()
    return r,dict(dataset=DS,version=VER,person=person,session=session,events=len(events),nominal_trials=48,source={s:manifest[stem+s]["checksum"] for s in suffixes})
