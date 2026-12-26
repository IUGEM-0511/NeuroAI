"""Verified source readers with v6.6 independently qualified features."""
from pathlib import Path
import json
import numpy as np
from scipy.signal import resample_poly
from . import ocular_correction as oc, cognitive_evidence_data as source, module_transfer as mt
from .delayed_intent_benchmark import lock

def extract(raw,starts,y,kind,trial,phase,person,session,domain):
    names={k.upper():k for k in raw.ch_names};want=[k for k in mt.CHANNELS if k.upper() in names]
    if not want:raise ValueError("no requested physical EEG channels")
    fs=int(raw.info["sfreq"])
    if fs!=raw.info["sfreq"]:raise ValueError("nonintegral source sample clock")
    x=raw.get_data(picks=[names[k.upper()] for k in want])*1e6
    starts=np.asarray(starts,int);n=len(starts);g=np.gcd(fs,250)
    x=resample_poly(oc.center(oc.windows(x,starts,fs)),250//g,fs//g,axis=2,padtype="line")
    z=mt.features(x,want,250)
    z.update(y=np.array(y,int),kind=np.array(kind),trial=np.array(trial,int),phase=np.array(phase,int),
        start=starts/fs,person=np.full(n,person),session=np.full(n,session),domain=np.full(n,domain),
        record=np.full(n,f"{domain}-{person}-{session}"))
    return z

def load(task,p,s,cache,prepare=False):
    stem=f"{task}-{p}-{s}";f=cache/f"{stem}.npz";m=cache/f"{stem}.json"
    if f.exists() and m.exists():
        with np.load(f,allow_pickle=False) as a:r={k:a[k] for k in a.files}
        return r,json.loads(m.read_text())
    if task=="mi":r,meta=source.motor(p,s,prepare,extractor=extract)
    elif task=="external":r,meta=source.external(p,s,prepare=prepare,extractor=extract)
    else:r,meta=source.cognitive(task,p,s,prepare=prepare,extractor=extract)
    cache.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**r);lock(m,meta)
    print("SOURCE",stem,mt.quality(r),flush=True)
    return r,meta
