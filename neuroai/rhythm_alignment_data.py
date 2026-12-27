"""v6.7 true time-domain reference extraction, pinned source recordings.

No future-window statistics: each reference window finishes before the
current decision window starts. Event anchors are experimental timing, not
latent intention; a rolling reference does not require event timing.
"""
import json
from pathlib import Path
from urllib.request import urlopen
import shutil
import numpy as np
from scipy.signal import resample_poly
from . import ocular_correction as oc, module_transfer as mt, cognitive_evidence_data as source
from . import spatial_ocular_benchmark as sb
from .delayed_intent_benchmark import lock

DREYER_ROOT=Path("data/rhythm_v67/dreyer")
DREYER_DS="nm000250";DREYER_VER="v1.0.6"
MODES=("abs","rolling","event","hybrid")

def reference_ends(starts,phase,fs,anchors=None):
    starts=np.asarray(starts,int);phase=np.asarray(phase,int)
    if starts.ndim!=1 or starts.shape!=phase.shape or fs<=0 or np.any(starts<0):raise ValueError("clock")
    a=starts-phase*fs if anchors is None else np.asarray(anchors,int)
    if a.shape!=starts.shape:raise ValueError("anchor shape")
    return {"rolling":starts,"event":np.minimum(starts,a)}

def extract(raw,starts,y,kind,trial,phase,person,session,domain,anchors=None,reference_diagnostics=False):
    names={k.upper():k for k in raw.ch_names};want=[k for k in mt.CHANNELS if k.upper() in names]
    if not want:raise ValueError("no physical montage")
    fs=int(raw.info["sfreq"])
    if fs!=raw.info["sfreq"]:raise ValueError("nonintegral sample clock")
    starts=np.asarray(starts,int);n=len(starts);g=np.gcd(fs,250)
    if len(starts)==0 or np.any(starts+fs>raw.n_times) or np.any(np.diff(starts)<fs):raise ValueError("decision windows must be disjoint")
    ends=reference_ends(starts,phase,fs,anchors)
    # Only real, full, preceding one-second segments; no fabricated history.
    refs={k:np.c_[v-2*fs,v-fs] for k,v in ends.items()}
    allstarts=np.unique(np.concatenate([starts]+[a[a>=0] for a in refs.values()]))
    x=raw.get_data(picks=[names[k.upper()] for k in want])*1e6
    x=resample_poly(oc.center(oc.windows(x,allstarts,fs)),250//g,fs//g,axis=2,padtype="line")
    u=mt.features(x,want,250)
    idx=np.searchsorted(allstarts,starts);z={}
    for k in mt.GROUPS:
        a=u[k][idx].copy();z["abs_"+k]=a
        for mode,ref in refs.items():
            b=np.full_like(a,np.nan);q=(ref>=0).all(1)
            pair_diff=np.full_like(a,np.nan)
            if q.any():
                ii=np.searchsorted(allstarts,ref[q]);v=u[k][ii]
                # Strictly two measured/screened references; neither a failed
                # channel nor an unavailable reference is imputed.
                valid=np.isfinite(v).all((1,2))&np.isfinite(a[q]).all(1)
                bx=np.full_like(a[q],np.nan);bx[valid]=a[q][valid]-v[valid].mean(1)
                b[q]=bx
                # Two directly measured reference segments, not their mean.
                pair_diff[q]=np.abs(v[:,0]-v[:,1])
            z[mode+"_"+k]=b
            if reference_diagnostics:z["refdiff_"+mode+"_"+k]=pair_diff
        z["hybrid_"+k]=np.c_[a,z["rolling_"+k],z["event_"+k]]
    z.update(y=np.asarray(y,int),kind=np.asarray(kind),trial=np.asarray(trial,int),phase=np.asarray(phase,int),
        start=starts/fs,ref_rolling_end=ends["rolling"]/fs,ref_event_end=ends["event"]/fs,
        person=np.full(n,person),session=np.full(n,session),domain=np.full(n,domain),
        record=np.full(n,f"{domain}-{person}-{session}"))
    return z

def dreyer(person,run,root=DREYER_ROOT,prepare=False,extractor=extract):
    """Independent published g.USBAmp study; BIDS cue/physical annotations agree.
    Only three late 1-s MI windows after 1.25-s cue and two pre-cue fixation
    windows. Fixation is a nonmotor proxy, not continuous free cognition.
    """
    import mne,pandas as pd
    root=Path(root);f=root/"manifest.json";base=f"https://data.nemar.org/{DREYER_DS}/{DREYER_VER}"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(base+"/manifest.json",timeout=60) as z:f.write_bytes(z.read())
    manifest={v["path"]:v for v in json.loads(f.read_text())}
    acq=f"R{run}"+("acquisition" if run<=2 else "online")
    stem=f"sub-{person}/ses-0/eeg/sub-{person}_ses-0_task-imagery_acq-{acq}_run-{run-1}"
    suffixes=("_eeg.bdf","_events.tsv","_events.json","_channels.tsv","_eeg.json");paths={}
    for suffix in suffixes:
        key=stem+suffix;r=manifest[key];p=root/"raw"/key
        if r["bytes_url"]!=base+"/"+key:raise ValueError("unverified Dreyer URL")
        if not p.exists():
            if not prepare:raise FileNotFoundError(p)
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
            with urlopen(r["bytes_url"],timeout=180) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w,2**20)
            sb.sha_file(tmp,r);tmp.replace(p)
        sb.sha_file(p,r);paths[suffix]=p
    raw=mne.io.read_raw_bdf(paths["_eeg.bdf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"]);native=json.loads(paths["_eeg.json"].read_text(encoding="utf-8-sig"))
        if fs!=512 or raw.info["sfreq"]!=fs or native["SamplingFrequency"]!=fs:raise ValueError("Dreyer clock")
        ev=pd.read_csv(paths["_events.tsv"],sep="\t",encoding="utf-8-sig");table=pd.read_csv(paths["_channels.tsv"],sep="\t",encoding="utf-8-sig")
        if len(ev)!=40 or not np.isin(ev.value,[1,2]).all() or not np.array_equal(ev.trial_type,np.where(ev.value==1,"left_hand","right_hand")) or not np.allclose(ev.duration,5):raise ValueError("Dreyer cue schema")
        if set(table.name)!=set(raw.ch_names):raise ValueError("Dreyer channel mismatch")
        t=np.rint(ev.onset*fs).astype(int).to_numpy()
        if not np.array_equal(t,ev["sample"].to_numpy()):raise ValueError("Dreyer event sample mismatch")
        ann=raw.annotations
        # MNE BDF annotation descriptions are checked in addition to pinned TSV.
        q=np.isin(ann.description,["left_hand","right_hand","1","2"])
        if q.sum()!=40 or not np.array_equal(np.rint(ann.onset[q]*fs).astype(int),t):
            raise ValueError("Dreyer native annotation mismatch")
        lab=np.where(np.isin(ann.description[q],["1","left_hand"]),1,2)
        if not np.array_equal(lab,ev.value.to_numpy()):raise ValueError("Dreyer native class mismatch")
        st=[];yy=[];kind=[];trial=[];phase=[];a=[]
        for j,(s,c) in enumerate(zip(t,ev.value,strict=True)):
            for ph,offset in ((-2,-2.),(-1,-1.),(0,1.5),(1,2.5),(2,3.5)):
                k=s+int(offset*fs)
                if k<0 or k+fs>raw.n_times:continue
                if ph<0 and j and k<t[j-1]+5*fs:continue
                st.append(k);yy.append(int(c) if ph>=0 else 0);kind.append("hand" if ph>=0 else "fixation")
                trial.append(j);phase.append(ph);a.append(s)
        z=extractor(raw,st,yy,kind,trial,phase,person,run,"dreyer",anchors=a)
        return z,dict(dataset=DREYER_DS,version=DREYER_VER,person=person,run=run,events=len(ev),rate=fs,
                      source={s:manifest[stem+s]["checksum"] for s in suffixes})
    finally:raw.close()

def load(task,p,s,cache,prepare=False):
    stem=f"{task}-{p}-{s}";f=cache/f"{stem}.npz";m=cache/f"{stem}.json"
    if f.exists() and m.exists():
        with np.load(f,allow_pickle=False) as a:r={k:a[k] for k in a.files}
        return r,json.loads(m.read_text())
    if task=="mi":r,meta=source.motor(p,s,prepare,extractor=extract)
    elif task=="external":r,meta=source.external(p,s,prepare=prepare,extractor=extract)
    elif task=="dreyer":r,meta=dreyer(p,s,prepare=prepare)
    else:r,meta=source.cognitive(task,p,s,prepare=prepare,extractor=extract)
    cache.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**r);lock(m,meta)
    print("SOURCE",stem,"windows",len(r["y"]),"absolute/relative motor valid",int(np.isfinite(r["abs_motor"]).all(1).sum()),int(np.isfinite(r["event_motor"]).all(1).sum()),flush=True)
    return r,meta
