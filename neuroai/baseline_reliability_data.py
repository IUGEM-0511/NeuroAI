"""v6.8 pinned new real-data sources and direct reference-pair diagnostics."""
from pathlib import Path
import json,shutil
from urllib.request import urlopen
import numpy as np
from . import rhythm_alignment_data as rd, cognitive_evidence_data as source
from .spatial_ocular_benchmark import sha_file
from .delayed_intent_benchmark import lock

LEE_DS="nm000327";LEE_VER="v1.0.0"
LEE_ROOT=Path("data/baseline_v68/leeuwis")

def diagnostic_extract(*args,**kwargs):
    return rd.extract(*args,**kwargs,reference_diagnostics=True)

def leeuwis(person,run,root=LEE_ROOT,prepare=False):
    """Concatenated 8-s source epochs. Never reference across EDGE boundaries.
    Pre-cue -2/-1 s = nonmotor experimental proxy; not continuous rest.
    Four 1-s later task windows. Missing parietal/occipital channels remain NaN.
    """
    import pandas as pd,mne
    root=Path(root);mf=root/"manifest.json";base=f"https://data.nemar.org/{LEE_DS}/{LEE_VER}"
    if not mf.exists():
        if not prepare:raise FileNotFoundError(mf)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(base+"/manifest.json",timeout=90) as z:mf.write_bytes(z.read())
    rows={r["path"]:r for r in json.loads(mf.read_text())}
    acq="calib" if run==0 else f"feedback{run}"
    stem=f"sub-{person}/ses-0/eeg/sub-{person}_ses-0_task-imagery_acq-{acq}_run-{run}"
    paths={}
    for s in ("_eeg.edf","_events.tsv","_events.json","_channels.tsv","_eeg.json"):
        k=stem+s;row=rows[k];p=root/"raw"/k
        if row["bytes_url"]!=base+"/"+k:raise ValueError("non-pinned source URL")
        if not p.exists():
            if not prepare:raise FileNotFoundError(p)
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
            with urlopen(row["bytes_url"],timeout=180) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w,2**20)
            sha_file(tmp,row);tmp.replace(p)
        sha_file(p,row);paths[s]=p
    raw=mne.io.read_raw_edf(paths["_eeg.edf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"]);meta=json.loads(paths["_eeg.json"].read_text())
        if fs!=250 or fs!=raw.info["sfreq"] or meta["SamplingFrequency"]!=fs:raise ValueError("Leeuwis clock")
        table=pd.read_csv(paths["_channels.tsv"],sep="\t");ev=pd.read_csv(paths["_events.tsv"],sep="\t")
        if set(table.name)!=set(raw.ch_names):raise ValueError("Leeuwis physical montage")
        if not np.array_equal(np.rint(ev.onset*fs).astype(int),ev["sample"]):raise ValueError("event clock")
        q=ev.trial_type.isin(["left_hand","right_hand"]);mi=ev[q]
        if len(mi)!=40 or not np.allclose(mi.duration,4.996) or not np.array_equal(mi.value,np.where(mi.trial_type=="left_hand",2,3)):raise ValueError("Leeuwis event labels")
        ann=raw.annotations
        a=np.isin(ann.description,["left_hand","right_hand"])
        if a.sum()!=40 or not np.array_equal(np.rint(ann.onset[a]*fs).astype(int),mi["sample"]) or not np.array_equal(ann.description[a],mi.trial_type):
            raise ValueError("Leeuwis EDF annotation mismatch")
        eb=ann.description=="EDGE boundary"
        if not np.array_equal(np.rint(ann.onset[eb]*fs).astype(int),ev.loc[ev.trial_type=="EDGE boundary","sample"]):raise ValueError("Leeuwis boundary annotation mismatch")
        starts=[];y=[];kind=[];tr=[];phase=[];anchors=[];edges=[]
        boundaries=np.r_[0,ev.loc[ev.trial_type=="EDGE boundary","sample"].to_numpy(),raw.n_times]
        for j,(cue,label) in enumerate(zip(mi["sample"],mi.value,strict=True)):
            edge=boundaries[boundaries<=cue].max();end=boundaries[boundaries>cue].min()
            for ph,offset in ((-2,-2.),(-1,-1.),(0,.5),(1,1.5),(2,2.5),(3,3.5)):
                start=cue+int(offset*fs)
                if start<edge or start+fs>end:continue
                starts.append(start);y.append(0 if ph<0 else int(label)-1);kind.append("precue" if ph<0 else "hand")
                tr.append(j);phase.append(ph);anchors.append(cue);edges.append(edge)
        z=diagnostic_extract(raw,starts,y,kind,tr,phase,person,run,"leeuwis",anchors=anchors)
        for mode in ("rolling","event"):
            bad=z["ref_"+mode+"_end"]-2<np.asarray(edges)/fs-1e-8
            for key in rd.mt.GROUPS:
                z[mode+"_"+key][bad]=np.nan;z["refdiff_"+mode+"_"+key][bad]=np.nan
        for key in rd.mt.GROUPS:z["hybrid_"+key]=np.c_[z["abs_"+key],z["rolling_"+key],z["event_"+key]]
        return z,dict(dataset=LEE_DS,version=LEE_VER,person=person,run=run,events=len(mi),rate=fs,source={s:rows[stem+s]["checksum"] for s in paths})
    finally:raw.close()

def load(task,p,s,cache,prepare=False):
    f=cache/f"{task}-{p}-{s}.npz";m=f.with_suffix(".json")
    if f.exists() and m.exists():
        with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
        return r,json.loads(m.read_text())
    if task=="dreyer":r,metadata=rd.dreyer(p,s,prepare=prepare,extractor=diagnostic_extract)
    elif task=="external":r,metadata=source.external(p,s,prepare=prepare,extractor=diagnostic_extract)
    elif task=="leeuwis":r,metadata=leeuwis(p,s,prepare=prepare)
    else:r,metadata=source.cognitive(task,p,s,prepare=prepare,extractor=diagnostic_extract)
    cache.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**r);lock(m,metadata)
    print("SOURCE",task,p,s,len(r["y"]),flush=True)
    return r,metadata
