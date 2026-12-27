"""v6.9 native source and matched task-phase extraction.

The NEMAR BIDS export for BNCI2015-004 uses ambiguous semantic task names;
only the original MAT file class dictionary is used. No fabricated references.
"""
import json,shutil
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import rhythm_alignment_data as rd, baseline_reliability_data as bd
from .spatial_ocular_benchmark import sha_file
from .delayed_intent_benchmark import lock

DS="nm000144";VER="v1.0.2"
ROOT=Path("data/phase_v69/scherer")
PEOPLE="ACDEFGHJL"
CHANNELS=("AFz","F7","F3","Fz","F4","F8","FC3","FCz","FC4","T3","C3","Cz","C4","T4","CP3","CPz","CP4","P7","P5","P3","P1","Pz","P2","P4","P6","P8","PO3","PO4","O1","O2")
# These are native class names, not the converted BIDS names math/count/baseline.
ALIASES={"wordass":"word","wordassociation":"word","word":"word",
         "subtraction":"subtraction","mentalsubtraction":"subtraction","sub":"subtraction",
         "navigation":"navigation","spatialnavigation":"navigation","nav":"navigation",
         "righthand":"hand","righthandimagery":"hand","hand":"hand","handimagery":"hand",
         "feet":"feet","feetimagery":"feet","bothfeet":"feet","foot":"feet"}
def semantic_classes(classes):
    names=[str(a).strip() for a in np.atleast_1d(classes)]
    canon=[ALIASES.get("".join(c.lower() for c in a if c.isalnum())) for a in names]
    if len(canon)!=5 or set(canon)!={"word","subtraction","navigation","hand","feet"}:
        raise ValueError(f"Unverified native class semantics: {names}")
    return names,canon

def manifest(root,prepare):
    base=f"https://data.nemar.org/{DS}/{VER}";root=Path(root);f=root/"manifest.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(base+"/manifest.json",timeout=60) as z:f.write_bytes(z.read())
    return {r["path"]:r for r in json.loads(f.read_text())}

def source(p,root=ROOT,prepare=False):
    if p<1 or p>len(PEOPLE):raise ValueError("subject")
    root=Path(root);name=f"sourcedata/{PEOPLE[p-1]}.mat";row=manifest(root,prepare)[name]
    if row["bytes_url"]!=f"https://data.nemar.org/{DS}/{VER}/{name}":raise ValueError("unpinned native file")
    f=root/"raw"/name
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(".part")
        with urlopen(row["bytes_url"],timeout=300) as z,tmp.open("wb") as w:shutil.copyfileobj(z,w,2**20)
        sha_file(tmp,row);tmp.replace(f)
    sha_file(f,row)
    return f,row

def native_windows(trial,y,n,fs,classes):
    trial=np.asarray(trial,int);y=np.asarray(y,int);st=[];labels=[];kind=[];tr=[];phase=[];anchors=[]
    if len(trial)!=len(y) or len(trial)==0 or np.any(np.diff(trial)<7*fs) or np.any(trial<2*fs) or np.any(trial+7*fs>n):
        raise ValueError("native trial timing")
    if not np.isin(y,np.arange(1,6)).all() or set(y)!=set(range(1,6)):raise ValueError("native trial codes")
    # Four nonoverlapping seconds +3 to +7 from native marker.
    # The earlier 2s event reference is measured, not proven rest.
    for i,(a,label) in enumerate(zip(trial,y,strict=True)):
        k=classes[label-1]
        for ph in range(4):
            st.append(int(a+(ph+3)*fs));labels.append(2 if k=="hand" else 0)
            kind.append(k);tr.append(i);phase.append(ph);anchors.append(a)
    return st,labels,kind,tr,phase,anchors

def native(p,root=ROOT,prepare=False):
    import mne
    from scipy.io import loadmat
    path,row=source(p,root,prepare)
    blocks=np.atleast_1d(loadmat(path,variable_names=["data"],squeeze_me=True,struct_as_record=False)["data"])
    if len(blocks)!=2:raise ValueError("Expected exactly two source sessions")
    out=[]
    for session,b in enumerate(blocks):
        fs=int(b.fs)
        if fs!=256 or float(b.fs)!=fs:raise ValueError("native sample rate")
        x=np.asarray(b.X)
        if x.ndim!=2 or x.shape[1]!=len(CHANNELS):raise ValueError(f"native physical montage {x.shape}")
        native_names,classes=semantic_classes(b.classes)
        t=np.atleast_1d(b.trial).astype(int)-1;y=np.atleast_1d(b.y).astype(int)
        a=tuple(native_windows(t,y,len(x),fs,classes));st,labels,kind,tr,ph,anchors=a
        # Published source channel order and EEG microvolt units; no reconstructed channels.
        raw=mne.io.RawArray(x.T*1e-6,mne.create_info(list(CHANNELS),fs,"eeg"),verbose="ERROR")
        z=rd.extract(raw,st,labels,kind,tr,ph,p,session,"scherer",anchors=anchors,reference_diagnostics=True)
        artifact=np.atleast_1d(getattr(b,"artifacts",np.zeros(len(t),int)))
        if len(artifact)!=len(t) or not np.isin(artifact,[0,1]).all():raise ValueError("artifact labels")
        # Preserve denominators. Source-marked artifact groups get no scores.
        bad=artifact[np.asarray(tr)]!=0
        for key in z:
            if key.startswith(("abs_","event_","rolling_","hybrid_","refdiff_")):z[key][bad]=np.nan
        meta=dict(dataset=DS,version=VER,source=row["path"],checksum=row["checksum"],person=p,session=session,
                  original_classes=native_names,canonical_classes=classes,rate=fs,trials=len(t),
                  artifact_trials=int(artifact.sum()),class_counts={k:int((y==i+1).sum()) for i,k in enumerate(classes)})
        out.append((z,meta));raw.close()
    return out

def cache_native(p,cache,root=ROOT,prepare=False):
    cache.mkdir(parents=True,exist_ok=True)
    if all((cache/f"scherer-{p}-{s}.npz").exists() and (cache/f"scherer-{p}-{s}.json").exists() for s in (0,1)):return
    for s,(r,m) in enumerate(native(p,root,prepare)):
        f=cache/f"scherer-{p}-{s}.npz";np.savez_compressed(f,**r);lock(f.with_suffix(".json"),m)
        print("NATIVE",p,s,len(r["y"]),m["original_classes"],flush=True)

def load(task,p,s,cache,prepare=False):
    if task!="scherer":return bd.load(task,p,s,cache,prepare)
    cache_native(p,cache,prepare=prepare);f=cache/f"scherer-{p}-{s}.npz"
    with np.load(f,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    return r,json.loads(f.with_suffix(".json").read_text())
