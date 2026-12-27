"""v7.0 measured spatial rhythm and causal time-trajectory extraction.

All log powers derive from physically measured EEG, not estimated channels.
Post-interval power is a retrospective diagnostic only; never a feature.
"""
import json
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io import loadmat
from . import same_phase_data as sd, ocular_correction as oc, module_transfer as mt
from . import cognitive_evidence_data as ced, spatial_ocular_benchmark as sb
from .cognitive_safety_data import BNCI_CHANNELS
from .delayed_intent_benchmark import lock

CENTRAL=("FC3","FCz","FC4","C3","Cz","C4","CP3","CPz","CP4")
BANDS=((6,8),(8,12),(12,16),(16,24),(24,30))
CACHE=Path("data/trajectory_v70/features")
BNCI_ROOT=Path("data/trajectory_v70/bnci")
SCHEMA="trajectory-v70-9physical-3local-5bands-causal-v1"

def concat(rows):
    if not rows:raise ValueError("empty data")
    if any(set(r)!=set(rows[0]) for r in rows):raise ValueError("feature schema")
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}

def task_names(y,kind):
    return np.where(np.asarray(y)==1,"left",np.where(np.asarray(y)==2,"right",np.asarray(kind)))

def bandpower(v,fs=250):
    """Five log-power bands; individual quality checks plus all nine for local derivation."""
    n=len(v);p=np.full((n,9,len(BANDS)),np.nan,np.float32)
    for i in range(9):
        a=oc.power(v[:,i:i+1],fs)[:,:,0]
        for j,(lo,hi) in enumerate(BANDS):p[:,i,j]=np.log(np.maximum(a[:,(lo-6)//2:(hi-6)//2].mean(1),1e-12))
    ok=np.isfinite(p).all((1,2));local=np.full((n,3,len(BANDS)),np.nan,np.float32)
    # Vertical local derivations (not a whole-head surface Laplacian): Cx - (FCx+CPx)/2.
    if ok.any():
        z=v[ok,3:6]-(v[ok,:3]+v[ok,6:9])/2
        for i in range(3):
            a=oc.power(z[:,i:i+1],fs)[:,:,0]
            for j,(lo,hi) in enumerate(BANDS):local[ok,i,j]=np.log(np.maximum(a[:,(lo-6)//2:(hi-6)//2].mean(1),1e-12))
    return np.concatenate([p,local],axis=1)

def extract(raw,starts,y,kind,trial,phase,person,session,domain,anchors=None,reference_diagnostics=False,post=None):
    names={k.upper():k for k in raw.ch_names}
    if len(names)!=len(raw.ch_names):raise ValueError("duplicate physical channels")
    fs=int(raw.info["sfreq"]);starts=np.asarray(starts,int);n=len(starts)
    if fs!=raw.info["sfreq"] or fs<100 or n==0 or np.any(starts<0) or np.any(starts+fs>raw.n_times) or np.any(np.diff(starts)<fs):raise ValueError("decision clock")
    a=starts-np.asarray(phase,int)*fs if anchors is None else np.asarray(anchors,int)
    a=np.minimum(starts,a)
    # Onset marker and previous complete seconds are known at decision time.
    ref=np.c_[a-2*fs,a-fs];prev=starts-fs;prev2=starts-2*fs
    post=np.full(n,-1,int) if post is None else np.asarray(post,int)
    if post.shape!=(n,) or np.any((post>=0)&(post<starts+fs)):raise ValueError("post interval")
    grid=np.unique(np.concatenate([starts,ref.ravel(),prev,prev2,post]))
    grid=grid[(grid>=0)&(grid+fs<=raw.n_times)]
    want=list(dict.fromkeys([k for k in (*CENTRAL,*mt.CHANNELS) if k.upper() in names]))
    x=raw.get_data(picks=[names[k.upper()] for k in want])*1e6
    g=np.gcd(fs,250)
    # Process only complete windows; old absolute features use the same resampling/centering as v6.7.
    v=resample_poly(oc.center(oc.windows(x,grid,fs)),250//g,fs//g,axis=2,padtype="line")
    idx=np.searchsorted(grid,starts);legacy=mt.features(v,want,250)
    central=np.full((len(grid),9,250),np.nan)
    for j,k in enumerate(CENTRAL):
        if k in want:central[:,j]=v[:,want.index(k)]
    power=bandpower(central)
    def gather(at):
        at=np.asarray(at,int);res=np.full((*at.shape,12,len(BANDS)),np.nan,np.float32)
        keep=(at>=0)&(at+fs<=raw.n_times)
        res[keep]=power[np.searchsorted(grid,at[keep])]
        return res
    cur=power[idx];before=gather(ref);reference=before.mean(1)
    z=dict(current=cur,reference=reference,refdiff=abs(before[:,0]-before[:,1]),
           previous=gather(prev),previous2=gather(prev2),post=gather(post),
           y=np.asarray(y,int),kind=np.asarray(kind),task=task_names(y,kind),trial=np.asarray(trial,int),
           phase=np.asarray(phase,int),start=starts/fs,reference_end=a/fs,
           person=np.full(n,person),session=np.full(n,session),domain=np.full(n,domain),
           record=np.full(n,f"{domain}-{person}-{session}"))
    for k in mt.GROUPS:z["abs_"+k]=legacy[k][idx]
    return z

def scherer(p,root=sd.ROOT,prepare=False):
    import mne
    path,row=sd.source(p,root,prepare)
    blocks=np.atleast_1d(loadmat(path,variable_names=["data"],squeeze_me=True,struct_as_record=False)["data"])
    if len(blocks)!=2:raise ValueError("native dates")
    for day,b in enumerate(blocks):
        fs=int(b.fs);x=np.asarray(b.X)
        if fs!=256 or x.ndim!=2 or x.shape[1]!=len(sd.CHANNELS):raise ValueError("native montage/clock")
        ns,classes=sd.semantic_classes(b.classes);t=np.atleast_1d(b.trial).astype(int)-1;y=np.atleast_1d(b.y).astype(int)
        st,labels,kinds,tr,ph,a=sd.native_windows(t,y,len(x),fs,classes)
        # First complete second after the +3..+7 analysis interval, only if before next native marker.
        t_next=np.r_[t[1:],len(x)];post=np.where((np.asarray(a)+8*fs<=t_next[np.asarray(tr)])&(np.asarray(ph)==3),np.asarray(a)+7*fs,-1)
        raw=mne.io.RawArray(x.T*1e-6,mne.create_info(list(sd.CHANNELS),fs,"eeg"),verbose="ERROR")
        z=extract(raw,st,labels,kinds,tr,ph,p,day,"scherer",anchors=a,post=post);raw.close()
        artifact=np.atleast_1d(getattr(b,"artifacts",np.zeros(len(t),int)))
        if len(artifact)!=len(t) or not np.isin(artifact,[0,1]).all():raise ValueError("artifact labels")
        mask=artifact[np.asarray(tr)]!=0
        for k in z:
            if k.startswith("abs_") or k in ("current","reference","previous","previous2","refdiff","post"):z[k][mask]=np.nan
        yield day,z,dict(schema=SCHEMA,dataset=sd.DS,version=sd.VER,source=row["path"],checksum=row["checksum"],person=p,session=day,original_classes=ns,artifact_flags_present=hasattr(b,"artifacts"),artifact_trials=int(artifact.sum()),trials=len(t))

def bnci(p,day,root=BNCI_ROOT,prepare=False):
    import mne
    from urllib.request import urlopen
    import shutil
    root=Path(root);mf=root/"manifest.json";base="https://data.nemar.org/nm000139/v1.0.1"
    if not mf.exists():
        if not prepare:raise FileNotFoundError(mf)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(base+"/manifest.json",timeout=60) as u:mf.write_bytes(u.read())
    m={r["path"]:r for r in json.loads(mf.read_text())}
    name=f"sourcedata/A{p:02d}{'T' if day==0 else 'E'}.mat";row=m[name];f=root/"raw"/name
    if row["bytes_url"]!=base+"/"+name:raise ValueError("unpinned BNCI source")
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(".part")
        with urlopen(row["bytes_url"],timeout=240) as u,tmp.open("wb") as w:shutil.copyfileobj(u,w,2**20)
        sb.sha_file(tmp,row);tmp.replace(f)
    sb.sha_file(f,row);blocks=np.atleast_1d(loadmat(f,variable_names=["data"],squeeze_me=True,struct_as_record=False)["data"])
    if len(blocks)!=9:raise ValueError("BNCI expected 9 blocks")
    result=[];art=0
    for run,b in enumerate(blocks[3:],3):
        fs=int(b.fs);x=np.asarray(b.X);t=np.atleast_1d(b.trial).astype(int)-1;y=np.atleast_1d(b.y).astype(int)
        if fs!=250 or x.ndim!=2 or x.shape[1]!=25 or tuple(b.classes)!=("left hand","right hand","feet","tongue") or len(t)!=48 or len(y)!=48 or any((y==k).sum()!=12 for k in range(1,5)) or np.any(np.diff(t)<6*fs):raise ValueError("BNCI native schema")
        st=[];label=[];kind=[];tr=[];phase=[];a=[];post=[]
        stop=np.r_[t[1:],len(x)]
        for j,(start,code) in enumerate(zip(t,y,strict=True)):
            cue=start+2*fs
            if cue+4*fs>min(stop[j],len(x)):raise ValueError("BNCI active clock")
            for ph in range(4):
                st.append(cue+ph*fs);label.append(int(code) if code<3 else 0);kind.append("hand" if code<3 else "feet" if code==3 else "tongue");tr.append(j);phase.append(ph);a.append(cue);post.append(cue+4*fs if ph==3 and cue+5*fs<=stop[j] else -1)
        raw=mne.io.RawArray(x[:,:22].T*1e-6,mne.create_info(list(BNCI_CHANNELS),fs,"eeg"),verbose="ERROR")
        r=extract(raw,st,label,kind,tr,phase,p,day,"bnci",anchors=a,post=post);raw.close()
        r["record"]=np.full(len(st),f"bnci-{p}-{day}-{run}")
        artifact=np.atleast_1d(getattr(b,"artifacts",np.zeros(len(t),int)))
        if len(artifact)!=len(t) or not np.isin(artifact,[0,1]).all():raise ValueError("BNCI artifacts")
        art+=int(artifact.sum());bad=artifact[np.array(tr)]!=0
        for k in r:
            if k.startswith("abs_") or k in ("current","reference","previous","previous2","refdiff","post"):r[k][bad]=np.nan
        # Global chronological group identity within date (used only in split/audit).
        r["trial"]=r["trial"]+run*100
        r["start"]=r["start"]+run*10000.;r["reference_end"]=r["reference_end"]+run*10000.
        result.append(r)
    return concat(result),dict(schema=SCHEMA,dataset="nm000139",version="v1.0.1",source=name,checksum=row["checksum"],person=p,session=day,artifact_trials=art,trials=288)

def external(p,run,prepare=False):
    r,m=ced.external(p,run,prepare=prepare,extractor=extract)
    return r,dict(m,schema=SCHEMA)

def cache_one(domain,p,session,cache=CACHE,prepare=False,bnci_root=BNCI_ROOT):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    f=cache/f"{domain}-{p}-{session}.npz";meta=f.with_suffix(".json")
    if f.exists() and meta.exists():
        m=json.loads(meta.read_text())
        if m["schema"]!=SCHEMA:raise ValueError("cache schema")
        with np.load(f,allow_pickle=False) as q:return {k:q[k] for k in q.files},m
    if domain=="scherer":
        for d,r,m in scherer(p,prepare=prepare):
            dest=cache/f"{domain}-{p}-{d}.npz";np.savez_compressed(dest,**r);lock(dest.with_suffix(".json"),m)
    else:
        r,m=bnci(p,session,bnci_root,prepare) if domain=="bnci" else external(p,session,prepare)
        np.savez_compressed(f,**r);lock(meta,m)
    print("EXTRACT",domain,p,session,flush=True)
    return cache_one(domain,p,session,cache,False,bnci_root)
