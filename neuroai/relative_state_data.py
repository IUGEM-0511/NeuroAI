"""Pinned data and native EEG/EOG features for v5.5; no synthetic substitutes."""
import hashlib,json,shutil
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat
from . import cognitive_safety_data as cd, state_drift_benchmark as v54
from . import relative_state as rel, delayed_intent_data as dd

ROOT=Path("data/relative_v55")
B2ROOT=ROOT/"bnci2b"
CROOT=ROOT/"on004148"
B2URL="https://data.nemar.org/nm000135/v1.0.2/"
CURL="https://data.nemar.org/on004148/v1.0.0/"
GDF_URL="https://www.bbci.de/competition/download/competition_iv/BCICIV_2b_gdf.zip"
GDF_SHA="1af1625d8a2c7c793d23236000f49cef2a064a71337194585b4fa353eff62e15"
B2_COHORT=(2,3,4,6,7,8,9)
COG_COHORT=("01","02","03")
TASKS=("eyesopen","eyesclosed","mathematic","memory","music")
SCHEMA="v55-native-relative-eog-v1"

def digest(p,kind="sha256"):
    h=hashlib.new(kind)
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def manifest(root,url):
    p=root/"manifest.json";p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urlopen(url+"manifest.json",timeout=60) as f:p.write_bytes(f.read())
    return {r["path"]:r for r in json.loads(p.read_text())}
def fetch(r,root,url,flat=False):
    if r["bytes_url"]!=url+r["path"]:raise ValueError("Unpinned source")
    p=root/"raw"/(Path(r["path"]).name if flat else r["path"]);p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        tmp=p.with_name(p.name+".part")
        with urlopen(r["bytes_url"],timeout=180) as f,tmp.open("wb") as o:shutil.copyfileobj(f,o,2**20)
        tmp.replace(p)
    if p.stat().st_size!=r["size"] or digest(p,r["checksum_algorithm"])!=r["checksum"]:raise ValueError("Source digest")
    return p

def native_power(x,fs,starts):
    """Bipolar EEG stays bipolar; no common-average mixing of these three sites."""
    x=np.asarray(x,float);starts=np.asarray(starts,int)
    if x.ndim!=2 or x.shape[0]<3 or np.any(starts<0) or np.any(starts+fs>x.shape[1]):raise ValueError("EEG windows")
    out=np.full((len(starts),12,len(x)),np.nan,np.float32);tap=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    for j in range(0,len(starts),256):
        a=np.stack([x[:,i:i+fs] for i in starts[j:j+256]])
        q=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if q.any():
            z=a[q]-a[q].mean(2,keepdims=True);p=np.abs(np.fft.rfft(z*tap,axis=2))**2/(tap@tap)
            out[j+np.flatnonzero(q)]=np.stack([p[:,:,(freq>=lo)&(freq<lo+2)].mean(2) for lo in range(6,30,2)],axis=1)
    return out

def eye_features(x,fs,starts):
    """Three physical EOG channels, artifact-only: log amplitude, variation,
    and first-difference RMS per channel; invalid windows remain missing."""
    x=np.asarray(x,float);starts=np.asarray(starts,int)
    if x.shape[0]!=3 or x.ndim!=2 or np.any(starts<0) or np.any(starts+fs>x.shape[1]):raise ValueError("EOG windows")
    out=np.full((len(starts),9),np.nan,np.float32)
    for j in range(0,len(starts),256):
        a=np.stack([x[:,i:i+fs] for i in starts[j:j+256]])
        q=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=2200)&(a.std(2).min(1)>=.01)
        if q.any():
            v=a[q]
            f=np.concatenate((np.ptp(v,axis=2),v.std(2),np.sqrt(np.mean(np.diff(v,axis=2)**2,axis=2))),axis=1)
            out[j+np.flatnonzero(q)]=np.log(np.maximum(f,.01))
    return out

def feature_arrays(power,eye):
    good=np.isfinite(power).all((1,2))&(power.sum(1)>0).all(1)
    a=np.full((len(power),power.shape[1]*power.shape[2]),np.nan);b=a.copy()
    v=power[good];a[good]=np.log(np.maximum(v,1e-12)).reshape(len(v),power.shape[1]*power.shape[2])
    b[good]=np.log(np.maximum(v/v.sum(1,keepdims=True),1e-12)).reshape(len(v),power.shape[1]*power.shape[2])
    return dict(ctx_abs=rel.spectral_context(power,False),ctx_rel=rel.spectral_context(power,True),
                eye=eye,motor_abs=a,motor_rel=b,ok=good)

def cache(root,name,ident,build,prepare):
    f=root/"features"/(name+".npz");m=f.with_suffix(".json")
    if f.exists() and m.exists():
        if json.loads(m.read_text())!=dict(ident,sha256=digest(f)):raise ValueError("Cache identity")
        with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}
    if not prepare:raise FileNotFoundError(f)
    a=build();f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(".part.npz")
    np.savez_compressed(tmp,**a);tmp.replace(f);m.write_text(json.dumps(dict(ident,sha256=digest(f)))+"\n")
    return a

def a2(p,day,prepare=False):
    rows=v54.load(p,day,prepare);root=cd.ROOT if p in cd.BNCI else v54.ROOT
    man=cd.bnci_manifest(root);src=man[f"sourcedata/A{p:02d}{'T' if day==1 else 'E'}.mat"]
    name=f"a2-{p}-{day}";identity=dict(schema=SCHEMA,source=src["checksum"],montage=list(cd.REDUCED))
    def build():
        f=cd.bnci_fetch(src,root);blocks=loadmat(f,squeeze_me=True,struct_as_record=False)["data"]
        out={}
        for i,(b,r) in enumerate(zip(blocks,rows,strict=True)):
            starts,tick,*_=cd.bnci_plan(len(b.X),np.asarray(b.trial),np.asarray(b.y),i)
            if b.X.shape[1]!=25 or not np.array_equal(tick,r["tick"]):raise ValueError("2a clock or EOG layout")
            post=b.X[:,[cd.BNCI_CHANNELS.index(c) for c in cd.REDUCED]].T
            pow,q=cd.spectra(post,250,starts);ctx=rel.spectral_context(pow,True)
            out.update({f"{i}_tick":tick,f"{i}_ctx_rel":ctx,f"{i}_eye":eye_features(b.X[:,-3:].T,250,starts)})
        return out
    a=cache(ROOT,name,identity,build,prepare)
    result=[]
    for i,r in enumerate(rows):
        if not np.array_equal(a[f"{i}_tick"],r["tick"]):raise ValueError("2a feature clock")
        result.append(dict(r,ctx_abs=r["posterior"],ctx_rel=a[f"{i}_ctx_rel"],eye=a[f"{i}_eye"],
                           state=rel.STATES[i] if i<3 else "task",session=day))
    return result

def extract_gdf(p,s):
    f=B2ROOT/"original-gdf.zip"
    if not f.exists():
        with urlopen(GDF_URL,timeout=180) as a,f.with_suffix(".part").open("wb") as b:shutil.copyfileobj(a,b,2**20)
        f.with_suffix(".part").replace(f)
    if digest(f)!=GDF_SHA:raise ValueError("GDF archive digest")
    n=f"B{p:02d}{s:02d}{'T' if s<=3 else 'E'}.gdf";local=B2ROOT/"gdf"/n
    with ZipFile(f) as z:
        content=z.read(n);check=hashlib.sha256(content).hexdigest()
        if not local.exists():
            local.parent.mkdir(parents=True,exist_ok=True);local.write_bytes(content)
        if digest(local)!=check:raise ValueError("GDF member digest")
    return local,check

def b2(p,s,prepare=False,*,allow_partial=False):
    if p not in (tuple(range(1,10)) if allow_partial else B2_COHORT) or s not in range(1,6):raise ValueError("Frozen 2b cohort")
    man=manifest(B2ROOT,B2URL);src=man[f"sourcedata/B{p:02d}{'T' if s<=3 else 'E'}.mat"]
    ident=dict(schema=SCHEMA,mat=src["checksum"],gdf_archive=GDF_SHA,member=f"B{p:02d}{s:02d}{'T' if s<=3 else 'E'}.gdf")
    def build():
        import mne
        path,sha=extract_gdf(p,s);mat=fetch(src,B2ROOT,B2URL,True)
        b=loadmat(mat,squeeze_me=True,struct_as_record=False)["data"][s-1 if s<=3 else s-4]
        raw=mne.io.read_raw_gdf(path,verbose="ERROR")
        try:
            if raw.info["sfreq"]!=250 or raw.ch_names!=["EEG:C3","EEG:Cz","EEG:C4","EOG:ch01","EOG:ch02","EOG:ch03"] or raw.n_times!=len(b.X):raise ValueError("2b montage/clock")
            date=raw.info["meas_date"]
            if date is None:raise ValueError("No GDF date")
            events=[(str(k),int(round(a*250)),int(round(l*250))) for k,a,l in zip(raw.annotations.description,raw.annotations.onset,raw.annotations.duration,strict=True)]
            trials=[(a,l) for k,a,l in events if k=="768"];cue=[(k,a,l) for k,a,l in events if k in ("769","770","783")]
            mi=[(a,l) for k,a,l in events if k=="781"];labels=np.asarray(b.y,int)
            if len(trials)!=len(labels) or not np.array_equal(np.array([a for a,_ in trials])+1,b.trial) or set(labels)!={1,2} or not 80<=len(labels)<=200 or len(labels)%20!=0 or (labels==1).sum()!=(labels==2).sum() or len(cue)!=len(trials):raise ValueError("2b trial/event alignment")
            if s<=3 and not np.array_equal(labels,np.array([int(k)-768 for k,_,_ in cue])):raise ValueError("2b label disagrees with source")
            if s>=3 and len(mi)!=len(trials):raise ValueError("2b imagery event")
            rest=[(k,a,l) for k,a,l in events if k in ("276","277","1081","1079","1078","1077")]
            if [k for k,_,_ in rest[:2]]!=["276","277"] or len(rest)!=6 or set(k for k,_,_ in rest[2:])!={"1081","1079","1078","1077"}:
                if not allow_partial or rest:raise ValueError("Missing or incomplete actual rest events")
            sig=raw.get_data()*1e6
            bounds=[]
            for j,(k,a,l) in enumerate(rest):
                bounds.append((a+250,a+l-250,0 if j==0 else 1 if j==1 else 2))
            bounds.append((trials[0][0],trials[-1][0]+trials[-1][1],3))
            result={"date_ordinal":np.asarray(date.date().toordinal()),"artifact_trials":np.asarray(b.artifacts,int)}
            for j,(lo,hi,state) in enumerate(bounds):
                if state==3:j=6
                tick=np.arange(int(np.ceil(lo*4/250)),int(np.floor((hi-250)*4/250))+1);starts=np.rint(tick*250/4).astype(int)
                q=(starts>=lo)&(starts+250<=hi);tick=tick[q];starts=starts[q]
                power=native_power(sig[:3],250,starts);a=feature_arrays(power,eye_features(sig[3:],250,starts))
                y=np.zeros(len(tick),int);trial=tick//20;phase=np.full(len(tick),dd.LATE,int)
                if state==3:
                    y[:]=-1;trial[:]=-1;phase[:]=dd.EARLY
                    for i,((st,dur),(_,cue_on,cue_dur),label) in enumerate(zip(trials,cue,labels,strict=True)):
                        neg=(starts>=st)&(starts+250<=cue_on)
                        # Screening after cue disappears; feedback explicit event 781.
                        a0,l0=(cue_on+cue_dur,st+dur-cue_on-cue_dur) if s<=2 else mi[i]
                        if not st<=cue_on<a0<a0+l0<=st+dur:raise ValueError("MI timing")
                        pos=(starts>=a0)&(starts+250<=a0+l0)
                        y[neg]=0;y[pos]=label;trial[neg|pos]=i;phase[neg]=dd.LATE
                        phase[pos&(starts>=a0+375)]=dd.LATE
                a.update(tick=tick,y=y,trial=trial,phase=phase)
                result.update({f"{j}_{k}":v for k,v in a.items()})
            return result
        finally:raw.close()
    a=cache(B2ROOT,f"b2-{p}-{s}",ident,build,prepare)
    rows=[]
    for j in range(7):
        if f"{j}_tick" not in a:
            if allow_partial:continue
            raise ValueError("Missing rest cache")
        r={k.split("_",1)[1]:v for k,v in a.items() if k.startswith(f"{j}_")}
        r.update(person=f"b2-{p}",domain="bnci2b",run=j,date=int(a["date_ordinal"]),session=s,
                 state=rel.STATES[j] if j<2 else "unknown" if j<6 else "task")
        rows.append(r)
    return rows

def cog(p,s,task,prepare=False,*,cohort=COG_COHORT):
    if p not in cohort or s not in (1,2,3) or task not in TASKS:raise ValueError("Frozen cognition cohort")
    man=manifest(CROOT,CURL);stem=f"sub-{p}/ses-session{s}/eeg/sub-{p}_ses-session{s}_task-{task}"
    src=[man[stem+ext] for ext in ("_eeg.vhdr","_eeg.vmrk","_eeg.eeg")]
    ident=dict(schema=SCHEMA,source=[r["checksum"] for r in src],task=task,montage=list(cd.POST))
    def build():
        import mne
        f=[fetch(r,CROOT,CURL) for r in src]
        raw=mne.io.read_raw_brainvision(f[0],verbose="ERROR")
        try:
            fs=int(raw.info["sfreq"]);ch={c.lower():c for c in raw.ch_names}
            if fs!=500 or any(k.lower() not in ch for k in cd.POST):raise ValueError("Actual posterior channels")
            tick=np.arange(4,int((raw.n_times-fs)*4/fs)-3);starts=np.rint(tick*fs/4).astype(int)
            p,q=cd.spectra(raw.get_data(picks=[ch[k.lower()] for k in cd.POST])*1e6,fs,starts)
            return dict(tick=tick,ctx_abs=rel.spectral_context(p,False),ctx_rel=rel.spectral_context(p,True))
        finally:raw.close()
    a=cache(CROOT,f"cog-{p}-{s}-{task}",ident,build,prepare)
    return dict(a,person=f"cog-{p}",session=s,state={"eyesopen":"eo","eyesclosed":"ec"}.get(task,"unknown"),detail=task)
