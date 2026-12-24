"""v5.3 posterior-only features and pinned longitudinal BNCI 2014-001.
No interpolation of missing sites. State and motor montages are disjoint.
All cached features retain raw-source digests and original window clocks.
"""
import argparse,csv,json,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
import numpy as np
from . import paired_onset_data as pd,state_trajectory_data as cd
from . import effector_rhythm_data as spectral,delayed_intent_data as dd
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/cognition_v53")
POST=("O1","Oz","O2","PO3","POz","PO4")
REDUCED=("P1","Pz","P2","POz")
BNCI_CHANNELS=("Fz","FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6","CP3","CP1","CPz","CP2","CP4","P1","Pz","P2","POz")
BNCI=(1,2,3)
BNCI_URL="https://data.nemar.org/nm000139/v1.0.1/"
BNCI_CH="sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_channels.tsv"
RUNS=(1,2,4,6,12,14)
SCHEMA="v53-native-separate-car-posterior-1s-250ms-v1"

def spectra(x,fs,starts):
    """Separate CAR by caller's physical montage; native windows, no acausal filter."""
    x=np.asarray(x,float);starts=np.asarray(starts,int)
    if x.ndim!=2 or x.shape[0]<3 or fs not in (160,250,500,1000) or (starts<0).any() or (starts+fs>x.shape[1]).any():raise ValueError("Montage/rate/window")
    out=np.full((len(starts),12,len(x)),np.nan,np.float32);good=np.zeros(len(starts),bool)
    taper=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    for j in range(0,len(starts),128):
        a=np.stack([x[:,s:s+fs] for s in starts[j:j+128]])
        q=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if q.any():
            v=a[q];v=v-v.mean(1,keepdims=True);v=v-v.mean(2,keepdims=True)
            f=np.abs(np.fft.rfft(v*taper,axis=2))**2/(taper@taper)
            z=np.stack([f[:,:,(freq>=lo)&(freq<hi)].mean(2) for lo,hi in spectral.BANDS],axis=1)
            z=.95*z+.05*np.maximum(z.mean(2,keepdims=True),1e-8)
            out[j+np.flatnonzero(q)]=z
        good[j:j+len(q)]=q
    return out,good

def post_features(x,fs,starts):
    p,q=spectra(x,fs,starts)
    z=np.full((len(p),8),np.nan,np.float32)
    if q.any():
        a=np.log(np.maximum(p[q,1:3].mean(1),1e-8)) # 8–12 Hz
        b=np.log(np.maximum(p[q,5:9].mean(1),1e-8)) # 16–24 Hz
        th=np.log(np.maximum(p[q,0],1e-8)) # 6–8 Hz
        lo=np.log(np.maximum(p[q,1],1e-8));hi=np.log(np.maximum(p[q,2],1e-8))
        z[q]=np.stack((a.mean(1),(a-b).mean(1),(a-th).mean(1),
                       (lo-hi).mean(1),a.std(1),b.mean(1),th.mean(1),(a-b).std(1)),axis=1)
    return z,q

def cache_path(name,root=ROOT):return root/"features"/(name+".npz")
def save(name,identity,arrays,root=ROOT):
    f=cache_path(name,root);f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(".part.npz");np.savez_compressed(tmp,**arrays);tmp.replace(f)
    f.with_suffix(".json").write_text(json.dumps(dict(identity,sha256=hashfile(f)))+"\n")
def read(name,identity,root=ROOT):
    f=cache_path(name,root)
    if json.loads(f.with_suffix(".json").read_text())!=dict(identity,sha256=hashfile(f)):raise ValueError("Source/cache provenance")
    with np.load(f,allow_pickle=False) as b:r={k:b[k] for k in b.files}
    n=len(r["tick"]);q=r["p_ok"]
    if q.shape!=(n,) or q.dtype!=bool or r["posterior"].shape!=(n,8) or not np.isfinite(r["posterior"][q]).all() or np.any(np.diff(r["tick"])<=0):raise ValueError("Posterior cache invalid")
    return r
def identity(source,channels,kind):return dict(schema=SCHEMA,source=source,channels=list(channels),kind=kind)
def existing(name,ident):return read(name,ident) if cache_path(name).exists() else None
def attach(r,a):
    if not np.array_equal(r["tick"],a["tick"]):raise ValueError("Clock alignment")
    return dict(r,posterior=a["posterior"],p_ok=a["p_ok"])

def paired(p,k,man,prepare=False):
    name=f"phys-{p}-{k}";src=pd.source(p,k,man);ident=identity([src],POST,"phys")
    r=pd.load(p,k,man);a=existing(name,ident)
    if a is None:
        if not prepare:raise FileNotFoundError(name)
        import mne
        f=pd.ROOT/src["path"];verify_source(f,src)
        raw=mne.io.read_raw_edf(f,preload=False,verbose="ERROR")
        try:
            ch={v.rstrip(".").lower():v for v in raw.ch_names}
            if raw.info["sfreq"]!=160 or not all(v.lower() in ch for v in POST):raise ValueError("Posterior montage")
            starts,*_=pd.plan(raw.n_times,zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description),k)
            post,q=post_features(raw.get_data(picks=[ch[v.lower()] for v in POST])*1e6,160,starts)
        finally:raw.close()
        a=dict(tick=np.arange(len(starts)),posterior=post,p_ok=q);save(name,ident,a)
    return attach(r,a)

def cognitive(p,k,man,prepare=False):
    name=f"cognitive-{p}-{k}";src=cd.sources(p,k,man);ident=identity(src,POST,"cognitive")
    rows=cd.load(p,k,man);a=existing(name,ident)
    if a is None:
        if not prepare:raise FileNotFoundError(name)
        import mne
        fs=[cd.ROOT/"raw"/s["path"] for s in src]
        for f,s in zip(fs,src,strict=True):verify_source(f,s)
        with fs[2].open(encoding="utf-8-sig") as f:ch={v["name"]:v for v in csv.DictReader(f,delimiter="\t")}
        with fs[3].open(encoding="utf-8-sig") as f:ev=list(csv.DictReader(f,delimiter="\t"))
        raw=mne.io.read_raw_eeglab(fs[0],preload=False,verbose="ERROR")
        try:
            if raw.info["sfreq"]!=1000 or any(ch.get(v,{}).get("type")!="EEG" or v not in raw.ch_names for v in POST):raise ValueError("Posterior montage")
            signal=raw.get_data(picks=list(POST))*1e6
            blocks=[]
            for lo,hi,c,j in cd.segments(k,ev,raw.n_times):
                starts=np.arange(lo,hi-1000+1,250);post,q=post_features(signal,1000,starts)
                blocks.append(dict(tick=starts//250,posterior=post,p_ok=q))
            a={key:np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
        finally:raw.close()
        save(name,ident,a)
    return [attach(r,{key:v[np.isin(a["tick"],r["tick"])] for key,v in a.items()}) for r in rows]

def bnci_manifest(root=ROOT):
    f=root/"bnci"/"manifest.json";f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        with urlopen(BNCI_URL+"manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(f.read_text())}
def bnci_fetch(r,root=ROOT):
    if r["bytes_url"]!=BNCI_URL+r["path"]:raise ValueError("Unpinned source")
    f=root/"bnci"/"raw"/Path(r["path"]).name;f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        tmp=f.with_suffix(".part")
        with urlopen(r["bytes_url"],timeout=120) as res,tmp.open("wb") as out:shutil.copyfileobj(res,out,2**20)
        verify_source(tmp,r);tmp.replace(f)
    verify_source(f,r);return f

def bnci_plan(n,trial,labels,block):
    fs=250
    ticks=np.arange(int((n-fs)*4/fs)+1);starts=np.rint(ticks*fs/4).astype(int)
    y=np.full(len(ticks),-1,int);group=ticks//20;phase=np.full(len(ticks),dd.EARLY,int)
    if block<3:
        if len(trial) or len(labels):raise ValueError("Calibration block has imagery labels")
        # Guard one second at either end; no contiguous joins across recordings.
        q=(starts>=fs)&(starts+fs<=n-fs);return starts[q],ticks[q],np.zeros(q.sum(),int),group[q],np.full(q.sum(),dd.LATE,int)
    if len(trial)!=48 or len(labels)!=48 or set(labels)!={1,2,3,4} or any(np.sum(labels==c)!=12 for c in (1,2,3,4)):raise ValueError("Unbalanced BNCI trial labels")
    # MAT trial is one-based trial start. Class cue is 2 seconds later;
    # 4s imagery ends at t+6s; cue straddling windows unknown, not positives.
    ll=np.asarray(trial,int)-1
    if (ll<0).any() or (ll+6*fs>n).any() or np.any(np.diff(ll)<6*fs):raise ValueError("BNCI timing")
    group=np.full(len(ticks),-1,int)
    for j,(a,c) in enumerate(zip(ll,labels,strict=True)):
        rest=(starts>=a)&(starts+fs<=a+2*fs)
        hit=(starts>=a+2*fs)&(starts+fs<=a+6*fs)
        y[rest]=0;y[hit]=int(c);group[rest|hit]=j
        phase[rest]=dd.LATE;phase[hit&(starts>=a+int(3.5*fs))]=dd.LATE
    return starts,ticks,y,group,phase

def bnci(p,day,man,prepare=False,*,root=ROOT,cohort=BNCI):
    if day not in (1,2) or p not in cohort:raise ValueError("Frozen cohort")
    from scipy.io import loadmat
    src=man[f"sourcedata/A{p:02d}{'T' if day==1 else 'E'}.mat"];chs=man[BNCI_CH]
    ident=identity([src,chs],REDUCED,"bnci-mat-22ch-order-250hz")
    prefix=f"bnci-{p}-{day}"
    if all(cache_path(f"{prefix}-{i}",root).exists() for i in range(9)):arr=[read(f"{prefix}-{i}",dict(ident,block=i,motor=list(spectral.CHANNELS)),root) for i in range(9)]
    else:
        if not prepare:raise FileNotFoundError(prefix)
        f=bnci_fetch(src,root);ch=bnci_fetch(chs,root)
        with ch.open(encoding="utf-8-sig") as z:channel_rows=list(csv.DictReader(z,delimiter="\t"))
        if tuple(v["name"] for v in channel_rows)!=BNCI_CHANNELS or any(v["type"]!="EEG" or float(v["sampling_frequency"])!=250 for v in channel_rows):raise ValueError("BNCI physical channel order")
        a=loadmat(f,squeeze_me=True,struct_as_record=False)["data"]
        if len(a)!=9:raise ValueError("First three rest/ocular blocks plus six MI runs required")
        arr=[]
        for i,b in enumerate(a):
            if b.X.ndim!=2 or b.X.shape[1]!=25 or b.fs!=250 or tuple(b.classes)!=("left hand","right hand","feet","tongue"):raise ValueError("BNCI source format")
            if i<3 and not 60<=len(b.X)/250<=200:raise ValueError("Unexpected rest block duration")
            starts,tick,y,trial,phase=bnci_plan(len(b.X),np.asarray(b.trial),np.asarray(b.y),i)
            # Source MAT EEG in microvolts, first 22 physical EEG channels.
            motor=b.X[:,[BNCI_CHANNELS.index(c) for c in spectral.CHANNELS]].T
            post=b.X[:,[BNCI_CHANNELS.index(c) for c in REDUCED]].T
            power,ok=spectra(motor,250,starts);posterior,p_ok=post_features(post,250,starts)
            r=dict(power=power,ok=ok,posterior=posterior,p_ok=p_ok,tick=tick,y=y,trial=trial,phase=phase)
            save(f"{prefix}-{i}",dict(ident,block=i,motor=list(spectral.CHANNELS)),r,root);arr.append(r)
    rr=[]
    for i,r in enumerate(arr):
        n=len(r["tick"])
        if r["power"].shape!=(n,12,15) or not np.isfinite(r["power"][r["ok"]]).all():raise ValueError("BNCI motor cache")
        rr.append(dict(r,person=f"bnci-{p}",domain="bnci",date=day,run=i))
    return rr

def acquire():
    pm=pd.manifest();cm=cd.manifest();bm=bnci_manifest()
    with ThreadPoolExecutor(6) as ex:
        jobs={ex.submit(paired,p,k,pm,True):f"phys-{p}-{k}" for p in pd.DEV+pd.TEST for k in RUNS}
        jobs.update({ex.submit(cognitive,p,k,cm,True):f"cognitive-{p}-{k}" for p in cd.PEOPLE for k in ("rest","video")})
        jobs.update({ex.submit(bnci,p,day,bm,True):f"bnci-{p}-{day}" for p in BNCI for day in (1,2)})
        errors=[]
        for f in as_completed(jobs):
            try:f.result();print("READY",jobs[f],flush=True)
            except Exception as e:errors.append((jobs[f],repr(e)));print("FAIL",jobs[f],repr(e),flush=True)
        if errors:raise RuntimeError(errors)
if __name__=="__main__":acquire()
