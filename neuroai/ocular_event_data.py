"""Pinned Eye-BCI native-source BDF, independent Tobii and time anchors."""
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
from . import ocular_events as ev, ocular_correction as oc, spatial_ocular_benchmark as b, spatial_ocular as so
from .cognitive_safety_data import BNCI_CHANNELS
ROOT=Path("data/ocular_v60/nm000265")
DS="nm000265";VER="v1.0.3";PEOPLE=(7,8,9,12,13)
NAMES=("Fp1","Fp2","F3","F4",*BNCI_CHANNELS)
FS=250
def manifest(prepare):
    f=ROOT/"manifest.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        f.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(f"https://data.nemar.org/{DS}/{VER}/manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {v["path"]:v for v in json.loads(f.read_text())}
def fetch(m,path,prepare):
    r=m[path];f=ROOT/"raw"/path
    if r["bytes_url"]!=f"https://data.nemar.org/{DS}/{VER}/{path}":raise ValueError("Unpinned URL")
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        import shutil
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+".part")
        with urlopen(r["bytes_url"],timeout=180) as z,tmp.open("wb") as o:shutil.copyfileobj(z,o,2**20)
        b.sha_file(tmp,r);tmp.replace(f)
    b.sha_file(f,r);return f
def temporal_audit(x,e,fs,events):
    """Median absolute baseline-corrected evoked amplitude by independent event.
    EEG change includes genuine neural responses; not a clean-source estimate."""
    groups={k:[] for k in (1,2,3)};lap=so.laplacian(NAMES);lx=lap@x
    starts=np.arange(-.25,.5,.05);results={}
    for v in events:
        k=v.kind;s=int(round(v.anchor*fs));n0=int(.25*fs);n1=int(.5*fs)
        if k<1 or s-n0<0 or s+n1>len(e):continue
        a=x[:2,s-n0:s+n1];u=e[s-n0:s+n1];l=lx[:,s-n0:s+n1];z=np.vstack([u,a,l]);z=z-z[:,:int(.15*fs)].mean(1,keepdims=True)
        if not np.isfinite(z).all() or np.ptp(z,axis=1).max()>2200:continue
        w=np.stack([np.sqrt(np.mean(z[:,i:i+int(.05*fs)]**2,1)) for i in range(0,z.shape[1],int(.05*fs))],1)
        groups[k].append(w)
    for k,v in groups.items():
        if not v:results[ev.CLASSES[k]]=dict(events=0);continue
        m=np.median(v,axis=0);results[ev.CLASSES[k]]=dict(events=len(v),bins_ms=np.rint((starts+.025)*1000).astype(int).tolist(),heo=m[0].tolist(),frontal=m[1:3].mean(0).tolist(),motor_local=m[3:].mean(0).tolist(),heo_peak_bin_ms=int(round((starts[np.argmax(m[0])]+.025)*1000)))
    return results
def optical(s,paths,ts,fs,n,with_gaze=False):
    import pandas as pd
    anchor=s[s.RecordingTimestamp.notna()];ai=anchor.index.to_numpy()
    if not np.isin(ai,ts).all() or len(ai)<16:raise ValueError("Synchronization anchors not mapped to imagery sample indices")
    columns=["RecordingTimestamp","LocalTimeStamp","SaccadeIndex","GazeEventType","ValidityLeft","ValidityRight","PupilLeft","PupilRight",*[f"GazePoint{eye}{coord} (ADCSpx)" for eye in ("Left","Right") for coord in ("X","Y")]]
    t=pd.read_csv(paths["_tobii.csv"],usecols=columns,low_memory=False)
    # Require exact paired device-time and local timestamp, independently of EEG voltage.
    for ar in anchor.itertuples():
        q=t.RecordingTimestamp.eq(ar.RecordingTimestamp)&t.LocalTimeStamp.eq(ar.LocalTimeStamp)
        if not q.any():raise ValueError("Tobii anchor timestamp mismatch")
    coeff,meta=ev.clock(anchor.RecordingTimestamp.to_numpy()/1000,ai/fs)
    # Marker-only duplicates are not optical samples. Prefer actual eye data
    # for duplicate timestamps; fail if sample timestamps reverse.
    t=t[t.RecordingTimestamp.notna()&t.ValidityLeft.notna()&t.ValidityRight.notna()].copy()
    if np.any(np.diff(t.RecordingTimestamp)<0):raise ValueError("Nonmonotonic Tobii samples")
    t=t.drop_duplicates("RecordingTimestamp",keep="first")
    time=np.polyval(coeff,t.RecordingTimestamp.to_numpy()/1000)
    g=t[[f"GazePoint{eye}{coord} (ADCSpx)" for eye in ("Left","Right") for coord in ("X","Y")]].to_numpy(float).reshape(-1,2,2)
    v=(t[["ValidityLeft","ValidityRight"]].to_numpy()==0)&(t[["PupilLeft","PupilRight"]].to_numpy()>0)&np.isfinite(g).all(2)&(np.abs(g)<4096).all(2)
    lost=(t[["ValidityLeft","ValidityRight"]].to_numpy()==4).all(1);sac=t.SaccadeIndex.to_numpy(float);sac[t.GazeEventType.to_numpy()!="Saccade"]=np.nan
    events=ev.extract(time,g,v,sac,lost);lo,hi=meta["support"]
    events=[w for w in events if w.start>=lo+.08 and w.end<=hi-.08 and w.end<n/fs]
    peaks=np.flatnonzero(s.Blinks.to_numpy()[:n]==1)/fs;peaks=peaks[(peaks>=lo)&(peaks<=hi)]
    return (time,v,events,peaks,meta,g) if with_gaze else (time,v,events,peaks,meta)

def record(person,day,prepare=False):
    import mne,pandas as pd
    m=manifest(prepare);prefix=f"sourcedata/S{person:02d}/Sess{day:02d}/"
    found=[p[:-len("_sync.csv")] for p in m if p.startswith(prefix) and p.endswith("_sync.csv")]
    if len(found)!=1:raise ValueError("Unique source run required")
    stem=found[0];suffixes=(".bdf","_sync.csv","_tobii.csv","_annotations.json")
    paths={k:fetch(m,stem+k,prepare) for k in suffixes}
    raw=mne.io.read_raw_bdf(paths[".bdf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"])
        if fs!=1000 or raw.info["meas_date"] is None or not set((*NAMES,"HEO")).issubset(raw.ch_names):raise ValueError("Physical montage or sampling clock missing")
        date=raw.info["meas_date"].date().toordinal();n=raw.n_times
        x=raw.get_data(picks=list(NAMES))*1e6;e=raw.get_data(picks=["HEO"])[0]*1e6
        a=raw.annotations;ann=json.loads(paths["_annotations.json"].read_text());imag=[v for v in ann if v["phase"]=="imagery"]
        ts=np.rint(np.array([v["onset"] for v in imag])*fs).astype(int);ys=np.array([v["event_code"] for v in imag],int)
        q=np.isin(a.description,["left_hand","right_hand"])
        if len(ts)!=40 or not np.array_equal(np.where(a.description[q]=="left_hand",1,2),ys) or not np.array_equal(np.rint(a.onset[q]*fs).astype(int),ts) or any((ys==k).sum()!=20 for k in (1,2)) or any(v["duration"]!=4 for v in imag):raise ValueError("BDF/annotation cue inconsistency")
    finally:raw.close()
    s=pd.read_csv(paths["_sync.csv"],usecols=["Time","RecordingTimestamp","LocalTimeStamp","Blinks"],low_memory=False)
    if not 0<=len(s)-n<fs or np.max(abs(s.Time.to_numpy()-(np.arange(len(s))+1)/fs))>1e-6 or not np.isin(s.Blinks,[0,1]).all():raise ValueError("EEG sample sidecar clock mismatch")
    try:
        time,v,events,peaks,meta=optical(s,paths,ts,fs,n)
        meta["optical_pass"]=True
    except ValueError as exc:
        # Clock or optical quality may be unusable; never call this clean.
        time=np.array([]);v=np.empty((0,2),bool);events=[];peaks=np.array([])
        meta=dict(optical_pass=False,reason=str(exc),support=None)
    # Disjoint 1s windows: fixation and rest are negative-task proxies.
    starts=[];y=[];kind=[];tr=[];phase=[]
    for j,(a,c) in enumerate(zip(ts,ys,strict=True)):
        z=imag[j];last=ts[j+1]-2*fs if j+1<len(ts) else n
        # rest starts after exactly four-second imagery; include only if full
        # rest window and annotation duration >=1s.
        rest_d=next(v["duration"] for v in ann if v["trial_count"]==z["trial_count"] and v["phase"]=="rest")
        for ph in range(-2,5):
            st=a+ph*fs
            if st<0 or st+fs>min(last,n) or (ph==4 and rest_d<1):continue
            starts.append(st);tr.append(j);phase.append(ph);y.append(0 if ph<0 or ph>=4 else c);kind.append("fixation" if ph<0 else "rest" if ph>=4 else "hand")
    starts=np.asarray(starts,int);y=np.asarray(y,int);tr=np.asarray(tr);phase=np.asarray(phase);kind=np.asarray(kind)
    if meta["optical_pass"]:lab,mask,event_count=ev.windows(starts,fs,time,v.all(1),events,meta["support"])
    else:lab=np.full(len(starts),-1,int);mask=np.zeros((len(starts),fs));event_count=np.zeros(len(starts),int)
    # Within-window 4:1 anti-aliased resampling without adjacent-window access.
    xx=resample_poly(oc.center(oc.windows(x,starts,fs)),1,4,axis=2,padtype="line");ee=resample_poly(oc.center(oc.windows(e[None],starts,fs)),1,4,axis=2,padtype="line")
    meta.update(source={stem+k:m[stem+k]["checksum"] for k in suffixes},date=date,source_samples=int(n),sync_samples=len(s),tracked_both_fraction=float(v.all(1).mean()) if len(v) else None,events={str(k):sum(w.kind==k for w in events) for k in (-1,1,2,3)},window_labels={str(k):int((lab==k).sum()) for k in (-1,0,1,2,3)},peak_concordance=ev.match_peaks(events,peaks),temporal=temporal_audit(x,e,fs,events))
    return dict(x=xx,e=ee,y=y,kind=kind,trial=tr,phase=phase,run=np.full(len(starts),day),start=starts//4,opt=lab,mask=mask[:,::4],event_count=event_count),meta
