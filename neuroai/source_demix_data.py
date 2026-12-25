"""Pin and validate native EEG, independent gaze, task labels and orbital leads.
Raw data must be fetched separately; no participant results in repository."""
from pathlib import Path
from dataclasses import dataclass
import csv, json, hashlib
import numpy as np
from scipy.signal import resample_poly
from . import ocular_event_data as eye, ocular_events as ev, ocular_correction as oc
from . import spatial_ocular_benchmark as sb, source_demix as dm
from .cognitive_safety_data import BNCI_CHANNELS
ROOT=Path("data/demix_v61")
PEOPLE=(14,15,16,17)

@dataclass(frozen=True)
class Evidence:
    start:float
    end:float
    kind:int
    amplitude:float
    @property
    def anchor(self):return (self.start+self.end)/2

def displacement(t,gaze,valid,a,b):
    l=(t>=a-.080)&(t<=a-.010)&valid;r=(t>=b+.010)&(t<=b+.080)&valid
    if min(l.sum(),r.sum())<8:return None
    return np.median(gaze[r],0)-np.median(gaze[l],0)

def optical_events(t,g,v,events):
    out=[]
    valid=v.all(1)
    for event in events:
        a,b,k=event.start,event.end,event.kind
        if k==1:out.append(Evidence(a,b,1,1.));continue
        if k<=0:out.append(Evidence(a,b,-1,0.));continue
        d=displacement(t,g,valid,a,b)
        if d is None:out.append(Evidence(a,b,-1,0.));continue
        amp=float(np.mean(d[:,k-2]));out.append(Evidence(a,b,k,amp))
    return out

def label_window(a,fs,t,valid,events,support):
    """One isolated event in an observed 1 s interval. No optical event or
    clean label without adequate observed samples; no ambiguous mixtures."""
    end=a+1
    if a<support[0] or end>support[1]:return -1,np.zeros(fs)
    l,r=np.searchsorted(t,[a,end]);tt=t[l:r]
    if len(tt)<min(200,fs*.75) or tt[0]-a>.025 or end-tt[-1]>.025 or np.max(np.diff(tt),initial=0)>.025:return -1,np.zeros(fs)
    related=[e for e in events if e.start<end+.06 and e.end>a-.06]
    cov=valid[l:r].mean()
    if not related:return (0 if cov>=.90 else -1),np.zeros(fs)
    if len(related)!=1:return -1,np.zeros(fs)
    e=related[0]
    if e.kind<=0 or e.start<a+.10 or e.end>end-.10 or cov<(.50 if e.kind==1 else .85):return -1,np.zeros(fs)
    return e.kind,dm.ocular_trace(fs,e.start-a,e.end-a,e.kind,e.amplitude)

def allocate_events(t,valid,events,support,fs,task_ok=lambda a,b:True):
    """Disjoint event centered windows; clean candidates independently
    selected outside recognized events, no overlap with any positive."""
    w=[];last=-np.inf
    for e in sorted(events,key=lambda a:a.anchor):
        a=round((e.anchor-.5)*fs)/fs
        if a<last or not task_ok(a,a+1):continue
        k,z=label_window(a,fs,t,valid,events,support)
        if k<=0:continue
        w.append((a,k,z));last=a+1
    for a in np.arange(np.ceil(support[0]),support[1]-1,1.):
        if not task_ok(a,a+1) or any(a+1>p and a<p+1 for p,_,_ in w):continue
        k,z=label_window(a,fs,t,valid,events,support)
        if k==0:w.append((a,k,z))
    return sorted(w,key=lambda p:p[0])

def make_rows(x,e,fs,starts,labels,trace,target=250,extra=None):
    starts=np.rint(np.asarray(starts)*fs).astype(int);xw=oc.windows(x,starts,fs);ew=oc.windows(e,starts,fs)
    if fs!=target:
        import math
        gcd=math.gcd(fs,target)
        xw=resample_poly(oc.center(xw),target//gcd,fs//gcd,axis=2,padtype="line")
        ew=resample_poly(oc.center(ew),target//gcd,fs//gcd,axis=2,padtype="line")
    # Trace sampled on final EEG window clock, not used for motor classification.
    tr=np.stack(trace) if len(trace) else np.empty((0,target))
    result=dict(x=xw,e=ew,opt=np.asarray(labels,int),trace=tr,start=starts/fs)
    if extra:result.update(extra)
    return result

def eye_record(person,day,prepare=False):
    import mne,pandas as pd
    m=eye.manifest(prepare);prefix=f"sourcedata/S{person:02d}/Sess{day:02d}/"
    found=[p[:-len("_sync.csv")] for p in m if p.startswith(prefix) and p.endswith("_sync.csv")]
    if len(found)!=1:raise ValueError("Unique source run required")
    stem=found[0];suff=(".bdf","_sync.csv","_tobii.csv","_annotations.json")
    paths={k:eye.fetch(m,stem+k,prepare) for k in suff}
    raw=mne.io.read_raw_bdf(paths[".bdf"],verbose="ERROR")
    try:
        fs=int(raw.info["sfreq"]);n=raw.n_times;names=eye.NAMES
        if fs!=1000 or raw.info["meas_date"] is None or not set((*names,"HEO")).issubset(raw.ch_names):raise ValueError("Native montage/clock")
        date=raw.info["meas_date"].date().toordinal()
        x=raw.get_data(picks=list(names))*1e6;e=raw.get_data(picks=["HEO"])*1e6
        ann=json.loads(paths["_annotations.json"].read_text());imag=[v for v in ann if v["phase"]=="imagery"]
        ts=np.rint(np.array([v["onset"] for v in imag])*fs).astype(int);ys=np.array([v["event_code"] for v in imag],int)
        a=raw.annotations;q=np.isin(a.description,["left_hand","right_hand"])
        if len(ts)!=40 or not np.array_equal(np.rint(a.onset[q]*fs).astype(int),ts) or not np.array_equal(np.where(a.description[q]=="left_hand",1,2),ys) or any((ys==k).sum()!=20 for k in (1,2)) or any(v["duration"]!=4 for v in imag):raise ValueError("Cue labels")
    finally:raw.close()
    s=pd.read_csv(paths["_sync.csv"],usecols=["Time","RecordingTimestamp","LocalTimeStamp","Blinks"],low_memory=False)
    if not 0<=len(s)-n<fs or np.max(abs(s.Time.to_numpy()-(np.arange(len(s))+1)/fs))>1e-6 or not np.isin(s.Blinks,[0,1]).all():raise ValueError("EEG sample clock")
    try:
        t,v,event,peaks,meta,g=eye.optical(s,paths,ts,fs,n,with_gaze=True);valid=v.all(1);support=meta["support"]
        events=optical_events(t,g,v,event);meta["optical_pass"]=True
    except ValueError as exc:
        t=np.array([]);valid=np.array([],bool);support=(0,0);events=[];meta=dict(optical_pass=False,reason=str(exc))
    starts=[];y=[];kind=[];trial=[];phase=[]
    for j,(a,c) in enumerate(zip(ts,ys,strict=True)):
        last=ts[j+1]-2*fs if j+1<len(ts) else n
        rest=next(v["duration"] for v in ann if v["trial_count"]==imag[j]["trial_count"] and v["phase"]=="rest")
        for ph in range(-2,5):
            st=a+ph*fs
            if st<0 or st+fs>min(last,n) or ph==4 and rest<1:continue
            starts.append(st/fs);trial.append(j);phase.append(ph);y.append(0 if ph<0 or ph>=4 else c);kind.append("fixation" if ph<0 else "rest" if ph>=4 else "hand")
    labels,trace=zip(*(label_window(a,250,t,valid,events,support) for a in starts))
    motor=make_rows(x,e,fs,starts,labels,trace,extra=dict(y=np.asarray(y),kind=np.asarray(kind),trial=np.asarray(trial),phase=np.asarray(phase)))
    # Never train ocular transfer on imagery or around cue onset/offset.
    # Calibration uses only complete negative-task intervals; consecutive
    # fixation windows merge and rest may extend beyond task audit window.
    cues=ts/fs
    def task_ok(a,b):
        return a>=0 and b<=n/fs and not np.any((a<cues+4+.15)&(b>cues-.15))
    w=allocate_events(t,valid,events,support,250,task_ok) if meta["optical_pass"] else []
    cal=make_rows(x,e,fs,[a for a,k,z in w],[k for a,k,z in w],[z for a,k,z in w])
    cal["trial"]=np.searchsorted(cues,cal["start"]+.5,side="right")-1
    meta.update(date=date,source={stem+k:m[stem+k]["checksum"] for k in suff},cal_labels={str(k):int((cal["opt"]==k).sum()) for k in range(4)},motor_labels={str(k):int((motor["opt"]==k).sum()) for k in (-1,0,1,2,3)},ocular_events={str(k):sum(a.kind==k for a in events) for k in (-1,1,2,3)})
    return motor,cal,meta

def physical_bids(ds="on007338",ver="v1.0.0",prepare=False):
    """EEGEyeNet dot task: actual measured high-density orbital leads; EOG
    channels derived by subtraction, not dedicated bipolar EOG acquisition.
    Optical BIDS acquisition-relative time, not independent raw hardware anchors."""
    import mne
    from urllib.request import urlopen
    root=ROOT/ds;mf=root/"manifest.json"
    if not mf.exists():
        if not prepare:raise FileNotFoundError(mf)
        root.mkdir(parents=True,exist_ok=True)
        with urlopen(f"https://data.nemar.org/{ds}/{ver}/manifest.json",timeout=90) as s:mf.write_bytes(s.read())
    m={v["path"]:v for v in json.loads(mf.read_text())}
    stem="sub-EP10/ses-01/eeg/sub-EP10_ses-01_task-dots_run-01"
    def get(k):
        r=m[k];p=root/"raw"/k
        if r["bytes_url"]!=f"https://data.nemar.org/{ds}/{ver}/{k}":raise ValueError("Source URL")
        if not p.exists():
            if not prepare:raise FileNotFoundError(p)
            import shutil
            p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".part")
            with urlopen(r["bytes_url"],timeout=180) as z,tmp.open("wb") as o:shutil.copyfileobj(z,o)
            sb.sha_file(tmp,r);tmp.replace(p)
        sb.sha_file(p,r);return p
    suff=("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv","_events.json","_recording-eye1_physio.tsv","_recording-eye1_physio.json","_recording-eye1_physioevents.tsv","_recording-eye1_physioevents.json")
    path={k:get(stem+k) for k in suff}
    sites=get("sub-EP10/ses-01/eeg/sub-EP10_ses-01_space-CapTrak_electrodes.tsv")
    with sites.open() as f:pos={r["name"]:np.array([float(r[k]) for k in ("x","y","z")]) for r in csv.DictReader(f,delimiter="\t")}
    orbital=("E1","E8","E17","E25","E32","E126","E127")
    # Verify actual orbital geometry before deriving bipolar contrasts.
    if not all(k in pos for k in orbital) or not (pos["E126"][2]<pos["E8"][2] and pos["E127"][2]<pos["E25"][2] and pos["E1"][0]>pos["E17"][0]>pos["E32"][0]):raise ValueError("Orbital geometry")
    with path["_channels.tsv"].open() as f:ch={r["name"]:r for r in csv.DictReader(f,delimiter="\t")}
    # EEG-only target channels nearest 10-20 labels, distinct from all EOG
    # electrode inputs. Uses documented standard head coordinates via MNE.
    stan=mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    names=BNCI_CHANNELS;available={k:np.asarray(v)/np.linalg.norm(v) for k,v in pos.items() if k not in orbital and k in ch and ch[k]["status"]=="good" and ch[k]["type"]=="EEG" and np.linalg.norm(v)>0}
    selected=[]
    for k in names:
        u=stan[k]/np.linalg.norm(stan[k]);name=max(available,key=lambda j:float(available[j]@u));selected.append(name);available.pop(name)
    raw=mne.io.read_raw_edf(path["_eeg.edf"],verbose="ERROR")
    try:
        if raw.info["sfreq"]!=500 or not set((*selected,*orbital)).issubset(raw.ch_names):raise ValueError("EEG montage or clock")
        n=raw.n_times;x=raw.get_data(picks=selected)*1e6;v=raw.get_data(picks=list(orbital))*1e6
    finally:raw.close()
    # Lateral and vertical physical orbital electrode differences; none of
    # the seven constituent channels is also a regression target.
    e=np.stack([v[0]-v[4],v[1]-v[5],v[3]-v[6]])
    meta=json.loads(path["_recording-eye1_physio.json"].read_text())
    a=np.loadtxt(path["_recording-eye1_physio.tsv"]);clock=a[:,0];g=a[:,1:3];valid=(a[:,3]>0)&np.isfinite(g).all(1)&(g!=0).any(1)
    if meta["SamplingFrequency"]!=500 or meta["StartTime"]!=0 or np.max(abs(clock-np.arange(len(clock))/500))>.003 or abs(len(clock)-n)>500:raise ValueError("BIDS eye/EEG sample clock")
    em=json.loads(path["_recording-eye1_physioevents.json"].read_text())
    rows=[]
    with path["_recording-eye1_physioevents.tsv"].open() as f:
        for r in csv.DictReader(f,delimiter="\t",fieldnames=em["Columns"]):
            st,d,sm=float(r["onset"]),float(r["duration"]),int(r["sample"])
            if abs(st-sm/500)>.003:raise ValueError("Optical event/sample disagreement")
            rows.append((st,st+d,r["trial_type"]))
    events=[]
    for a,b,k in rows:
        if k=="blink":events.append(Evidence(a,b,1,1.))
        elif k=="saccade":
            if any(t=="blink" and v<b and w>a for v,w,t in rows):continue
            d=displacement(clock,g,valid,a,b)
            if d is None:events.append(Evidence(a,b,-1,0.));continue
            if np.linalg.norm(d)<15:continue
            typ=2 if abs(d[0])>=20 and abs(d[0])>=1.8*abs(d[1]) else 3 if abs(d[1])>=20 and abs(d[1])>=1.8*abs(d[0]) else -1
            events.append(Evidence(a,b,typ,float(d[typ-2]) if typ>0 else 0.))
    w=allocate_events(clock,valid,events,(0,min(n/500,clock[-1])),250)
    rec=make_rows(x,e,500,[a for a,k,z in w],[k for a,k,z in w],[z for a,k,z in w])
    # Source relative time, split whole chronological recording with guard.
    return rec,names,dict(source={stem+k:m[stem+k]["checksum"] for k in suff},orbital=list(orbital),target=dict(zip(names,selected)),duration=n/500,events={str(k):sum(a.kind==k for a in events) for k in (-1,1,2,3)},windows={str(k):int((rec["opt"]==k).sum()) for k in range(4)},clock="BIDS relative sample timestamp verified; raw hardware sync anchors unavailable")
