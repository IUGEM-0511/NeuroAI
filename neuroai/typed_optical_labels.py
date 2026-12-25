"""Separate exact optical event-label diagnostic on fresh ZuCo participants.

EyeLink blink/saccade onset and duration labels; EEG frontal/infraorbital
proxy differences, NOT physical EOG. No movement imagery or direction decoder.
"""
import argparse,csv,gzip,json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import ocular_correction as oc, typed_ocular as to, spatial_ocular_benchmark as b
from .delayed_intent_benchmark import lock
DS="nm000278";VER="v1.0.1";ROOT=Path("data/ocular_v60")/DS
HISTORY=("ZDM","ZMG");HELD=("ZAB","ZGW");RUNS=(6,7,8);SENSORS=("E8","E25","E126","E127")
POLICY=dict(dataset=DS,version=VER,history=HISTORY,held=HELD,selection="four smallest complete TSR runs6–8 by manifest bytes, excluding v5.9 participants; no model outcomes used",partition="history run6 fit, run7 tune, run8 confirm; held subjects all three runs unopened until freeze",
    labels="BIDS EyeLink blink and saccade exact provided onset/duration. Axis from start/end gaze coordinates; >=20px dominant axis ratio>=1.8; blink precedence for overlapping saccade. 0.4s event-centered, exclude competing categories and ambiguous gaze; chronological non-overlapping windows; clean candidate from >=0.4s fixation with no nearby event; duration labels independent of EEG",
    signal="three frontal/infraorbital EEG differences, actual 500 Hz, no physical EOG, optical data excluded from predictor, separate reading diagnostic not motion imagery")
def manifest(prepare):
    f=ROOT/"manifest.json"
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        f.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(f"https://data.nemar.org/{DS}/{VER}/manifest.json",timeout=60) as r:f.write_bytes(r.read())
    return {v["path"]:v for v in json.loads(f.read_text())}
def fetch(m,p,prepare):
    rec=m[p];f=ROOT/"raw"/p
    if rec["bytes_url"]!=f"https://data.nemar.org/{DS}/{VER}/{p}":raise ValueError("Unpinned path")
    if not f.exists():
        if not prepare:raise FileNotFoundError(f)
        import shutil
        f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix(f.suffix+".part")
        with urlopen(rec["bytes_url"],timeout=180) as r,tmp.open("wb") as o:shutil.copyfileobj(r,o,2**20)
        b.sha_file(tmp,rec);tmp.replace(f)
    b.sha_file(f,rec);return f
def num(v):
    try:return float(v)
    except (ValueError,TypeError):return np.nan
def label_events(rows):
    blink=[(float(r["onset"]),float(r["duration"]),1) for r in rows if r["trial_type"]=="blink"]
    sac=[];fix=[]
    for r in rows:
        k=r["trial_type"]
        if k not in ("fixation","saccade"):continue
        a,d=float(r["onset"]),float(r["duration"])
        if not np.isfinite(a+d) or d<=0:continue
        if k=="fixation":fix.append((a,d,0));continue
        if any(x<a+d and x+y>a for x,y,_ in blink):continue
        dx=num(r.get("sacc_endx"))-num(r.get("gaze_x"));dy=num(r.get("sacc_endy"))-num(r.get("gaze_y"));c=-1
        if np.isfinite(dx+dy):
            if max(abs(dx),abs(dy))<15:continue
            if abs(dx)>=20 and abs(dx)>=1.8*abs(dy):c=2
            elif abs(dy)>=20 and abs(dy)>=1.8*abs(dx):c=3
        sac.append((a,d,c))
    return sorted(blink+sac),fix
def event_windows(events,fix,pupil,offset,fs,n,span=.4):
    # All candidate labels/times come from independent optical data.
    candidates=[]
    for a,d,k in (*events,*fix):
        if k<0 or (k==0 and d<span+.04) or (k>0 and d>span-.04):continue
        mid=a+d/2;lo=round((mid-span/2)*fs)/fs;hi=lo+span
        if lo<offset or lo<0 or hi>n/fs:continue
        i=int(np.ceil((lo-offset)*fs-1e-9));length=int(span*fs)
        if i<0 or i+length>len(pupil):continue
        cov=np.mean(np.isfinite(pupil[i:i+length])&(pupil[i:i+length]>0))
        near=[c for a1,d1,c in events if a1<hi+.02 and a1+d1>lo-.02]
        if (k==0 and near) or (k>0 and (not near or any(c!=k for c in near))):continue
        if cov<(.50 if k==1 else .90):continue
        candidates.append((int(round(lo*fs)),k))
    # No overlap even between positive and fixation candidates.
    out=[];last=-1
    for s,k in sorted(set(candidates)):
        if s<last:continue
        out.append((s,k));last=s+int(span*fs)
    return out
def short_features(e,fs):
    e=np.asarray(e,float);q=np.isfinite(e).all((1,2))&(np.ptp(e,axis=2).max(1)<=2200)&(e.std(2).min(1)>=.01)
    f=np.full((len(e),8*e.shape[1]),np.nan)
    if q.any():
        z=oc.center(e[q]);u=oc.predictor(z,fs);r=lambda a:np.sqrt(np.mean(a*a,2));a=r(u);peak=np.max(abs(u),2)
        f[q]=np.concatenate([np.log(np.maximum(v,.01)) for v in (a,np.ptp(z,axis=2),r(np.diff(z,axis=2)),a/np.maximum(r(z),.01))]+[np.max(u,2)/np.maximum(peak,.01),np.min(u,2)/np.maximum(peak,.01),np.mean(abs(u)>=.5*peak[:,:,None],2),np.log(np.maximum(peak/np.maximum(a,.01),.01))],axis=1)
    return f
def record(p,run,m,prepare=False):
    import mne
    stem=f"sub-{p}/eeg/sub-{p}_task-tsr_run-{run}"
    suff=("_eeg.eeg","_eeg.vhdr","_eeg.vmrk","_eeg.json","_channels.tsv","_events.tsv","_events.json","_recording-eyetrack_physio.tsv.gz","_recording-eyetrack_physio.json")
    f={k:fetch(m,stem+k,prepare) for k in suff}
    with f["_channels.tsv"].open(encoding="utf-8-sig") as a:ch={r["name"]:r for r in csv.DictReader(a,delimiter="\t")}
    if any(ch[k]["type"]!="EEG" or ch[k]["status"]!="good" for k in SENSORS):raise ValueError("EEG proxy channels missing")
    meta=json.loads(f["_recording-eyetrack_physio.json"].read_text());fs=int(meta["SamplingFrequency"]);offset=float(meta["StartTime"])
    if fs!=500 or not np.isfinite(offset):raise ValueError("Optical clock")
    with gzip.open(f["_recording-eyetrack_physio.tsv.gz"],"rt") as a:z=np.genfromtxt(a,delimiter="\t",missing_values=["n/a","NaN"],filling_values=np.nan)
    pupil=z[:,meta["Columns"].index("eye1_pupil_size")]
    with f["_events.tsv"].open(encoding="utf-8-sig") as a:rows=list(csv.DictReader(a,delimiter="\t"))
    events,fix=label_events(rows)
    raw=mne.io.read_raw_brainvision(f["_eeg.vhdr"],verbose="ERROR")
    try:
        if raw.info["sfreq"]!=fs:raise ValueError("EEG rate")
        x=raw.get_data(picks=list(SENSORS))*1e6
    finally:raw.close()
    e=np.stack([x[0]-x[2],x[1]-x[3],x[0]-x[1]])
    s=event_windows(events,fix,pupil,offset,fs,e.shape[1]);n=int(.4*fs)
    windows=np.stack([e[:,i:i+n] for i,k in s]) if s else np.empty((0,3,n))
    y=np.asarray([k for i,k in s],int);ftr=short_features(windows,fs);q=np.isfinite(ftr).all(1)
    return ftr[q],y[q],dict(source={stem+k:m[stem+k]["checksum"] for k in suff},optical_events={str(k):sum(a[2]==k for a in events) for k in (-1,1,2,3)},retained={str(k):int((y[q]==k).sum()) for k in range(4)})
def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"optical-types-protocol.json",POLICY);m=manifest(prepare)
    def load(people,runs):
        z=[(p,r,record(p,r,m,prepare)) for p in people for r in runs]
        return np.concatenate([v[0] for _,_,v in z]),np.concatenate([v[1] for _,_,v in z]),{f"{p}-{r}":v[2] for p,r,v in z}
    a,b,c=[load(HISTORY,[r]) for r in RUNS]
    model=to.TypeConfidence().fit(*(v[:2] for v in (a,b,c)))
    lock(out/"optical-types-history.json",dict(source={**a[2],**b[2],**c[2]},metadata=model.metadata))
    f,y,source=load(HELD,RUNS);p,s=model.choose(f)
    result=dict(source=source,windows=len(y),audit=model.audit(f,y),confusion=[[int(((y==i)&(p==j)).sum()) for j in range(4)] for i in range(4)])
    lock(out/"optical-types-held.json",result);print("OPTICAL TYPES",result["windows"],result["audit"],flush=True)
    cache=Path("data/ocular_v60/features");cache.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache/"optical-types-held.npz",features=f,labels=y,confidence=s,predicted=p)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.0.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
