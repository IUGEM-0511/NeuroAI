"""v4.6 two-date EEG replay, with documented arrow-offset windows.
Graz's original competition protocol takes precedence over inaccurate
generic task-description fields in the NEMAR derivative. Zhou offset unknown.
"""
import argparse,csv,json,shutil,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from .autonomous_rest import verify_source
from .cue_decoupling_data import hashfile

ROOT=Path("data/delay_v46")
BASE={"graz":"https://data.nemar.org/nm000139/v1.0.3/","zhou":"https://data.nemar.org/nm000237/v1.1.0/"}
# Graz's complete EEG montage, present in corrected Zhou 41 EEG cap.
CHANNELS=("Fz","FC3","FC1","FCz","FC2","FC4","C5","C3","C1","Cz","C2","C4","C6",
          "CP3","CP1","CPz","CP2","CP4","P1","Pz","P2","POz")
BANDS=((1,4),(4,8),(8,13),(13,20),(20,30))
WIDTH=1.;HOP=.25
EARLY=0;LATE=1;NEGATIVE=2
STATES={0:"blank intertrial interval",1:"left hand imagery",2:"right hand imagery",3:"feet imagery",4:"tongue imagery",5:"instructed idle",6:"pre-cue fixation"}
SPLIT={"fit":{"graz":[1,2,3,4],"zhou":[1,2,3,4]},
       "validation":{"graz":[5,6],"zhou":[5,6,7]},
       "audit":{"graz":[7,8,9],"zhou":[8,9,10,11,12]}}
EXCLUDED={("zhou",2,1,2):"38 trials instead of protocol 40; unbalanced classes",
          ("zhou",10,0,0):"overlapping event durations and incomplete trials"}
SCHEMA="delayed-v46-22ch-1s-250ms-v1"
LABELS={"left_hand":1,"right_hand":2,"feet":3,"tongue":4,"rest":5}

def records(include_excluded=False):
    for phase,domains in SPLIT.items():
        for domain,people in domains.items():
            for p in people:
                for j,day in enumerate(("0train","1test") if domain=="graz" else ("0","6")):
                    for run in range(6 if domain=="graz" else 3):
                        if not include_excluded and (domain,p,j,run) in EXCLUDED:continue
                        prefix=f"sub-{p}/ses-{day}/eeg/sub-{p}_ses-{day}_task-imagery_run-{run}"
                        yield phase,domain,p,j,run,prefix

def manifest(domain):
    p=ROOT/(domain+".json")
    if not p.exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        with urlopen(BASE[domain]+"manifest.json",timeout=60) as f:p.write_bytes(f.read())
    return {r["path"]:r for r in json.loads(p.read_text())}

def fetch(domain,row):
    p=ROOT/domain/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verify_source(p,row);return p
    if row["bytes_url"]!=BASE[domain]+row["path"]:raise ValueError("Unpinned source")
    tmp=p.with_suffix(p.suffix+".part")
    for i in range(3):
        try:
            with urlopen(row["bytes_url"],timeout=120) as f,tmp.open("wb") as out:shutil.copyfileobj(f,out,2**20)
            verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==2:raise
            time.sleep(i+1)

def parse_events(path,domain,fs,n):
    with path.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f,delimiter="\t"))
    out=[];duration=4 if domain=="graz" else 5
    expected={1,2,3,4} if domain=="graz" else {1,2,3,5}
    # BIDS 'value' is alphabetically remapped, use documented trial_type.
    for r in rows:
        a=int(r["sample"]);length=round(float(r["duration"])*fs);y=LABELS[r["trial_type"]]
        if y not in expected or length!=duration*fs or abs(float(r["onset"])*fs-a)>1.1 or a<0 or a+length>n:
            raise ValueError("Unexpected event class/timing")
        if out and a<out[-1][0]+length:raise ValueError("Overlapping trials")
        out.append((a,y))
    need=48 if domain=="graz" else 40
    if len(out)!=need or any(sum(y==c for _,y in out)!=need//4 for c in expected):
        raise ValueError("Unexpected per-run class count")
    return out

def intervals(events,domain,fs,n):
    """Use early arrow period and delayed fully-contained windows; exclude
    transition, warning tone, and uncertain task boundaries. Calibration and
    evaluation keep the exact same time windows. Nonmotor fixation is distinct
    from blank and Zhou's explicitly instructed idle.
    """
    dur=4 if domain=="graz" else 5
    pre=2 if domain=="graz" else 1
    out=[]
    for i,(a,y) in enumerate(events):
        # Fixation only when a full interval exists; avoid auditory warning,
        # initial fixation onset and cue onset. Zhou 1s fixation is too short
        # after guards for this 1s window, so exclude it.
        if domain=="graz":
            lo=a-round(1.75*fs);hi=a-round(.25*fs)
            if lo>=0 and (i==0 or lo>=events[i-1][0]+dur*fs):
                out.append((lo,hi,6,NEGATIVE,i*3))
        # Early 0-1.25s. Zhou has no verified offset, same early time band.
        out.append((a,a+round(1.25*fs),y,EARLY,i*3+1))
        # Graz direction arrow ended at +1.25s; 250ms washout; no window
        # touches the appearance, disappearance or subsequent task offset.
        out.append((a+round(1.5*fs),a+dur*fs,y,LATE,i*3+1))
        if i+1<len(events):
            lo=a+round((dur+.25)*fs);hi=events[i+1][0]-round((pre+.25)*fs)
            if hi-lo>=fs and hi<=n:out.append((lo,hi,0,NEGATIVE,i*3+2))
    return out

def window_plan(events,domain,fs,n):
    st=[];ys=[];ph=[];ts=[];ticks=[];k=0
    for lo,hi,y,p,t in intervals(events,domain,fs,n):
        if not (0<=lo<hi<=n):raise ValueError("Interval outside recording")
        # 250 Hz gives fractional 62.5-sample hop; round from absolute
        # relative grid to avoid drift. A synthetic index tracks adjacency.
        count=int(np.floor((hi-lo-fs)/(HOP*fs)+1e-9))+1
        starts=lo+np.rint(np.arange(max(0,count))*HOP*fs).astype(int)
        for a in starts:
            if a+fs>hi:raise ValueError("Window crosses interval")
            st.append(a);ys.append(y);ph.append(p);ts.append(t);ticks.append(k);k+=1
        k+=4  # explicit gaps between trial/phase/negative segment
    return tuple(np.array(a,dtype=int) for a in (st,ys,ph,ts,ticks))

def extract(x,fs,starts):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[0]!=len(CHANNELS) or fs not in (250,500):raise ValueError("Montage/rate")
    if (starts<0).any() or (starts+fs>x.shape[1]).any():raise ValueError("Window bounds")
    result=np.full((len(starts),len(CHANNELS)+2,len(BANDS)),np.nan,np.float32);good=np.zeros(len(starts),bool)
    taper=np.hanning(fs);freq=np.fft.rfftfreq(fs,1/fs)
    for i in range(0,len(starts),256):
        a=np.stack([x[:,s:s+fs] for s in starts[i:i+256]])
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=2).max(1)<=300)&(a.std(2).min(1)>=.05)
        if ok.any():
            v=a[ok];v-=v.mean(1,keepdims=True)
            # Two physical local contrasts, not exact surface Laplacians.
            foc=np.stack([v[:,7]-v[:,[1,6,8,13]].mean(1),v[:,11]-v[:,[5,10,12,17]].mean(1)],axis=1)
            v=np.concatenate([v,foc],axis=1);v-=v.mean(2,keepdims=True)
            s=np.abs(np.fft.rfft(v*taper,axis=2))**2/(taper@taper)
            z=np.stack([np.log(np.maximum(s[:,:,(freq>=lo)&(freq<hi)].mean(2),1e-9)) for lo,hi in BANDS],axis=2)
            result[i+np.flatnonzero(ok)]=z
        good[i:i+len(ok)]=ok
    return result,good

def feature_path(rec):
    _,domain,p,j,run,_=rec
    return ROOT/"features"/f"{domain}-{p}-{j}-{run}.npz"

def identity(rec,man):
    _,domain,p,j,run,prefix=rec
    return dict(schema=SCHEMA,domain=domain,person=p,date=j,run=run,
        sources=[man[prefix+s] for s in ("_eeg.bdf","_eeg.json","_channels.tsv","_events.tsv")])

def load(rec,man):
    dest=feature_path(rec)
    if json.loads(dest.with_suffix(".json").read_text())!=dict(identity(rec,man),sha256=hashfile(dest)):raise ValueError("Feature provenance")
    with np.load(dest,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    n=len(r["ok"])
    if r["x"].shape!=(n,24,5) or any(r[k].shape!=(n,) for k in ("y","phase","trial","tick","ok")) or not np.isfinite(r["x"][r["ok"]]).all() or np.any(np.diff(r["tick"])<=0):
        raise ValueError("Feature validation")
    return r

def prepare(rec,man,download=True):
    import mne
    _,domain,p,j,run,prefix=rec
    dest=feature_path(rec);dest.parent.mkdir(parents=True,exist_ok=True)
    idn=identity(rec,man)
    if dest.exists() and dest.with_suffix(".json").exists():load(rec,man);return dest
    rr=idn["sources"]
    files=[fetch(domain,r) if download else ROOT/domain/r["path"] for r in rr]
    for p,r in zip(files,rr):verify_source(p,r)
    eeg=json.loads(files[1].read_text())
    fs=250 if domain=="graz" else 500
    if eeg["TaskName"]!="imagery" or eeg["SamplingFrequency"]!=fs:raise ValueError("Unexpected metadata")
    with files[2].open(encoding="utf-8-sig",newline="") as f:channels={r["name"]:r["type"] for r in csv.DictReader(f,delimiter="\t")}
    if any(channels.get(c)!="EEG" for c in CHANNELS):raise ValueError("Missing common montage")
    raw=mne.io.read_raw_bdf(files[0],preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=fs:raise ValueError("Raw sampling mismatch")
        e=parse_events(files[3],domain,fs,raw.n_times)
        s,y,phase,trial,tick=window_plan(e,domain,fs,raw.n_times)
        x,ok=extract(raw.get_data(picks=list(CHANNELS))*1e6,fs,s)
    finally:raw.close()
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,x=x,ok=ok,y=y,phase=phase,trial=trial,tick=tick)
    tmp.replace(dest);dest.with_suffix(".json").write_text(json.dumps(dict(idn,sha256=hashfile(dest)))+"\n")
    return dest

def run(download):
    manifests={n:manifest(n) for n in BASE}
    def one(rec):print("ready",prepare(rec,manifests[rec[1]],download),flush=True)
    with ThreadPoolExecutor(4) as ex:list(ex.map(one,records()))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cached-raw",action="store_true");run(not p.parse_args().cached_raw)
