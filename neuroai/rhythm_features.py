"""Fine-spectrum data extraction with traceable source/quality and chronology."""
import argparse,csv,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from scipy.io import loadmat
from . import rhythm_data as rd
from . import cho_temporal_data as cho
from . import weibo_split_data as weibo
from . import cross_day as cd
from . import device_quality as dq

FREQ=np.arange(4.,35.)
WANG_CHANNELS="Fp1 Fpz Fp2 AF7 AF3 AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 T7 C5 C3 C1 Cz C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 F9 F10".split()
# Same 9 electrodes as earlier versions. Source label 3=feet, 4=both hands.
WANG_LABEL={1:1,2:2,3:7,4:3}
SCHEMA="rhythm-physical-relative-v1"

def spectrum(a,fs):
    """1 Hz grid; native 1.5 s Hann windows, zero padded to 2 s (not 1 Hz true resolution)."""
    a=np.asarray(a,float)
    if a.ndim!=3 or a.shape[1:]!=(cd.N,int(1.5*fs)):raise ValueError("Invalid window")
    if not np.isfinite(a).all():raise ValueError("Invalid signal")
    win=np.hanning(a.shape[-1]);x=(a-a.mean(-1,keepdims=True))*win
    p=np.abs(np.fft.rfft(x,n=2*fs,axis=-1))**2/(fs*np.sum(win**2))
    return (2*p[...,2*FREQ.astype(int)]).astype(np.float32)

def observed(a):
    f=np.isfinite(a).all((1,2))
    with np.errstate(invalid="ignore"):
        return f&(np.ptp(a,axis=-1).max(1)<=300)&(np.std(a,axis=-1).min(1)>=.1)

def assemble(a,fs,y,trial,physical,relative=None):
    if a.shape[0]!=2*len(y) or len(y)!=len(trial):raise ValueError("Invalid paired windows")
    if relative is None:relative=physical.copy()
    keep=physical|relative
    psd=np.full((len(a),cd.N,len(FREQ)),np.nan,dtype=np.float32)
    if keep.any():psd[keep]=spectrum(a[keep],fs)
    return dict(psd=psd.reshape(-1,2,cd.N,len(FREQ)),y=np.asarray(y,int),trial=np.asarray(trial,int),
                physical=physical.reshape(-1,2).all(1),relative=relative.reshape(-1,2).all(1))

def source(root,domain,p):
    import mne
    src=cho if domain=="Cho2017" else weibo
    path=root/src.prefix(p);meta=json.loads(Path(str(path)+"_eeg.json").read_text());fs=src.FS
    if meta["SamplingFrequency"]!=fs:raise ValueError("Wrong sample rate")
    with Path(str(path)+"_channels.tsv").open(encoding="utf-8-sig") as f:ch={v["name"]:v for v in csv.DictReader(f,delimiter="\t")}
    if any(k not in ch or ch[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Missing common channels")
    good=all(ch[k]["status"]=="good" for k in cd.CHANNELS)
    raw=mne.io.read_raw_bdf(str(path)+"_eeg.bdf",include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=fs or abs(raw.n_times/fs-meta["RecordingDuration"])>2:raise ValueError("Length mismatch")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    if domain=="Cho2017":
        ev=cho.starts(cho.labels(Path(str(path)+"_events.tsv")),x.shape[-1]);chunk=lambda v:np.stack([x[:,i:i+cho.WIN] for i in v])
    else:
        ev=weibo.labels(Path(str(path)+"_events.tsv"),x.shape[-1]);chunk=lambda v:weibo.chunks(x,v)
    a=chunk([s for _,_,t in ev for s in t])
    pre=chunk(range(0,src.PREFIX,src.WIN))
    if domain=="Cho2017":
        # Existing unknown physical scaling: no amplitude correction for the physical gate.
        phys=observed(a)&good&(observed(pre).sum()>=30)
        scale=cho.relative_scale(x)
        if scale is not None:
            adjusted=a*(100/scale);profile=dq.calibrate(pre);_,rel=dq.assess(a,profile);_,rp=dq.assess(pre,profile)
            rel&=observed(adjusted)&good&(observed(pre*(100/scale)).sum()>=30)&(rp.sum()>=30)
        else:rel=np.zeros(len(a),bool)
    else:
        profile=dq.calibrate(pre) if good else None;phys,rel=dq.assess(a,profile);pp,rp=dq.assess(pre,profile);phys&=good&(pp.sum()>=30);rel&=good&(rp.sum()>=30)
    return assemble(a,fs,[y for _,y,_ in ev],[i for i,_,_ in ev],phys,rel)

def wang(root,p,run):
    # MOABB Wang2025 loader and original dataset describe microvolt MAT epochs:
    # 62 channels x 1280 samples x trials, -1..4 s relative to cue, 256 Hz.
    b=loadmat(root/f"sourcedata/sub-{p:02d}/{run}.mat")
    x=b["EEG_data"];y=b["labels"].ravel();n=240 if run=="s1_calibration" else 160
    if x.shape!=(62,1280,n) or y.shape!=(n,) or set(y)!=set(WANG_LABEL) or not all((y==k).sum()==n//4 for k in WANG_LABEL):raise ValueError("Unexpected Wang file")
    x=x[[WANG_CHANNELS.index(k) for k in cd.CHANNELS]].transpose(2,0,1)
    # Matching completed 0.5–3.5 s cue-defined segments, not artificial rest.
    a=np.stack([x[:,:,384:768],x[:,:,768:1152]],axis=1).reshape(-1,cd.N,384)
    ph=observed(a)
    return assemble(a,256,[WANG_LABEL[int(k)] for k in y],np.arange(n),ph)

def paths(cache,d,p,run):
    a=cache/"features"/f"{d}-{p:02d}-{run}"
    return a.with_suffix(".npz"),a.with_suffix(".json")
def records(rows):
    for d,src in (("Cho2017",cho),("Weibo2014",weibo)):
        for p in rd.SOURCE_PEOPLE:
            rs=[v for v in rows[d] if v["path"].startswith(src.prefix(p))]
            if len(rs)!=len(src.SUFFIXES):raise ValueError("Incomplete source files")
            yield d,p,"session1",rs
    for p in rd.WANG_PEOPLE:
        for run in rd.WANG_RUNS:
            rs=[v for v in rows["Wang2025"] if v["path"]==f"sourcedata/sub-{p:02d}/{run}.mat"]
            if len(rs)!=1:raise ValueError("Wrong Wang source")
            yield "Wang2025",p,run,rs
def load(cache,d,p,run,rs):
    a,b=paths(cache,d,p,run)
    if json.loads(b.read_text())!=dict(schema=SCHEMA,domain=d,person=p,run=run,sha256=cho.hashfile(a),source=rs):raise ValueError("Feature cache identity mismatch")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if z["psd"].shape!=(len(z["y"]),2,cd.N,len(FREQ)) or len(z["trial"])!=len(z["y"]):raise ValueError("Invalid feature array")
    return dict(z,domain=d,p=p,run=run)
def extract(cache,d,p,run,rs):
    a,b=paths(cache,d,p,run);a.parent.mkdir(parents=True,exist_ok=True)
    if a.exists() and b.exists():load(cache,d,p,run,rs);return
    root=cache/"raw"/d
    for row in rs:
        f=root/row["path"]
        for _ in range(180):
            if f.exists():break
            time.sleep(1)
        cho.verify(f,row)
    z=wang(root,p,run) if d=="Wang2025" else source(root,d,p)
    t=a.with_suffix(".part.npz");np.savez_compressed(t,**z);t.replace(a)
    b.write_text(json.dumps(dict(schema=SCHEMA,domain=d,person=p,run=run,sha256=cho.hashfile(a),source=rs))+"\n")
    load(cache,d,p,run,rs)
def run(cache=rd.CACHE,workers=4):
    rows=rd.manifest(cache);rr=list(records(rows))
    with ThreadPoolExecutor(workers) as e:
        fs={e.submit(extract,cache,*r):r[:3] for r in rr}
        for n,f in enumerate(as_completed(fs),1):f.result();print("FEATURE",n,"/",len(rr),fs[f],flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=rd.CACHE);p.add_argument("--workers",type=int,default=4);a=p.parse_args();run(a.cache,a.workers)
if __name__=="__main__":main()
