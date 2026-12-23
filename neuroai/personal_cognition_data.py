"""Pinned within-person multitask EEG feature extraction for offline research."""
import argparse,json,math,hashlib,shutil,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from . import autonomous_rest as verifier
from . import cho_temporal_data as cho
from . import cognitive_data as prev
from . import continuous_rest_data as old
from . import cross_day as cd

ROOT=Path("data/personal_v43")
RELEASES={"shin_a":"nm000267/v1.0.3","cmx":"on007554/v1.0.0"}
SCHEMA="personal-cognition-v43-2s-halfsec"
BANDS=((4,8),(8,13),(13,20),(20,30))
LABELS={0:"rest",1:"left",2:"right",3:"generic_mi",4:"arithmetic",5:"word",6:"closed_rest",7:"nback"}
SHIN=("F7","AFF5h","F3","AFp1","AFp2","AFF6h","F4","F8","AFF1h","AFF2h","Cz","Pz","FCC5h","FCC3h","CCP5h","CCP3h","T7","P7","P3","PPO1h","POO1","POO2","PPO2h","P4","FCC4h","FCC6h","CCP4h","CCP6h","P8","T8")
CMX=("FP1","FP2","F7","F8","F3","Fz","F4","FT7","FT8","T7","FC3","FC4","T8","TP7","C1","Cz","C2","TP8","C3","C4","CP1","CP2","P7","P3","Pz","P4","P8","PO7","PO3","PO4","PO8","Oz")
# Physical montage pairs only; do not invent C3/C4 equivalents for Shin.
PAIRS={"shin_a":(("FCC3h","FCC4h"),("CCP3h","CCP4h"),("FCC5h","FCC6h"),("CCP5h","CCP6h"),("F3","F4"),("P3","P4"),("T7","T8"),("P7","P8"),("POO1","POO2")),
       "cmx":(("C3","C4"),("C1","C2"),("FC3","FC4"),("CP1","CP2"),("F3","F4"),("P3","P4"),("T7","T8"),("P7","P8"),("PO3","PO4"))}
def manifest(name):
    ROOT.mkdir(parents=True,exist_ok=True);path=ROOT/(name+".json");base="https://data.nemar.org/"+RELEASES[name]+"/"
    if not path.exists():
        with urlopen(base+"manifest.json",timeout=60) as f:path.write_bytes(f.read())
    m={x["path"]:x for x in json.loads(path.read_text())}
    return m,base
def sources(name):
    m,base=manifest(name);specs={}
    # All subjects with complete predeclared session set; no outcome-based inclusion.
    subjects=sorted({p.split("/")[0] for p in m if p.startswith("sub-")},key=lambda p:int(p.split("-")[1]))
    for p in subjects:
        if name=="shin_a":
            sessions=("0imagery","1arithmetic","2imagery","3arithmetic")
            refs=[(s,"imagery",f"{p}/ses-{s}/eeg/{p}_ses-{s}_task-imagery_run-0","_eeg.bdf") for s in sessions]
        else:
            refs=[(s,t,f"{p}/ses-{s}/eeg/{p}_ses-{s}_task-{t}","_eeg.edf") for s in ("01","02") for t in ("mentalarithmetic","nback","motorimagery")]
        suffix=("_eeg.json","_channels.tsv","_events.tsv")
        if not all(k+ext in m for s,t,k,e in refs for ext in (e,*suffix)):continue
        for s,t,k,e in refs:
            rows=[m[k+z] for z in (e,*suffix)]
            if any(r["bytes_url"]!=base+r["path"] for r in rows):raise ValueError("Source URL mismatch")
            specs[p,s,t]=rows
    if not specs:raise ValueError("No complete participants")
    return specs
def fetch(name,row):
    p=ROOT/name/row["path"];p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():verifier.verify_source(p,row);return p
    tmp=p.with_suffix(p.suffix+".part")
    for i in range(4):
        try:
            with urlopen(row["bytes_url"],timeout=120) as r,tmp.open("wb") as w:shutil.copyfileobj(r,w,1024*1024)
            verifier.verify_source(tmp,row);tmp.replace(p);return p
        except Exception:
            if i==3:raise
            time.sleep(i+1)
def features(w,rate,channels,pairs):
    """Full-montage absolute/relative log bandpower and genuine bilateral covariance evidence."""
    w=np.asarray(w,float)
    if w.ndim!=3 or w.shape[1]!=len(channels) or not np.isfinite(w).all():raise ValueError("Invalid signal")
    z=np.fft.rfft((w-w.mean(-1,keepdims=True))*np.hanning(w.shape[-1]),axis=-1)
    f=np.fft.rfftfreq(w.shape[-1],1/rate);power=[];corr=[]
    for lo,hi in BANDS:
        q=z[...,(f>=lo)&(f<hi)];c=np.real(q@q.conj().swapaxes(-1,-2));d=np.maximum(np.diagonal(c,axis1=-2,axis2=-1),1e-12)
        power.append(d/(w.shape[-1]**2));corr.append(np.stack([c[:,channels.index(a),channels.index(b)]/np.sqrt(d[:,channels.index(a)]*d[:,channels.index(b)]) for a,b in pairs],1))
    d=np.stack(power,1);lp=np.log(np.maximum(d,1e-12));rel=lp-np.log(np.maximum(d.sum(1,keepdims=True),1e-12));lat=np.stack([lp[:,:,channels.index(a)]-lp[:,:,channels.index(b)] for a,b in pairs],-1)
    return np.concatenate([lp.reshape(len(w),-1),rel.reshape(len(w),-1),lat.reshape(len(w),-1),np.stack(corr,1).reshape(len(w),-1)],axis=1)
def label_shin(end,events,session):
    expected={"left_hand":1,"right_hand":2} if session.endswith("imagery") else {"subtraction":4,"rest":0}
    if set(e["trial_type"] for e in events)!=set(expected):raise ValueError("Shin event label discrepancy")
    if any(abs(float(e["sample"])/200-float(e["onset"]))>.006 or abs(float(e["duration"])-10)>1e-4 for e in events):raise ValueError("Shin timing discrepancy")
    return prev.event_labels(end,events,expected,2.)
def label_cmx(end,events,task):
    """Cue proxy for MI; conservative non-target task and pre-task proxy windows.

    Cue itself is short; never represent arbitrary long periods as proven intention.
    N-back target/possible button intervals excluded; remaining is attention proxy.
    """
    y=np.full(len(end),-1,int);trial=np.full(len(end),-1,int);on=np.full(len(end),np.nan)
    if not events or any(e["trial_type"] not in ("target","start","trigger") for e in events):raise ValueError("CMx event discrepancy")
    times=np.array([float(e["onset"]) for e in events]);a=float(times.min());b=float(times.max())
    if a<20 or b<a+120:raise ValueError("CMx recording bounds")
    # Pre-task prefix before the first stimulus (rest proxy, not annotated EO/EC).
    q=(end-2>=3)&(end<=min(20,a-2))
    y[q]=0;trial[q]=(end[q]//10).astype(int);on[q]=0
    if task=="motorimagery":
        targets=[float(e["onset"]) for e in events if e["trial_type"]=="target" and float(e["onset"])>a+1]
        if len(targets)<15 or len(targets)>20:raise ValueError("CMx MI cue count")
        for j,t in enumerate(targets):
            q=(end-2>=t-1e-6)&(end<=t+3.5+1e-6)
            if (y[q]>=0).any():raise ValueError("CMx cue overlap")
            y[q]=3;trial[q]=100+j;on[q]=t
    else:
        q=(end-2>=a+1)&(end<=b)
        if task=="nback":
            targets=[float(e["onset"]) for e in events if e["trial_type"]=="target"]
            if not 10<=len(targets)<=30:raise ValueError("CMx N-back target count")
            for t in targets:q&=(end<=t-1)|(end-2>=t+2)
        y[q]=4 if task=="mentalarithmetic" else 7;trial[q]=100+((end[q]-a)//10).astype(int);on[q]=a+10*((end[q]-a)//10)
    return y,trial,on
def paths(name,p,s,t):return ROOT/"features"/name/(f"{p}_{s}_{t}.npz")
def load(name,p,s,t,rows):
    dest=paths(name,p,s,t);j=json.loads(dest.with_suffix(".json").read_text())
    if j!=dict(schema=SCHEMA,domain=name,person=p,session=s,task=t,source=rows,sha256=cho.hashfile(dest)):raise ValueError("Feature cache provenance mismatch")
    with np.load(dest,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    n=len(r["y"])
    if r["x"].ndim!=2 or r["x"].shape[0]!=n or any(r[k].shape!=(n,) for k in ("ok","end","trial","on")) or not np.allclose(np.diff(r["end"]),.5) or not np.isfinite(r["x"][r["ok"]]).all():raise ValueError("Bad cached timeline")
    return dict(r,domain=name,person=p,session=s,task=t)
def prepare(name,p,s,t,rows):
    dest=paths(name,p,s,t);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.with_suffix(".json").exists():return load(name,p,s,t,rows)
    files=[fetch(name,r) for r in rows];meta=json.loads(files[1].read_text());chs={v["name"]:v for v in prev.read_tsv(files[2])}
    channels=SHIN if name=="shin_a" else CMX
    # Respect the recorded montage; allow verified actual CMx spelling only.
    if any(k not in chs or chs[k]["type"]!="EEG" or chs[k].get("status","good")!="good" for k in channels):raise ValueError("Missing or bad EEG channels")
    import mne
    reader=mne.io.read_raw_bdf if name=="shin_a" else mne.io.read_raw_edf
    raw=reader(files[0],include=list(channels),preload=False,verbose="ERROR")
    try:
        rate=int(round(raw.info["sfreq"]))
        if rate!=(200 if name=="shin_a" else 250) or abs(float(meta["SamplingFrequency"])-rate)>.05 or abs(raw.info["sfreq"]-rate)>.05:raise ValueError("Sample rate mismatch")
        x=raw.get_data(picks=list(channels))*1e6
    finally:raw.close()
    width=2*rate;starts=np.arange(0,x.shape[1]-width+1,rate//2);end=starts/rate+2
    events=prev.read_tsv(files[3]);y,trial,on=label_shin(end,events,s) if name=="shin_a" else label_cmx(end,events,t)
    # Causal 2 s windows, raw amplitude quality before features. No filtering across cue.
    out=[];oks=[]
    for batch in np.array_split(starts,max(1,math.ceil(len(starts)/64))):
        w=np.stack([x[:,i:i+width] for i in batch]);ok=np.isfinite(w).all((1,2))&(np.ptp(w,axis=-1).max(1)<=300)&(np.std(w,axis=-1).min(1)>=.05)
        f=np.full((len(w),4*(2*len(channels)+2*len(PAIRS[name]))),np.nan)
        if ok.any():f[ok]=features(w[ok],rate,channels,PAIRS[name])
        out.append(f);oks.append(ok)
    tmp=dest.with_suffix(".part.npz");np.savez_compressed(tmp,x=np.concatenate(out).astype(np.float32),ok=np.concatenate(oks),end=end,y=y,trial=trial,on=on);tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(schema=SCHEMA,domain=name,person=p,session=s,task=t,source=rows,sha256=cho.hashfile(dest)))+"\n")
    return load(name,p,s,t,rows)
def acquire(name,workers=16):
    spec=sources(name);jobs=[(r,k) for k,rows in spec.items() for r in rows]
    with ThreadPoolExecutor(workers) as ex:
        fs=[ex.submit(fetch,name,r) for r,k in jobs]
        for i,q in enumerate(as_completed(fs),1):
            q.result()
            if i%40==0 or i==len(fs):print(name,"verified",i,len(fs),flush=True)
    with ThreadPoolExecutor(5) as ex:
        fs=[ex.submit(prepare,name,*k,v) for k,v in spec.items()]
        for i,q in enumerate(as_completed(fs),1):
            q.result()
            if i%10==0 or i==len(fs):print(name,"features",i,len(fs),flush=True)
def records(name):return [load(name,*k,v) for k,v in sources(name).items()]
def proteus_records():
    """Existing nine-channel covariance records, real EO/EC, MI, math, word.
    Separate rest segments precede online runs; no fake hand direction label.
    """
    from . import continuous_rest_benchmark as b
    out=[]
    for name in ("proteus","proteus_bh"):
        for (p,k),r in old.records(name).items():
            z=r["c"];ok=r["ok"];v=np.full((len(ok),4*(9+9*8//2)*2),np.nan)
            if ok.any():
                a=z[ok];d=np.maximum(np.diagonal(a,axis1=-2,axis2=-1),1e-12);ii,jj=np.triu_indices(9,1)
                f=np.concatenate([np.log(d).reshape(len(a),2,-1),(a[...,ii,jj]/np.sqrt(d[...,ii]*d[...,jj])).reshape(len(a),2,-1)],-1)
                v[ok]=np.concatenate([f.mean(1),f[:,1]-f[:,0]],1)
            y=r["y"].copy();tr=r["trial"].copy();on=np.full(len(y),np.nan)
            if k.startswith("rest"):
                # Chronological disjoint halves; 10s pseudo-trials.
                for j in (0,1):
                    q=(r["end"]<=90) if j==0 else (r["end"]>=93)
                    t=np.floor(r["end"][q]/10).astype(int);t0=r["end"][q]-np.mod(r["end"][q],10);lab=np.full(q.sum(),6 if k.endswith("closed") else 0,int)
                    out.append(dict(domain="proteus",person=p,session="cal" if j==0 else "audit",task=k,x=v[q],ok=ok[q],end=r["end"][q],y=lab,trial=t,on=t0))
                continue
            events=prev.read_tsv(old.fetch(name,old.rows(name)[p,k][3]))
            for j,e in enumerate(events):
                on[tr==j]=float(e["onset"])
            # Same person's first Graz run onboarding; other Graz and both BH runs later audit.
            out.append(dict(domain="proteus",person=p,session="cal" if k=="graz0" else "audit",task=k,x=v,ok=ok,end=r["end"],y=y,trial=tr,on=on))
    return out
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("name",choices=RELEASES);a.add_argument("--workers",type=int,default=16);p=a.parse_args();acquire(p.name,p.workers)
