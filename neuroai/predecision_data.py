"""Retrospective pre-response evidence, with native-clock guard and matched controls.

No annotation is a record of a person's subjective authorization. The Go/NoGo
source has EOG but not EMG; it cannot prove absence of pre-button muscle activity.
"""
import argparse,json,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import periodogram
from .intent_stage_data import fetch,read_tsv,clock,go_trials,physical
from .independent_intent_data import CHANNELS

ROOT=Path("data/predecision_v83")
VERSION="on003690/v1.0.0"
FIT=(19,20,21,22)
HELD=(23,25,26,28)
FS=500
BANDS=((6,8),(8,12),(12,18),(18,30),(35,85))
AUX=("VEO","HEO")

def segment(raw, end, duration=250, guard_anchor=None, guard=100):
    """Read ONLY the specified past samples, no whole-record filtering."""
    end=int(end)
    if end-duration<0 or end>raw.n_times:raise ValueError("window out of bounds")
    if guard_anchor is not None and end>guard_anchor-guard:raise ValueError("pre-response guard")
    z=raw.get_data(picks=list(CHANNELS+AUX),start=end-duration,stop=end)*1e6
    if z.shape!=(9,duration) or not np.isfinite(z).all():raise ValueError("invalid window")
    f,p=periodogram(z,fs=FS,window="hann",detrend="constant",axis=-1,scaling="spectrum")
    log=np.stack([np.log(np.maximum(p[:,(f>=a)&(f<b)].sum(-1),1e-12)) for a,b in BANDS],axis=1)
    # Slow signed local voltage contrast, not a zero-phase readiness-potential band-pass.
    slope=(z[:,:duration//4].mean(-1)-z[:,-duration//4:].mean(-1))
    amp=np.log1p(np.ptp(z,axis=-1))
    return np.c_[log,slope,amp]

def match(trials):
    """One to one within-run target-delay matching, before viewing EEG values."""
    g=[x for x in trials if x[1]=="go" and x[5]-x[4]>=125]
    n=[x for x in trials if x[1]=="nogo"]
    pairs=[]
    for a in g:
        if not n:break
        b=min(n,key=lambda x:(abs(x[6]-a[6]),x[0]))
        if abs(b[6]-a[6])>250:continue
        n.remove(b)
        pairs.append((a,b,a[5]-a[4]))
    return pairs

def passive_trials(rows,n):
    a=clock(rows,FS,n)
    k=[r["trial_type"] for r in rows];v=[r["value"] for r in rows]
    offset=int(k[0]=="task start")
    if k[offset:]!=["cue"]*30+["task end"] or v[offset:]!=["1"]*30+["10"] or (offset and v[0]!="9"):
        raise ValueError("passive marker identity")
    if np.any(np.diff(a[offset:-1])<3*FS):raise ValueError("passive cue spacing")
    return a[offset:-1]

def extract(p,run,m,root):
    import mne
    passive=run==0
    stem=f"sub-AB{p}/eeg/sub-AB{p}_task-{'passive' if passive else 'gonogo'}_run-{run or 1}"
    f,c=fetch(m,stem,("_eeg.set","_eeg.json","_events.tsv","_events.json","_channels.tsv"),VERSION,root)
    ch=read_tsv(f["_channels.tsv"]);physical(ch,FS,False)
    if json.loads(f["_eeg.json"].read_text())["SamplingFrequency"]!=FS:raise ValueError("clock")
    by={x["name"]:x["type"] for x in ch}
    if by.get("VEO")!="VEOG" or by.get("HEO")!="HEOG":raise ValueError("no physical EOG")
    raw=mne.io.read_raw_eeglab(f["_eeg.set"],preload=True,verbose="ERROR")
    rows=[];pairs=[]
    try:
        if raw.info["sfreq"]!=FS:raise ValueError("clock")
        events=read_tsv(f["_events.tsv"])
        if passive:
            a=passive_trials(events,raw.n_times)
            for j,t in enumerate(a):rows.append((j,"passive",int(t),-1,-1))
        else:
            trials=go_trials(events,raw.n_times)
            for j,k,pre,prep,target,button,delay in trials:
                rows.append((j,k,pre+FS,target,button))
            for a,b,rt in match(trials):
                for x in (a,b):
                    anchor=x[4]+rt
                    # windows end 400 and 200 ms before actual / pseudo button
                    pairs.append((a[0],x[0],x[1],rt,x[6],anchor,
                                  np.stack([segment(raw,anchor-off,guard_anchor=anchor) for off in (200,100)])))
        cue=np.array([np.stack([segment(raw,t-off) for off in (100,-375)]) for j,k,t,_,_ in rows])
    finally:raw.close()
    z=dict(cue=cue,trial=np.array([x[0] for x in rows]),condition=np.array([x[1] for x in rows]),
           cue_sample=np.array([x[2] for x in rows]),target=np.array([x[3] for x in rows]),button=np.array([x[4] for x in rows]),
           pair=np.array([x[0] for x in pairs],int),pair_trial=np.array([x[1] for x in pairs],int),
           pair_label=np.array([x[2] for x in pairs],dtype="U8"),rt=np.array([x[3] for x in pairs],int),
           delay=np.array([x[4] for x in pairs],int),anchor=np.array([x[5] for x in pairs],int),
           pre=np.array([x[6] for x in pairs]).reshape(-1,2,9,7))
    return z,dict(source=VERSION,person=p,run=run,checksums=c,license="CC0",n=len(rows),n_paired=len(pairs),
                  window_samples=250,ends_before_anchor=[200,100],eog=True,emg=False,strict_gate_eligible=False,
                  caveat="target tone identity, task order and early muscle activity not controlled; no subjective decision labels")

def acquire(root=ROOT,workers=5):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+VERSION+"/manifest.json",timeout=60) as f:m={x["path"]:x for x in json.load(f)}
    def one(t):
        p,r=t;path=root/f"go-{p}-{r}.npz"
        if path.exists() and path.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory() as d:z,meta=extract(p,r,m,Path(d))
            np.savez_compressed(path,**z);path.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
            print(p,r,len(z["condition"]),len(z["pair"]),flush=True)
        except Exception as e:print("ERROR",p,r,repr(e),flush=True)
    with ThreadPoolExecutor(workers) as pool:list(pool.map(one,[(p,r) for p in (*FIT,*HELD) for r in (0,1,2)]))

def load(root=ROOT):
    out=[]
    for p in (*FIT,*HELD):
        for r in (0,1,2):
            f=Path(root)/f"go-{p}-{r}.npz";m=json.loads(f.with_suffix(".json").read_text())
            with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
            if (m["source"],m["person"],m["run"],m["strict_gate_eligible"],m["n"],m["n_paired"])!=(VERSION,p,r,False,len(x["cue"]),len(x["pre"])):raise ValueError("identity")
            if x["cue"].shape!=(m["n"],2,9,7) or x["pre"].shape!=(m["n_paired"],2,9,7) or not np.isfinite(x["cue"]).all() or not np.isfinite(x["pre"]).all():raise ValueError("feature shape")
            for k in np.unique(x["pair"]):
                i=x["pair"]==k
                if i.sum()!=2 or set(x["pair_label"][i])!={"go","nogo"} or len(set(x["rt"][i]))!=1:raise ValueError("pair identity")
                j=np.where(i & (x["pair_label"]=="go"))[0][0]
                if x["anchor"][j]!=x["button"][x["trial"]==x["pair_trial"][j]][0]:raise ValueError("physical response mismatch")
            out.append((p,r,x,m))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--workers",type=int,default=5)
    a=p.parse_args();acquire(a.root,a.workers)
