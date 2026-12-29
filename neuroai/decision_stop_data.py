"""Native-clock externally prompted stopping outcome diagnostics (OSF dcb6g).

No stop-task outcome is a label for self-chosen cancellation or consent.
Measured thumb EMG is used only to reject contaminated EEG windows.
"""
import argparse, hashlib, json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.io import loadmat
from scipy.signal import periodogram
from .decision_evidence_data import ROOT

FS=5000
FIT=(1,2,3,4)
HELD=(5,6,7,9)
CHANNELS=("C3","Cz","C4","F3","Fz","F4","P3","Pz","P4")
EMG=("emgL","emgR")
END_MS=(-100,75)
WINDOW_MS=500
GUARD_MS=100
BLOCK=100
STARTS={3,9,4,5,13,19}
STOP_START={4:(6,109,0),5:(7,103,1)}
BLOCK_MARKERS={30,40}
SOURCE="https://osf.io/dcb6g/"
# Author marker map: ROSS_02_ExG_preprocessing.m, https://osf.io/download/jf5un/
# Author response window = one second.

def event_rows(events,n):
    out=[]
    for a in events:
        s=str(a["type"]).strip()
        if s=="boundary":continue
        if not s.startswith("S"):raise ValueError("unknown event type")
        k=int(s[1:].strip());pos=float(a["latency"])
        if pos!=int(pos) or not 1<=pos<=n:raise ValueError("event clock")
        out.append((k,int(pos)-1))
    if any(b[1]<a[1] for a,b in zip(out,out[1:])):raise ValueError("event order")
    return out

def parse_events(events,n):
    rows=event_rows(events,n)
    out=[];block=0;mode=None;trial=0;excluded={}
    def reject(k):excluded[k]=excluded.get(k,0)+1
    for i,(code,go) in enumerate(rows):
        if code in BLOCK_MARKERS:block+=1;mode=code
        if code not in STARTS:continue
        trial+=1
        if code not in STOP_START:continue
        stopcode,response,hand=STOP_START[code]
        j=i+1
        while j<len(rows) and rows[j][0] not in STARTS|BLOCK_MARKERS:j+=1
        events2=rows[i+1:j]
        stops=[(k,t) for k,t in events2 if k in (6,7)]
        responses=[(k,t) for k,t in events2 if k in (103,109) and t<=go+FS]
        if mode!=30 or len(stops)!=1 or stops[0][0]!=stopcode:reject("stop_marker");continue
        stop=stops[0][1];ssd=stop-go
        # Actual event latency must closely match the task's 50ms staircase.
        nominal=round(ssd/250)*250
        if not 0<ssd<FS or abs(ssd-nominal)>25:reject("ssd_clock");continue
        if len(responses)>1 or (responses and (responses[0][0]!=response or responses[0][1]<=stop)):reject("wrong_multiple_premature");continue
        resp=responses[0][1] if responses else -1
        out.append(dict(trial=trial,block=block,hand=hand,go=go,stop=stop,ssd=ssd,nominal=nominal,y=int(bool(responses)),response=resp))
    return out,excluded

def activity(raw,go,idx):
    # Local derivative RMS in 20ms non-overlapping blocks, from -600 to +1000ms.
    start=go-3000;end=go+5000
    if start<0 or end>raw.shape[1]:return None
    x=np.asarray(raw[idx,start:end],float)
    if x.shape!=(2,8000) or not np.isfinite(x).all():return None
    e=np.sqrt(np.mean(np.diff(x.reshape(2,-1,BLOCK),axis=2)**2,axis=2))
    b=e[:,:20];med=np.median(b,axis=1,keepdims=True)
    scale=np.maximum(1.4826*np.median(abs(b-med),axis=1,keepdims=True),np.maximum(med*.1,1e-12))
    z=(e-med)/scale;high=(z>=5)&(e>=1.8*np.maximum(med,1e-12))
    sustain=high[:,:-1]&high[:,1:]
    first=np.flatnonzero(sustain.any(axis=0))
    onset=start+int(first[0])*BLOCK if len(first) else -1
    return z,high,onset,sustain,start

def feature(raw,idx,end):
    start=end-WINDOW_MS*5
    if start<0 or end>raw.shape[1]:raise ValueError("window boundary")
    x=np.asarray(raw[idx,start:end],float)
    if x.shape!=(9,WINDOW_MS*5) or not np.isfinite(x).all():raise ValueError("window shape")
    f,p=periodogram(x,fs=FS,axis=-1,window="hann",detrend="constant",scaling="spectrum")
    bands=np.stack([np.log(np.maximum(p[:,(f>=a)&(f<b)].sum(1),1e-12)) for a,b in ((8,13),(13,20),(20,30),(35,85))],axis=1)
    # Local signed amplitude trajectory, an RP-like proxy not a canonical
    # seconds-long, baseline-filtered Bereitschaftspotential.
    means=x.reshape(9,5,-1).mean(2)
    return np.c_[bands,means,np.log1p(np.ptp(x,axis=1))]

def eligible(raw,trial,idx,mi,phase):
    t=trial; e=activity(raw,t["go"],mi)
    if e is None:return None,"missing_emg"
    z,high,onset,sustain,origin=e
    # Failed externally prompted stopping must have a measured correct thumb
    # burst strictly before the actual response, with no earlier sustained burst.
    if t["y"]:
        if onset< t["go"] or onset>=t["response"]:return None,"failed_no_valid_emg"
        j=(onset-origin)//BLOCK
        if not sustain[t["hand"],j:min(j+2,sustain.shape[1])].any():return None,"wrong_emg"
    end=t["stop"]+phase*5;start=end-WINDOW_MS*5
    lo=(start-origin)//BLOCK;hi=(end+GUARD_MS*5-origin+BLOCK-1)//BLOCK
    if lo<0 or hi>high.shape[1] or high[:,lo:hi].any():return None,"emg_guard"
    if onset!=-1 and onset<end+GUARD_MS*5:return None,"earlier_emg"
    # Reference is strictly before initial cue and shared across phases.
    ref_end=t["go"]-500
    if ref_end>end:return None,"reference_after_window"
    return dict(t,window=feature(raw,idx,end),reference=feature(raw,idx,ref_end),
                emg=np.max(z[:,lo:hi],axis=1),onset=onset,end=end),"eligible"

def match(items):
    """Same subject/block, initial arrow, stop arrow, nominal SSD; single-use."""
    cand=[]
    for i,a in enumerate(items):
        for b in items[i+1:]:
            if a["y"]==b["y"] or any(a[k]!=b[k] for k in ("block","hand","nominal")) or abs(a["ssd"]-b["ssd"])>25:continue
            pos,neg=(a,b) if a["y"] else (b,a)
            cand.append((pos,neg))
    used=set();result=[];balance=0
    while True:
        q=[(a,b) for a,b in cand if a["trial"] not in used and b["trial"] not in used]
        if not q:return result
        a,b=min(q,key=lambda ab:(abs(balance+(1 if ab[0]["trial"]<ab[1]["trial"] else -1)),abs(ab[0]["trial"]-ab[1]["trial"]),abs(ab[0]["ssd"]-ab[1]["ssd"]),ab[0]["trial"],ab[1]["trial"]))
        result.append((a,b));used.update((a["trial"],b["trial"]));balance+=1 if a["trial"]<b["trial"] else -1

def extract(path,person,checksum):
    eeg=loadmat(path,simplify_cells=True)["EEG"];raw=eeg["data"]
    names=[x["labels"] for x in eeg["chanlocs"]]
    if eeg["srate"]!=FS or len(names)!=len(set(names)) or not set(CHANNELS+EMG)<=set(names) or raw.shape[0]!=len(names):raise ValueError("clock/modalities")
    idx=[names.index(x) for x in CHANNELS];mi=[names.index(x) for x in EMG]
    trials,excluded=parse_events(eeg["event"],raw.shape[1]);result={};meta={}
    for j,phase in enumerate(END_MS):
        valid=[];rejected={}
        for t in trials:
            x,why=eligible(raw,t,idx,mi,phase)
            if x is None:rejected[why]=rejected.get(why,0)+1
            else:valid.append(x)
        pairs=match(valid)
        flat=[dict(t,pair=i) for i,ab in enumerate(pairs) for t in ab]
        for k in ("y","trial","block","hand","ssd","nominal","go","stop","response","onset","end","pair"):
            result[f"p{j}_{k}"]=np.asarray([t[k] for t in flat],int)
        for k,shape in (("window",(9,10)),("reference",(9,10)),("emg",(2,))):
            result[f"p{j}_{k}"]=np.asarray([t[k] for t in flat],float).reshape(-1,*shape)
        result[f"p{j}_person"]=np.full(len(flat),person,int)
        meta[str(phase)]=dict(eligible=len(valid),eligible_failed=sum(x["y"] for x in valid),eligible_successful=sum(not x["y"] for x in valid),pairs=len(pairs),rejected=rejected,successful_with_later_emg=sum(not x["y"] and x["onset"]>=0 for x in valid))
    return result,dict(person=person,source=SOURCE,sha256=checksum,file=Path(path).name,stop_trials=len(trials),failed=sum(t["y"] for t in trials),successful=sum(not t["y"] for t in trials),excluded=excluded,phases=meta,voluntary_cancel=False)

def verify_record(x,m):
    for j,phase in enumerate(END_MS):
        a={k[3:]:v for k,v in x.items() if k.startswith(f"p{j}_")};n=len(a["y"])
        if n!=2*m["phases"][str(phase)]["pairs"] or a["window"].shape!=(n,9,10) or a["reference"].shape!=(n,9,10) or a["emg"].shape!=(n,2) or not all(np.isfinite(v).all() and len(v)==n for v in a.values()) or len(set(a["trial"]))!=n or not np.all(a["person"]==m["person"]):raise ValueError("record identity")
        if not np.all(a["end"]==a["stop"]+phase*5) or not np.all(a["stop"]-a["go"]==a["ssd"]) or np.any((a["onset"]>=0)&(a["onset"]<a["end"]+GUARD_MS*5)):raise ValueError("guard")
        y=a["y"]==1
        if np.any(a["onset"][y]<a["go"][y]) or np.any(a["response"][y]<=a["onset"][y]) or np.any(a["response"][~y]!=-1) or m["voluntary_cancel"]:raise ValueError("response identity")
        for q in np.unique(a["pair"]):
            g=np.flatnonzero(a["pair"]==q)
            if len(g)!=2 or set(a["y"][g])!={0,1} or any(len(set(a[k][g]))!=1 for k in ("block","hand","nominal")) or np.ptp(a["ssd"][g])>25:raise ValueError("matched pair")

def files(root,manifest,raw_root):
    listing={v["attributes"]["name"]:v for v in json.loads(Path(manifest).read_text())["data"]}
    root=Path(root);root.mkdir(parents=True,exist_ok=True);raw_root=Path(raw_root);raw_root.mkdir(parents=True,exist_ok=True)
    for person in (*FIT,*HELD):
        filename=f"elStimSST{person:02d}_{(8 if person==9 else person):02d}_1_1.mat"
        row=listing[filename];attrs=row["attributes"];sha=attrs["extra"]["hashes"]["sha256"]
        path=raw_root/filename
        if not path.exists():
            with urlopen(row["links"]["download"],timeout=120) as src,path.open("wb") as dst:
                while b:=src.read(1024*1024):dst.write(b)
        digest=hashlib.sha256()
        with path.open("rb") as f:
            while b:=f.read(1024*1024):digest.update(b)
        if path.stat().st_size!=attrs["size"] or digest.hexdigest()!=sha:raise ValueError("source checksum")
        x,m=extract(path,person,sha);verify_record(x,m)
        out=root/f"sst-{person}.npz";np.savez_compressed(out,**x);out.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
        print(person,m["stop_trials"],m["failed"],m["successful"],m["phases"],flush=True)

def load(root=ROOT):
    records=[];meta=[]
    for p in (*FIT,*HELD):
        f=Path(root)/f"sst-{p}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        if m["person"]!=p or m["source"]!=SOURCE:raise ValueError("source identity")
        verify_record(x,m);records.append(x);meta.append(m)
    all_rows={}
    for j,phase in enumerate(END_MS):
        a={}
        for k in records[0]:
            if k.startswith(f"p{j}_"):a[k[3:]]=np.concatenate([x[k] for x in records])
        a["pair"]=np.array([f"{p}:{q}" for p,q in zip(a["person"],a["pair"])])
        all_rows[phase]=a
    return all_rows,meta

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--raw-root",type=Path,required=True);a=p.parse_args();files(a.root,a.manifest,a.raw_root)
