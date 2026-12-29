"""Pinned scalp EEG externally instructed withholding/slow-response proxies.

Never relabel a withheld response as spontaneous veto. No online command use.
"""
import argparse,csv,hashlib,json,re
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.signal import periodogram,detrend
from . import voluntary_evidence_data as v85
SOURCE="nm001799/v1.0.3"
FIT=(1,3,5,7,9,11)
HELD=(2,4,6,8,10,12)
FS=512
CENTRAL=("C3","C4","FC1","FC2","CP1","CP2")
FRONT=("F3","Fz","F4")
POST=("P3","Pz","P4")
NAMES=CENTRAL+FRONT+POST

def verify(path,r):
    p=Path(path);n=p.stat().st_size
    if n!=r["size"]:raise ValueError("size")
    h=hashlib.sha1(b"blob "+str(n).encode()+b"\0") if r["checksum_algorithm"]=="git" else hashlib.new(r["checksum_algorithm"])
    with p.open("rb") as f:
        while b:=f.read(2**20):h.update(b)
    if h.hexdigest()!=r["checksum"]:raise ValueError("checksum")

def header(text):
    if any(s not in text for s in ("NumberOfChannels=48","SamplingInterval=1953.125","DataOrientation=MULTIPLEXED","BinaryFormat=IEEE_FLOAT_32")):raise ValueError("unexpected header")
    rows=re.findall(r"^Ch(\d+)=([^,]+),[^,]*,([^,]+),([^,\r\n]+)$",text,re.M)
    if len(rows)!=48 or [int(x[0]) for x in rows]!=list(range(1,49)):raise ValueError("channel layout")
    names=[r[1] for r in rows];scale=np.array([float(r[2]) for r in rows])
    if len(set(names))!=48 or not set(NAMES+("Status",))<=set(names) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError("channel identity")
    return names,scale

def trials(text,status,fs=FS):
    rows=list(csv.DictReader(text.splitlines(),delimiter="\t"));last=-1;stims=[];rejected=Counter();pending=None
    code={1:(1,1),2:(1,0),3:(2,1),4:(2,0)}
    expected={1:{10,11},2:{20,21},3:{30,31},4:{40,41}}
    for r in rows:
        t=float(r["onset"])*fs;i=round(t);c=int(r["value"])
        if not np.isfinite(t) or abs(t-i)>.01 or i<0 or i>=len(status) or i<last:raise ValueError("native event time")
        last=i
        # BIDS derived annotations independently cross-check physical Status code.
        if not np.isclose(status[i],c,atol=.01):raise ValueError("native trigger disagreement")
        if c in code:
            if pending is not None:rejected["unpaired_stimulus"]+=1
            pending=(i,c,len(stims)+rejected["unpaired_stimulus"])
        elif c in (10,11,20,21,30,31,40,41):
            if pending is None:rejected["unpaired_response"]+=1;continue
            k,s,order=pending;pending=None
            rt=(i-k)/fs
            if c not in expected[s] or not 0<rt<=1.02:rejected["inconsistent_outcome"]+=1;continue
            if r["response_time"]!="n/a" and abs(float(r["response_time"])-rt)>1/fs:rejected["response_clock"]+=1;continue
            if c%10==0 and abs(rt-1)>2/fs:rejected["withhold_clock"]+=1;continue
            block,nogo=code[s];pressed=c%10==1
            stims.append((k,block,nogo,int(pressed),rt,order))
    if pending is not None:rejected["unpaired_stimulus"]+=1
    return stims,dict(rejected)

def spectrum(x,fs):
    # Only past samples in each window. Median common-channel reference,
    # local linear detrend. 200 ms gives ~5 Hz resolution, not precise peaks.
    x=np.asarray(x,float)
    if x.shape[1]!=len(NAMES) or not np.isfinite(x).all():return None
    x=x-np.median(x,axis=1,keepdims=True)
    if np.any(np.ptp(x,axis=0)>250) or np.any(np.ptp(x,axis=0)<.2):return None
    f,p=periodogram(detrend(x,axis=0),fs=fs,axis=0,window="hann",detrend=False)
    return np.stack([np.log(np.maximum(p[(f>=lo)&(f<hi)].sum(0),1e-12)) for lo,hi in ((4,8),(8,13),(13,30),(30,45))],axis=1)

def windows(raw,t,fs):
    n=round(.2*fs);gap=round(.05*fs)
    if t-gap-n<0 or t+n>len(raw):return None
    a=spectrum(raw[t-gap-n:t-gap],fs);b=spectrum(raw[t:t+n],fs)
    return None if a is None or b is None else np.stack((a,b))

def extract(raw_root,manifest,root,participants=FIT+HELD):
    by={r["path"]:r for r in manifest};root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for p in participants:
        stem=f"sub-{p:03d}/eeg/sub-{p:03d}_task-gonogo_run-01"
        files={s:Path(raw_root)/(stem+s) for s in ("_eeg.vhdr","_eeg.eeg","_events.tsv","_channels.tsv")}
        for s,f in files.items():verify(f,by[stem+s])
        names,scale=header(files["_eeg.vhdr"].read_text(encoding="utf-8-sig"))
        channels=list(csv.DictReader(files["_channels.tsv"].read_text().splitlines(),delimiter="\t"))
        if [r["name"] for r in channels]!=names or any(r["status"]!="good" for r in channels if r["name"] in NAMES):raise ValueError("channel metadata")
        raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r").reshape(-1,48)
        ix=[names.index(n) for n in NAMES];signal=np.asarray(raw[:,ix],float)*scale[ix]
        events,errors=trials(files["_events.tsv"].read_text(),raw[:,names.index("Status")]*scale[names.index("Status")])
        x=[];meta=[];counts=Counter()
        for t,b,nogo,pressed,rt,order in events:
            key=f"{nogo}:{pressed}";counts["source_"+key]+=1
            if pressed and rt<.25:counts["early_"+key]+=1;continue
            w=windows(signal,t,FS)
            if w is None:counts["artifact_"+key]+=1;continue
            x.append(w);meta.append((b,nogo,pressed,rt,order));counts["eligible_"+key]+=1
        f=root/f"sub-{p:03d}.npz";np.savez_compressed(f,x=np.asarray(x).reshape(-1,2,len(NAMES),4),meta=np.asarray(meta).reshape(-1,5))
        f.with_suffix(".json").write_text(json.dumps(dict(person=p,source=SOURCE,counts=dict(counts),errors=errors,hashes={s:by[stem+s]["checksum"] for s in files}),indent=2)+"\n")
        print(p,len(events),len(x),dict(counts),flush=True)

def thapa(raw_root,manifest,root):
    """Freshly extract same common-channel representation from historical Thapa,
    both true recording dates. All are actual movement preparation proxies only.
    """
    by={r["path"]:r for r in manifest};root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for p,day,stem in v85.plan(manifest):
        name=Path(stem).name
        files={s:Path(raw_root)/(name+s) for s in ("_eeg.vhdr","_eeg.eeg","_events.tsv","_eeg.vmrk")}
        for s,f in files.items():verify(f,by[stem+s])
        names,scale=v85.header(files["_eeg.vhdr"].read_text(encoding="utf-8-sig"))
        dates=re.findall(r"^Mk\d+=New Segment,,1,1,0,(\d{8})\d*",files["_eeg.vmrk"].read_text(),re.M)
        if len(dates)!=1:raise ValueError("native date")
        raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r").reshape(-1,39)
        ix=[names.index(n) for n in NAMES];aix=[names.index(n) for n in v85.AXES]
        signal=np.asarray(raw[:,ix],float)*scale[ix];axes=np.asarray(raw[:,aix],float)*scale[aix]
        events,total,missing=v85.events(files["_events.tsv"].read_text(),len(raw))
        x=[]
        for t in events:
            k=v85.kinematic(axes,t)
            if k is None:continue
            anchor=k["onset"]-150 # 600ms before observed onset; window ends 400ms before
            if anchor-63<max(k["low"],k["cue"]) or not v85.quiet(axes,k,anchor-63,anchor+100,"strict"):continue
            w=windows(signal,anchor,v85.FS)
            if w is not None:x.append(w)
        f=root/(name+".npz");np.savez_compressed(f,x=np.asarray(x).reshape(-1,2,len(NAMES),4))
        f.with_suffix(".json").write_text(json.dumps(dict(person=p,day=day,date=dates[0],source=v85.SOURCE,annotated=total,missing=missing,eligible=len(x)),indent=2)+"\n")
        print("movement",p,day,len(x),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--raw-root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--thapa",action="store_true");a=p.parse_args()
    (thapa if a.thapa else extract)(a.raw_root,json.loads(a.manifest.read_text()),a.root)
