"""Thapa2025 raw synchronized EEG/accelerometer, voluntary target & timing.
Movement timestamp is a kinematic proxy; no choice-to-cancel/consent label.
No EEG filtering uses future samples. Public source terms remain CC BY 4.0.
"""
import argparse,csv,json,re,hashlib
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import periodogram

SOURCE="nm000324/v1.0.1"
FS=250
FIT=(1,3,4,5)
HELD=(6,7,8,9)
DURATION=(.5,1.5,3.)
GUARD=100 # 400 ms before independently detected kinematic onset
STRIDE=25 # 100 ms independent accelerometer bins
CENTRAL=("C3","C4","FC1","FC2","CP1","CP2")
PERIPHERAL=("F3","Fz","F4","P3","Pz","P4")
OCULAR=("EOGU","EOGD","EOGL","EOGR")
AXES=("X","Y","Z")
NAMES=CENTRAL+PERIPHERAL+OCULAR
ROOT=Path("data/voluntary_v85")

def check_bytes(b,m):
    if len(b)!=m["size"]:raise ValueError("file size")
    h=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b) if m["checksum_algorithm"]=="git" else hashlib.new(m["checksum_algorithm"],b)
    if h.hexdigest()!=m["checksum"]:raise ValueError("hash mismatch")

def plan(manifest):
    paths=[r["path"] for r in manifest if r["path"].endswith("_eeg.eeg")]
    result=[]
    for person in FIT+HELD:
        for day in (1,2):
            stems=sorted(p[:-8] for p in paths if p.startswith(f"sourcedata/sub-{person:02d}/ses-{day:02d}/eeg/"))[:3]
            if len(stems)!=3:raise ValueError("missing fixed source run")
            result.extend((person,day,stem) for stem in stems)
    return result

def header(text):
    if any(x not in text for x in ("NumberOfChannels=39","SamplingInterval=4000","DataOrientation=MULTIPLEXED","BinaryFormat=IEEE_FLOAT_32")):raise ValueError("unexpected sampling/channel header")
    rows=re.findall(r"^Ch(\d+)=([^,]+),[^,]*,([^,]+),([^,\r\n]+)$",text,re.M)
    if len(rows)!=39 or [int(r[0]) for r in rows]!=list(range(1,40)):raise ValueError("channel layout")
    names=[r[1] for r in rows];scale=np.array([float(r[2]) for r in rows])
    if len(set(names))!=39 or not set(NAMES+AXES+("TRIG",))<=set(names) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError("channel identity")
    return names,scale

def events(text,length):
    rows=list(csv.DictReader(text.splitlines(),delimiter="\t"))
    if any(r["trial_type"] not in ("trial_start","trial_end","Tgt1","Tgt2","Tgt3","Tgt4") for r in rows):raise ValueError("unknown event")
    v=np.array([float(r["onset"])*FS for r in rows]);idx=np.rint(v).astype(int)
    if not np.isfinite(v).all() or np.any(idx<0) or np.any(idx>=length) or np.any(np.diff(idx)<0):raise ValueError("native clock")
    cues=[i for i,r in enumerate(rows) if r["trial_type"]=="trial_start"]
    out=[];previous_end=0;excluded=0
    for order,i in enumerate(cues):
        j=cues[order+1] if order+1<len(cues) else len(rows)
        local=rows[i:j];clock=idx[i:j]
        low=previous_end+50
        end=[k for k,r in enumerate(local) if r["trial_type"]=="trial_end"]
        previous_end=int(clock[end[-1]]) if end else int(clock[0]+12*FS)
        # Missing target is missing annotation, never a labeled refusal.
        if len(local)!=3 or local[1]["trial_type"] not in ("Tgt1","Tgt2","Tgt3","Tgt4") or local[2]["trial_type"]!="trial_end" or not clock[0]<clock[1]<clock[2]:
            excluded+=1;continue
        out.append(dict(order=order,cue=int(clock[0]),marked=int(clock[1]),end=int(clock[2]),target=int(local[1]["trial_type"][-1]),low=low))
    return out,len(cues),excluded

def accel_activity(axes,start,end):
    """Fixed local derivative RMS; robust baseline before cue."""
    if start<0 or end>len(axes) or end-start<STRIDE:return None
    x=np.asarray(axes[start:end],float);size=len(x)//STRIDE*STRIDE
    x=x[:size].reshape(-1,STRIDE,3)
    return np.sqrt(np.mean(np.diff(x,axis=1)**2,axis=(1,2)))

def kinematic(axes,t):
    cue=t["cue"];marked=t["marked"]
    base=accel_activity(axes,cue-500,cue-125)
    if base is None or len(base)<10:return None
    center=float(np.median(base));scale=max(1.4826*float(np.median(abs(base-center))),.1*center,1e-12)
    if not np.isfinite(center+scale) or center<=0:return None
    start=cue-125;energy=accel_activity(axes,start,min(t["end"],marked+250))
    if energy is None or not np.isfinite(energy).all():return None
    high=(energy>=1.6*center)&(energy>=center+4.5*scale)
    ix=np.flatnonzero(high[:-1]&high[1:])
    if not len(ix):return None
    onset=start+int(ix[0])*STRIDE
    # Independent sensor proxy must agree within 400 ms with source onset.
    if onset<cue or abs(onset-marked)>100:return None
    return dict(t,onset=onset,base=center,scale=scale)

def quiet(axes,t,start,end,mode="strict"):
    x=accel_activity(axes,start,end)
    if x is None or not np.isfinite(x).all():return False
    high=(x>=1.6*t["base"])&(x>=t["base"]+4.5*t["scale"])
    if mode=="strict":return bool(not high.any())
    if mode!="sustained":raise ValueError("quiet policy")
    # Exploratory: no two adjacent high bins anywhere, no single high bin
    # in the final 400 ms of the protected read interval.
    return bool(not np.any(high[:-1]&high[1:]) and not high[-4:].any())

def feature(eeg,start,end):
    if start<0 or end>len(eeg) or end-start<125:raise ValueError("feature window")
    x=np.asarray(eeg[start:end],float)
    if not np.isfinite(x).all():raise ValueError("nonfinite EEG")
    # Signed slow local trajectory and differences, no zero-phase filtering.
    # Native DC can be large: remove window's channel mean for spectral features.
    bins=np.array([a.mean(0) for a in np.array_split(x,5,axis=0)]).T
    slow=bins[:,1:]-bins[:,:1]
    f,p=periodogram(x-x.mean(0),fs=FS,axis=0,window="hann",detrend=False)
    rhythm=np.stack([np.log(np.maximum(p[(f>=lo)&(f<hi)].sum(0),1e-15)) for lo,hi in ((8,13),(13,20),(20,30))],axis=1)
    hf=np.log(np.maximum(p[(f>=35)&(f<90)].sum(0),1e-15))
    return np.c_[slow,rhythm,hf,np.log1p(np.ptp(x,axis=0))]

def windows(eeg,axes,t,end,min_start,mode="strict",durations=DURATION):
    start=end-int(max(durations)*FS)
    if start<min_start or end>t["onset"]-GUARD or not quiet(axes,t,start,end+50,mode):return None
    return np.stack([feature(eeg,end-round(w*FS),end) for w in durations])

def matching(valid):
    """Same run/target, earliest vs later actual timing; no trial reuse.
    Matching selection uses only event clock and accelerometer, not EEG.
    """
    cand=[]
    for i,a in enumerate(valid):
        for b in valid[i+1:]:
            if a["target"]!=b["target"]:continue
            p,q=sorted((a,b),key=lambda z:z["onset"]-z["cue"])
            gap=(q["onset"]-q["cue"])-(p["onset"]-p["cue"])
            if gap>=125:cand.append((p,q,gap))
    # Alternate order sign to limit order differences, then nearest order.
    out=[];used=set();balance=0
    while True:
        choices=[z for z in cand if z[0]["order"] not in used and z[1]["order"] not in used]
        if not choices:return out
        p,q,gap=min(choices,key=lambda z:(abs(balance+(1 if z[0]["order"]<z[1]["order"] else -1)),abs(z[0]["order"]-z[1]["order"]),-z[2],z[0]["order"]))
        used.update((p["order"],q["order"]));balance+=1 if p["order"]<q["order"] else -1;out.append((p,q))

def parse_run(files,mode="strict",durations=DURATION):
    names,scale=header(files["_eeg.vhdr"].read_text(encoding="utf-8-sig"))
    mark=files["_eeg.vmrk"].read_text(encoding="utf-8-sig")
    clocks=re.findall(r"^Mk\d+=New Segment,,1,1,0,(\d{8})\d*",mark,re.M)
    if len(clocks)!=1:raise ValueError("missing unique native recording date")
    raw=np.memmap(files["_eeg.eeg"],dtype="<f4",mode="r")
    if len(raw)%39:raise ValueError("binary length")
    raw=raw.reshape(-1,39)
    idx=[names.index(k) for k in NAMES];aidx=[names.index(k) for k in AXES]
    eeg=np.asarray(raw[:,idx],float)*scale[idx];axes=np.asarray(raw[:,aidx],float)*scale[aidx]
    rows,num_cues,missing=events(files["_events.tsv"].read_text(),len(raw))
    valid=[];rejected={"missing_or_ambiguous_annotation":missing}
    for t in rows:
        low=t["low"]
        z=kinematic(axes,t)
        if z is None:rejected["onset"]=rejected.get("onset",0)+1;continue
        z["low"]=low
        pre=windows(eeg,axes,z,z["cue"]-125,low,mode,durations)
        future=windows(eeg,axes,z,z["onset"]-GUARD,low,mode,durations)
        if pre is None or future is None:rejected["quiet_or_boundary"]=rejected.get("quiet_or_boundary",0)+1;continue
        z.update(reference=pre,features=future);valid.append(z)
    pairs=[];failed_pairs=0
    for p,q in matching(valid):
        anchor=p["onset"]-p["cue"]-GUARD
        batch=[]
        for y,t in ((1,p),(0,q)):
            end=t["cue"]+anchor;w=windows(eeg,axes,t,end,t["low"],mode,durations)
            if w is None:break
            batch.append(dict(x=w,ref=t["reference"],y=y,target=t["target"],order=t["order"],anchor=anchor,onset=t["onset"]-t["cue"],
                 accelerometer=np.array([np.log1p(np.mean(accel_activity(axes,end-int(duration*FS),end))/t["base"]) for duration in durations])))
        if len(batch)!=2:failed_pairs+=1;continue
        pairs.append(batch)
    result=dict(date=clocks[0],annotated=num_cues,eligible=len(valid),rejected=rejected,rejected_pairs=failed_pairs,
         x=np.asarray([r["features"] for r in valid]).reshape(-1,len(durations),16,9),
         ref=np.asarray([r["reference"] for r in valid]).reshape(-1,len(durations),16,9),
         target=np.asarray([r["target"] for r in valid],int),
         order=np.asarray([r["order"] for r in valid],int),
         latency=np.asarray([r["onset"]-r["cue"] for r in valid],int),
         agreement=np.asarray([r["onset"]-r["marked"] for r in valid],int))
    flat=[r for p in pairs for r in p]
    for k,shape in (("x",(len(durations),16,9)),("ref",(len(durations),16,9)),("accelerometer",(len(durations),))):
        result["pair_"+k]=np.asarray([r[k] for r in flat]).reshape(-1,*shape)
    for k in ("y","target","order","anchor","onset"):result["pair_"+k]=np.asarray([r[k] for r in flat],int)
    return result

def acquire(root,raw_root,manifest,mode="strict",durations=DURATION):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);raw_root=Path(raw_root);raw_root.mkdir(parents=True,exist_ok=True)
    manifest=list(manifest);by={r["path"]:r for r in manifest}
    for person,day,stem in plan(manifest):
        name=Path(stem).name;out=root/(name+".npz");files={};hashes={}
        for suf in ("_eeg.eeg","_eeg.vhdr","_eeg.vmrk","_events.tsv"):
            m=by[stem+suf];f=raw_root/(name+suf)
            if not f.exists():
                if m["bytes_url"]!=f"https://data.nemar.org/{SOURCE}/{stem+suf}":raise ValueError("source URL")
                with urlopen(m["bytes_url"],timeout=120) as r:blob=r.read()
                check_bytes(blob,m);f.write_bytes(blob)
            check_bytes(f.read_bytes(),m);files[suf]=f;hashes[suf]=m["checksum"]
        x=parse_run(files,mode,durations)
        meta={k:x.pop(k) for k in ("date","annotated","eligible","rejected","rejected_pairs")}
        meta.update(person=person,day=day,source=SOURCE,stem=stem,hashes=hashes,quiet_policy=mode,durations=list(durations),pairs=int(len(x["pair_y"])//2))
        np.savez_compressed(out,**x);out.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
        print(person,day,name.rsplit("-",1)[-1],meta["annotated"],meta["eligible"],meta["pairs"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--raw-root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--quiet-policy",choices=("strict","sustained"),default="strict");p.add_argument("--short-cohort",action="store_true");a=p.parse_args()
    acquire(a.root,a.raw_root,json.loads(a.manifest.read_text()),a.quiet_policy,DURATION[:2] if a.short_cohort else DURATION)
