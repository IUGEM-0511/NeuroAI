"""Verified v4.2 independent cognitive audit data, three real central channels.

Training must never consume this cache. Independent cohorts are pinned at
source releases. Speech trials are epoched/preprocessed; never concatenate
them for persistence. MOM attention exposure is a no-annotated-response proxy.
"""
import argparse,csv,json,hashlib,math,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
from . import cognitive_intent as ci
from . import autonomous_rest as sr
from . import cho_temporal_data as cho
ROOT=Path("data/cognitive_v42")
RELEASES={"arithmetic":"nm000109/v1.0.0","attention":"on006768/v1.0.0","speech":"nm000257/v1.0.3","leeuwis":"nm000327/v1.0.0"}
COUNTS={"arithmetic":36,"attention":10,"speech":6,"leeuwis":12}
FOLLOWUP={"attention_followup":("attention",10,10),"leeuwis_followup":("leeuwis",12,12),"dortmund_followup":("dortmund",30,10)}
SCHEMA="v42-three-central-causal-v1"
def read_tsv(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f,delimiter="\t"))
def sources(name):
    root=ROOT;root.mkdir(parents=True,exist_ok=True)
    base,skip,n=FOLLOWUP[name] if name in FOLLOWUP else (name,0,COUNTS[name])
    p=root/(base+".json");url="https://data.nemar.org/"+("on005385/v1.0.0" if base=="dortmund" else RELEASES[base])+"/"
    if not p.exists():
        with urlopen(url+"manifest.json",timeout=60) as r:p.write_bytes(r.read())
    m={r["path"]:r for r in json.loads(p.read_text())}
    edf=[p for p in m if p.endswith("_eeg.edf") and (base!="dortmund" or "/ses-1/eeg/" in p and "_acq-post_" in p)]
    people=sorted({p.split("/")[0] for p in edf},key=lambda x:int(x[4:]))[skip:skip+n]
    if len(people)!=n:raise ValueError("Wrong cohort count")
    out={}
    for person in people:
        files=sorted(p for p in edf if p.startswith(person+"/"))
        if base=="attention":files=[p for p in files if "_run-01_" in p]
        if base=="leeuwis":files=[p for p in files if any("_acq-"+k+"_" in p for k in ("calib","feedback1","feedback2"))]
        expected=2 if base in ("arithmetic","dortmund") else 3 if base=="leeuwis" else 1
        if len(files)!=expected:raise ValueError("Wrong recording count")
        for f in files:
            prefix=f[:-8];r=[m[f]]+[m[prefix+s] for s in ("_eeg.json","_channels.tsv","_events.tsv","_events.json") if prefix+s in m]
            if base=="attention":r += [m[k] for k in ("task-MOM_eeg.json","task-MOM_events.json")]
            if any(x["bytes_url"]!=url+x["path"] for x in r):raise ValueError("Source URL mismatch")
            out[(person,Path(prefix).name)]=r
    return out
def fetch(name,r):
    dest=ROOT/name/r["path"];dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():sr.verify_source(dest,r);return dest
    part=dest.with_suffix(dest.suffix+".part")
    with urlopen(r["bytes_url"],timeout=120) as resp,part.open("wb") as out:shutil.copyfileobj(resp,out,1024*1024)
    sr.verify_source(part,r);part.replace(dest);return dest
def edf(path,channels=ci.CHANNELS):
    """Read exact 16-bit physical EDF common channels; reject discontinuous EDF."""
    with path.open("rb") as r:
        h=r.read(256)
        if len(h)!=256 or h[:8].strip()!=b"0":raise ValueError("Unsupported EDF")
        off=int(h[184:192]);tag=h[192:236].strip();nr=int(h[236:244]);dur=float(h[244:252]);n=int(h[252:256]);z=r.read(n*256)
    if tag not in (b"",b"EDF+C") or nr<=0 or dur<=0 or off!=256*(n+1) or len(z)!=n*256:raise ValueError("Bad EDF")
    def field(start,width):return [z[(start*n+j*width):(start*n+(j+1)*width)].decode("latin1").strip() for j in range(n)]
    labels=field(0,16);units=field(96,8);mn=np.array(field(104,8),float);mx=np.array(field(112,8),float)
    dm=np.array(field(120,8),float);dx=np.array(field(128,8),float);ns=np.array(field(216,8),int)
    if path.stat().st_size!=off+2*nr*int(ns.sum()) or any(labels.count(k)!=1 for k in channels):raise ValueError("EDF size/channel mismatch")
    rate=ns[labels.index(channels[0])]/dur
    if rate!=int(rate) or rate%2:raise ValueError("Invalid rate")
    a=np.memmap(path,dtype="<i2",mode="r",offset=off,shape=(nr,int(ns.sum())));ix=np.r_[0,np.cumsum(ns)]
    out=[]
    for k in channels:
        j=labels.index(k);unit=units[j].replace("µ","u").replace("μ","u")
        if ns[j]/dur!=rate or not mx[j]>mn[j] or not dx[j]>dm[j] or unit not in ("uV","mV","V"):raise ValueError("EDF scale/rate")
        v=np.array(a[:,ix[j]:ix[j+1]],float).ravel()
        if v.min()<dm[j] or v.max()>dx[j]:raise ValueError("EDF digital limit")
        out.append(((v-dm[j])*(mx[j]-mn[j])/(dx[j]-dm[j])+mn[j])*{"uV":1,"mV":1e3,"V":1e6}[unit])
    return np.stack(out),int(rate)
def chunks(x,starts,rate):
    width=int(rate*1.5);g=math.gcd(rate,250);cs=[];good=[]
    if np.any(starts<0) or np.any(starts+width>x.shape[1]):raise ValueError("Window out of recording")
    for batch in np.array_split(starts,max(1,math.ceil(len(starts)/128))):
        a=np.stack([x[:,i:i+width] for i in batch]) if len(batch) else np.empty((0,3,width))
        ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=-1).max(1)<=300)&(np.std(a,axis=-1).min(1)>=.1)
        c=np.full((len(a),4,3,3),np.nan)
        if ok.any():c[ok]=ci.cov(resample_poly(a[ok],250//g,rate//g,axis=-1))
        cs.append(c);good.append(ok)
    return np.concatenate(cs),np.concatenate(good)
def timeline(x,rate):
    step=rate//2;starts=np.arange(0,x.shape[1]-3*step+1,step)
    if len(starts)<6:raise ValueError("Short recording")
    c,ok=chunks(x,starts,rate)
    return np.stack([c[:-3],c[3:]],1),ok[:-3]&ok[3:],starts[:-3]/rate+3
def event_labels(end,events,mapping,width):
    y=np.full(len(end),-1,int);trial=np.full(len(end),-1,int);on=np.full(len(end),np.nan)
    for j,e in enumerate(events):
        if e["trial_type"] not in mapping:continue
        a=float(e["onset"]);b=a+float(e["duration"])
        if not b>a:raise ValueError("Invalid task duration")
        q=(end-width>=a-1e-6)&(end<=b+1e-6)
        if (trial[q]>=0).any():raise ValueError("Task intervals overlap")
        y[q]=mapping[e["trial_type"]];trial[q]=j;on[q]=a
    return y,trial,on
def attention_mask(end,events):
    # Only during the active monitoring task. Exclude target intervals, all
    # annotated overt responses (hit/false alarm/late etc), with 1 s margin.
    if not events or any("response_time" not in e for e in events):raise ValueError("Attention events incomplete")
    a=min(float(e["onset"]) for e in events);b=max(float(e["onset"])+float(e["duration"]) for e in events)
    q=(end-3>=a)&(end<=b)
    for e in events:
        if e["trial_type"]=="target" or e["response_time"] not in ("n/a","","NaN"):
            s=float(e["onset"]);t=s+float(e["duration"])
            q &= (end<=s-1)|(end-3>=t+1)
    return q
def cache_path(name,p,k):return ROOT/"features"/name/(k+".npz")
def load(name,p,k,rr):
    dest=cache_path(name,p,k);meta=json.loads(dest.with_suffix(".json").read_text())
    if meta!=dict(schema=SCHEMA,person=p,kind=k,source=rr,sha256=cho.hashfile(dest)):raise ValueError("Cache mismatch")
    with np.load(dest,allow_pickle=False) as z:a={q:z[q] for q in z.files}
    n=len(a["ok"])
    if a["ok"].shape!=(n,) or a["end"].shape!=(n,) or not np.isfinite(a["end"]).all() or np.any(np.diff(a["end"])<=0):raise ValueError("Cache timeline")
    if name=="speech":
        if a["short"].shape!=(n,4,3,3) or not np.isfinite(a["short"][a["ok"]]).all():raise ValueError("Short cache")
    else:
        if a["c"].shape!=(n,2,4,3,3) or not np.allclose(np.diff(a["end"]),.5) or not np.isfinite(a["c"][a["ok"]]).all():raise ValueError("Continuous cache")
        if "trial" in a and any(a[k].shape!=(n,) for k in ("y","yl","trial","on")):raise ValueError("Trial cache")
        if "mask" in a and a["mask"].shape!=(n,):raise ValueError("Mask cache")
    return dict(a,person=p,kind=k,domain=name)
def prepare(name,p,k,rr):
    base=FOLLOWUP[name][0] if name in FOLLOWUP else name
    dest=cache_path(name,p,k);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.with_suffix(".json").exists():return load(name,p,k,rr)
    fs={r["path"]:fetch(name,r) for r in rr}
    src=fs[rr[0]["path"]];x,rate=edf(src)
    metas=[json.loads(f.read_text()) for key,f in fs.items() if key.endswith("_eeg.json")]
    if len(metas)!=1 or float(metas[0]["SamplingFrequency"])!=rate:raise ValueError("Metadata rate mismatch")
    for key,f in fs.items():
        if key.endswith("_channels.tsv"):
            d={r["name"]:r for r in read_tsv(f)}
            if any(ch not in d or d[ch]["type"]!="EEG" or d[ch].get("status","good")!="good" for ch in ci.CHANNELS):raise ValueError("Bad EEG channel")
    events=[read_tsv(f) for key,f in fs.items() if key.endswith("_events.tsv")]
    ev=events[0] if events else []
    if base=="speech":
        if set(e["trial_type"] for e in ev)!={"out","in","up"}:raise ValueError("Speech label mismatch")
        # Exactly annotated 1.5 s trials, no history or continuous rate claim.
        starts=np.array([int(e["sample"]) for e in ev])
        if not np.allclose(starts/rate,[float(e["onset"]) for e in ev]) or not all(float(e["duration"])==1.5 for e in ev):raise ValueError("Speech timing")
        c,ok=chunks(x,starts,rate);a=dict(short=c,ok=ok,end=starts/rate+1.5)
    else:
        c,ok,end=timeline(x,rate)
        if base=="leeuwis":
            if set(e["trial_type"] for e in ev)!={"left_hand","right_hand","EDGE boundary"}:raise ValueError("Motor label mismatch")
            y,trial,on=event_labels(end,ev,{"left_hand":1,"right_hand":2},1.5)
            yl,_,_=event_labels(end,ev,{"left_hand":1,"right_hand":2},3.)
            # Imported epoched boundary: suppress any frame spanning it.
            for e in ev:
                if e["trial_type"]=="EDGE boundary":
                    b=float(e["onset"]);ok &= ~((end-3<b)&(end>b))
            a=dict(c=c,ok=ok,end=end,y=y,trial=trial,on=on,yl=yl)
        else:
            mask=attention_mask(end,ev) if base=="attention" else np.ones(len(end),bool)
            if base=="dortmund":mask &= end<=180+1e-7
            a=dict(c=c,ok=ok,end=end,mask=mask)
    t=dest.with_suffix(".part.npz");np.savez_compressed(t,**a);t.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(schema=SCHEMA,person=p,kind=k,source=rr,sha256=cho.hashfile(dest)))+"\n")
    return load(name,p,k,rr)
def acquire(name):
    rs=sources(name)
    with ThreadPoolExecutor(8) as ex:
        for j,q in enumerate(as_completed([ex.submit(prepare,name,p,k,rr) for (p,k),rr in rs.items()]),1):
            q.result()
            if j%5==0 or j==len(rs):print(name,j,len(rs),flush=True)
def records(name):return [load(name,p,k,rs) for (p,k),rs in sources(name).items()]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("name",choices=(*RELEASES,*FOLLOWUP));a=p.parse_args();acquire(a.name)
if __name__=="__main__":main()
