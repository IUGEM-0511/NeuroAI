"""Verified contiguous 3s EEG windows, 0.5s hop; no synthetic trial concatenation."""
import argparse,json,re,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
from math import gcd
from . import cross_day as cd
from . import rhythm_data as rd
from . import cho_temporal_data as cho
from . import autonomous_data as ad
from . import autonomous_rest as srm
SCHEMA="v41-contiguous-3s-halfsec-nine-channel"
URLS={"dortmund":"https://data.nemar.org/on005385/v1.0.0/","proteus":"https://data.nemar.org/nm000290/v1.0.0/"}
URLS.update(dortmund_holdout=URLS["dortmund"],proteus_bh=URLS["proteus"])
SUFFIXES=("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv")
DORTMUND_N=20
def cache(name):return Path(f"data/{name}_v41")
def manifest(name):
    root=cache(name);root.mkdir(parents=True,exist_ok=True);p=root/"manifest.json"
    if not p.exists():
        with urlopen(URLS[name]+"manifest.json",timeout=60) as r:p.write_bytes(r.read())
    return {r["path"]:r for r in json.loads(p.read_text())}
def rows(name):
    if name=="srm":
        return {(str(p),"rest_closed"):rr for p,rr in srm.rows().items()}
    if name=="pan":
        return {(str(p),f"day{d}"):rr[0] for (p,d),rr in ad.rows("pan").items() if d==2}
    m=manifest(name);out={}
    if name in ("dortmund","dortmund_holdout"):
        complete=0
        subjects=sorted({k.split("/")[0] for k in m if re.match(r"sub-\d+/ses-1/eeg/.*_eeg.edf$",k)})
        for sub in subjects:
            prefixes={f"{cond}_{phase}":f"{sub}/ses-1/eeg/{sub}_ses-1_task-Eyes{cond.capitalize()}_acq-{phase}" for cond in ("open","closed") for phase in ("pre","post")}
            if not all(p+s in m for p in prefixes.values() for s in SUFFIXES):continue
            complete+=1
            if name=="dortmund_holdout" and complete<=DORTMUND_N:continue
            for key,p in prefixes.items():out[sub,key]=[m[p+s] for s in SUFFIXES]
            if len(out)==4*(10 if name=="dortmund_holdout" else DORTMUND_N):break
        if len(out)!=4*(10 if name=="dortmund_holdout" else DORTMUND_N):raise ValueError("Incomplete Dortmund cohort")
    elif name in ("proteus","proteus_bh"):
        edf=sorted(k for k in m if k.startswith("sub-") and k.endswith("_eeg.edf"))
        people=sorted({k.split("/")[0] for k in edf})
        for sub in people:
            ses=sorted({k.split("/")[1] for k in edf if k.startswith(sub+"/")})[0]
            pre=[k.removesuffix("_eeg.edf") for k in edf if k.startswith(f"{sub}/{ses}/eeg/")]
            tasks=(("bh","OnlineRawBH"),) if name=="proteus_bh" else (("rest_open","BaselineOE"),("rest_closed","BaselineCE"),("graz","OnlineRawGraz"))
            for kind,task in tasks:
                ps=[p for p in pre if "_task-"+task+"_" in p]
                if not ps:raise ValueError(f"Missing {sub} {kind}")
                for j,p in enumerate(ps if kind in ("graz","bh") else ps[:1]):
                    out[sub,kind+str(j) if kind in ("graz","bh") else kind]=[m[p+s] for s in SUFFIXES]
        if len(people)!=10:raise ValueError("Wrong PROTEUS cohort")
    else:raise ValueError("Unknown cohort")
    if any(r["bytes_url"]!=URLS[name]+r["path"] for rr in out.values() for r in rr):raise ValueError("Bad source URL")
    return out
def raw_path(name,row):
    return (srm.CACHE if name=="srm" else ad.cache("pan") if name=="pan" else cache(name))/"raw"/row["path"]
def fetch(name,row):
    if name in ("srm","pan"):
        p=raw_path(name,row);srm.verify_source(p,row);return p
    return rd.fetch_row(cache(name)/"raw",row)
def general_windows(x,rate):
    """Read only local 1.5s chunks with bounded memory; covariances normalized as v3.9."""
    if rate%2 or x.ndim!=2 or x.shape[0]!=cd.N:raise ValueError("Bad input sampling")
    step=rate//2;width=3*step
    starts=np.arange(0,x.shape[1]-width+1,step)
    if len(starts)<6:raise ValueError("Recording too short")
    cs=[];gs=[];gcdv=gcd(rate,250)
    for batch in np.array_split(starts,max(1,int(np.ceil(len(starts)/128)))):
        a=np.stack([x[:,i:i+width] for i in batch])
        good=np.isfinite(a).all((1,2))&(np.ptp(a,axis=-1).max(1)<=300.)&(np.std(a,axis=-1).min(1)>=.1)
        c=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
        if good.any():c[good]=cd.covariance(resample_poly(a[good],250//gcdv,rate//gcdv,axis=-1))
        cs.append(c);gs.append(good)
    c=np.concatenate(cs);g=np.concatenate(gs)
    return np.stack([c[:-3],c[3:]],axis=1),g[:-3]&g[3:],starts[:-3]/rate+3.
def assign_events(end,events,labels):
    """Only windows fully within one annotated task; transition windows unscored."""
    y=np.full(len(end),-1,int);trial=np.full(len(end),-1,int)
    for i,r in enumerate(events):
        if r["trial_type"] not in labels:continue
        a=float(r["onset"]);b=a+float(r["duration"])
        q=(end-3>=a-1e-7)&(end<=b+1e-7)
        if np.any(trial[q]>=0):raise ValueError("Overlapping labeled tasks")
        y[q]=labels[r["trial_type"]];trial[q]=i
    return y,trial
def paths(name,p,kind):
    a=cache(name)/f"{p}_{kind}";return a.with_suffix(".npz"),a.with_suffix(".json")
def load(name,p,kind,rr):
    a,b=paths(name,p,kind)
    if json.loads(b.read_text())!=dict(schema=SCHEMA,domain=name,person=p,kind=kind,source=rr,sha256=cho.hashfile(a)):raise ValueError("Continuous cache identity")
    with np.load(a,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    n=len(d["end"])
    if d["c"].shape!=(n,2,4,9,9) or d["ok"].shape!=(n,) or d["y"].shape!=(n,) or d["trial"].shape!=(n,) or not np.allclose(np.diff(d["end"]),.5):raise ValueError("Cache shape or time order")
    return dict(d,domain=name,person=p,kind=kind)
def read_edf_microvolts(path,rate,seconds):
    """Strict continuous 16-bit EDF/EDF+C subset, physical units in microvolts.
    No assumption about channel order or EDF annotation channel sample count.
    Reject discontinued recordings, malformed headers and unsupported units.
    """
    with path.open("rb") as r:
        h=r.read(256)
        if len(h)!=256 or h[:8].strip()!=b"0":raise ValueError("Unsupported EDF header")
        off=int(h[184:192]);tag=h[192:236].strip();nr=int(h[236:244]);dur=float(h[244:252]);n=int(h[252:256])
        if nr<=0 or dur<=0 or n<=0 or off!=256*(n+1) or tag not in (b"",b"EDF+C"):raise ValueError("Not continuous EDF")
        z=r.read(256*n)
        if len(z)!=256*n:raise ValueError("Truncated EDF header")
    def field(start,width):
        return [z[start*n+j*width:start*n+(j+1)*width].decode("latin1").strip() for j in range(n)]
    labels=field(0,16);units=field(96,8);pmin=np.array(field(104,8),float);pmax=np.array(field(112,8),float)
    dmin=np.array(field(120,8),float);dmax=np.array(field(128,8),float);ns=np.array(field(216,8),int)
    if (ns<=0).any() or path.stat().st_size!=off+2*nr*int(ns.sum()) or abs(nr*dur-seconds)>1.1:raise ValueError("EDF record size/duration mismatch")
    if any(labels.count(k)!=1 for k in cd.CHANNELS):raise ValueError("Physical EDF channel missing or duplicated")
    d=np.memmap(path,dtype="<i2",mode="r",offset=off,shape=(nr,int(ns.sum())))
    prefix=np.r_[0,np.cumsum(ns)]
    out=[]
    for k in cd.CHANNELS:
        j=labels.index(k);unit=units[j].replace("µ","u").replace("μ","u")
        if unit not in ("uV","mV","V") or abs(ns[j]/dur-rate)>1e-6 or not (pmax[j]>pmin[j] and dmax[j]>dmin[j]):raise ValueError("EDF unit or scale mismatch")
        digital=np.asarray(d[:,prefix[j]:prefix[j+1]],float).ravel()
        if digital.min()<dmin[j] or digital.max()>dmax[j]:raise ValueError("EDF digital range exceeded")
        v=(digital-dmin[j])*((pmax[j]-pmin[j])/(dmax[j]-dmin[j]))+pmin[j]
        out.append(v*{"uV":1.,"mV":1e3,"V":1e6}[unit])
    return np.stack(out)
def prepare(name,p,kind,rr):
    a,b=paths(name,p,kind);a.parent.mkdir(parents=True,exist_ok=True)
    if a.exists() and b.exists():return load(name,p,kind,rr)
    fs=[raw_path(name,r) for r in rr]
    for f,r in zip(fs,rr):srm.verify_source(f,r)
    meta=json.loads(fs[1].read_text());channels={v["name"]:v for v in ad.read_tsv(fs[2])}
    if any(k not in channels or channels[k]["type"]!="EEG" or channels[k].get("status","good")!="good" for k in cd.CHANNELS):raise ValueError("Required physical channels missing/bad")
    rate=int(meta["SamplingFrequency"])
    if rate!=dict(dortmund=1000,dortmund_holdout=1000,proteus=500,proteus_bh=500,srm=1024,pan=250)[name]:raise ValueError("Sampling rate mismatch")
    x=read_edf_microvolts(fs[0],rate,float(meta["RecordingDuration"]))
    c,ok,end=general_windows(x,rate)
    if name=="pan" or kind.startswith(("graz","bh")):
        ev=ad.read_tsv(fs[3])
        labels={"left_hand":1,"right_hand":2} if name=="pan" else {"mi":3,"sub":4,"word":5}
        found=[r for r in ev if r["trial_type"] in labels]
        if set(r["trial_type"] for r in found)!=set(labels) or any(abs(float(r["sample"])/rate-float(r["onset"]))>.005 for r in found):raise ValueError("Task event identity")
        y,trial=assign_events(end,ev,labels)
        if name=="pan":
            cutoff=float(found[19]["onset"])+4.;y[end<=cutoff]=-1;trial[end<=cutoff]=-1
        if not (y>0).any():raise ValueError("Missing task windows")
    else:
        y=np.zeros(len(end),int);trial=np.full(len(end),-1,int)
        if name in ("dortmund","dortmund_holdout") and (meta["TaskName"]!="RestingState" or len(end)<350):raise ValueError("Resting protocol mismatch")
        if name=="proteus" and meta["TaskName"] not in ("BaselineOE","BaselineCE"):raise ValueError("Incorrect baseline")
        if name=="srm" and meta["TaskName"]!="resteyesc":raise ValueError("Incorrect SRM recording")
    t=a.with_suffix(".part.npz");np.savez_compressed(t,c=c,ok=ok,end=end,y=y,trial=trial);t.replace(a)
    b.write_text(json.dumps(dict(schema=SCHEMA,domain=name,person=p,kind=kind,source=rr,sha256=cho.hashfile(a)))+"\n")
    return load(name,p,kind,rr)
def acquire(name,workers=16):
    rr=rows(name);jobs=[r for v in rr.values() for r in v]
    with ThreadPoolExecutor(workers) as ex:
        for i,q in enumerate(as_completed([ex.submit(fetch,name,r) for r in jobs]),1):
            q.result()
            if i%20==0 or i==len(jobs):print(name,"verified",i,"/",len(jobs),flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i,q in enumerate(as_completed([ex.submit(prepare,name,p,k,r) for (p,k),r in rr.items()]),1):
            q.result();print(name,"cache",i,"/",len(rr),flush=True)
def records(name):
    return {(p,k):load(name,p,k,rr) for (p,k),rr in rows(name).items()}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("name",choices=("dortmund","proteus","srm","pan","dortmund_holdout","proteus_bh"));p.add_argument("--workers",type=int,default=16);a=p.parse_args();acquire(a.name,a.workers)
if __name__=="__main__":main()
