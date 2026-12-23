"""Pinned independent Pan2023 and PoloHortiguela2025 EDF replay caches."""
import argparse,csv,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
import numpy as np
from . import cross_day as cd
from . import rhythm_data as rd
from . import cho_temporal_data as cho

DATASETS={"pan":("nm000291","Pan2023",14),"polo":("nm000302","PoloHortiguela2025",6)}
SUFFIXES=("_eeg.edf","_eeg.json","_channels.tsv","_events.tsv")
SCHEMA="v40-edf-cov-9ch-2026"
def cache(name):return Path(f"data/{name}_v40")
def rows(name):
    ds,_,n=DATASETS[name];root=cache(name);root.mkdir(parents=True,exist_ok=True)
    url=f"https://data.nemar.org/{ds}/v1.0.0/"
    f=root/"manifest.json"
    if not f.exists():
        with urlopen(url+"manifest.json",timeout=60) as r:f.write_bytes(r.read())
    m={r["path"]:r for r in json.loads(f.read_text())};out={}
    for p in range(1,n+1):
        for d,s in enumerate(("0","1") if name=="pan" else ("0static","1motion"),1):
            sess=f"sub-{p}/ses-{s}/eeg/sub-{p}_ses-{s}_task-imagery_run-"
            rr=[]
            for run in range(1 if name=="pan" else 11):
                block=[m[sess+str(run)+q] for q in SUFFIXES]
                if any(r["bytes_url"]!=url+r["path"] for r in block):raise ValueError("Wrong source URL")
                rr.append(block)
            out[p,d]=rr
    return out
def read_tsv(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f,delimiter="\t"))
def cov(x,starts):
    a=np.stack([x[:,i:i+375] for i in starts])
    if a.shape[1:]!=(cd.N,375):raise ValueError("Incomplete window")
    good=np.isfinite(a).all((1,2))&(np.ptp(a,axis=-1).max(1)<=300)&(np.std(a,axis=-1).min(1)>=.1)
    c=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
    if good.any():c[good]=cd.covariance(a[good])
    return c,good
def extract_block(name,rr):
    import mne
    fs=[cache(name)/"raw"/r["path"] for r in rr]
    for f,r in zip(fs,rr):cho.verify(f,r)
    meta=json.loads(fs[1].read_text());channels={v["name"]:v for v in read_tsv(fs[2])}
    if meta["SamplingFrequency"]!=250 or any(k not in channels or channels[k]["status"]!="good" or channels[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Bad device identity")
    raw=mne.io.read_raw_edf(fs[0],include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=250 or abs(raw.n_times/250-meta["RecordingDuration"])>1.1:raise ValueError("Bad EEG timing")
        x=raw.get_data(picks=list(cd.CHANNELS))*1e6
    finally:raw.close()
    label={"left_hand":1,"right_hand":2} if name=="pan" else {"rest":0,"motor_imagery":3}
    expected={"left_hand":2,"right_hand":3} if name=="pan" else {"rest":2,"motor_imagery":1}
    e=[]
    for r in read_tsv(fs[3]):
        k=r["trial_type"]
        if name=="pan" and k=="EDGE boundary":continue
        if k not in label or int(r["value"])!=expected[k] or abs(float(r["duration"])-4)>.01:raise ValueError("Bad event protocol")
        s=int(r["sample"])
        if abs(s/250-float(r["onset"]))>.005 or s+875>x.shape[1]:raise ValueError("Bad event time")
        e.append((s,label[k]))
    if not e or any(a[0]+875>b[0] for a,b in zip(e,e[1:])):raise ValueError("Overlapping event windows")
    c,g=cov(x,[s+j for s,_ in e for j in (125,500)])
    return c.reshape(len(e),2,*c.shape[1:]),g.reshape(len(e),2).all(1),np.array([k for _,k in e]),x
def paths(name,p,d):
    b=cache(name)/f"sub-{p:02d}-session-{d}"
    return b.with_suffix(".npz"),b.with_suffix(".json")
def load(name,p,d,rr):
    a,b=paths(name,p,d)
    if json.loads(b.read_text())!=dict(schema=SCHEMA,person=p,session=d,source=rr,sha256=cho.hashfile(a)):raise ValueError("Cache mismatch")
    with np.load(a,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    if r["c"].shape!=(len(r["y"]),2,len(cd.BANDS),cd.N,cd.N) or r["trial"].shape!=r["y"].shape or r["ok"].shape!=r["y"].shape:raise ValueError("Shape mismatch")
    return dict(r,p=p,day=d,domain=DATASETS[name][1],ref_ok=bool(r["ref_ok"]))
def build(name,p,d,rr):
    a,b=paths(name,p,d)
    if a.exists() and b.exists():load(name,p,d,rr);return
    cs=[];gs=[];ys=[]
    for i,block in enumerate(rr):
        c,g,y,x=extract_block(name,block)
        if name=="pan":
            if len(y)!=120 or not all((y==k).sum()==60 for k in (1,2)):raise ValueError("Pan trial counts")
            prefix=c[:20][g[:20]].reshape(-1,*c.shape[2:])
            c,g,y=c[20:],g[20:],y[20:]
        elif i==0:
            pre,ok=cov(x,range(0,60*250,375));prefix=pre[ok]
            continue # Whole earlier run excluded from fit and test.
        cs.append(c);gs.append(g);ys.append(y)
    c=np.concatenate(cs);g=np.concatenate(gs);y=np.concatenate(ys)
    ref_ok=len(prefix)>=30
    ref=cd.reference(prefix) if ref_ok else np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    t=a.with_suffix(".part.npz");np.savez_compressed(t,c=c,ok=g,y=y,trial=np.arange(len(y)),ref=ref,ref_ok=ref_ok,prefix_good=len(prefix));t.replace(a)
    b.write_text(json.dumps(dict(schema=SCHEMA,person=p,session=d,source=rr,sha256=cho.hashfile(a)))+"\n");load(name,p,d,rr)
def acquire(name,workers):
    rr=rows(name);root=cache(name)/"raw";jobs=[r for v in rr.values() for block in v for r in block]
    with ThreadPoolExecutor(workers) as ex:
        for i,q in enumerate(as_completed([ex.submit(rd.fetch_row,root,r) for r in jobs]),1):
            q.result()
            if i%30==0 or i==len(jobs):print(name,"verified files",i,"/",len(jobs),flush=True)
    for (p,d),r in rr.items():
        build(name,p,d,r);print(name,"cache",p,d,flush=True)
def pairs(name):
    rr=rows(name)
    return [(load(name,p,1,rr[p,1]),load(name,p,2,rr[p,2])) for p in range(1,DATASETS[name][2]+1)]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("name",choices=DATASETS);p.add_argument("--workers",type=int,default=16);a=p.parse_args();acquire(a.name,a.workers)
if __name__=="__main__":main()
