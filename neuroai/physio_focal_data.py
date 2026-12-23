"""Local spatial derivative of physical electrodes; not an exact scalp Laplacian."""
import argparse,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from . import personal_cognition_data as old
from . import physio_evidence_data as fresh
from . import cho_temporal_data as cho
from . import autonomous_rest as verifier

SCHEMA="v44-focal-contrast-two-traces-2s-halfsec"
MONTAGE={
 "shin_a":((("FCC3h","CCP3h"),("FCC5h","CCP5h","Cz")),(("FCC4h","CCP4h"),("FCC6h","CCP6h","Cz"))),
 "cmx":((("C3",),("FC3","C1","CP1")),(("C4",),("FC4","C2","CP2"))),
 "net":((("C3",),("FC3","CP3","Cz")),(("C4",),("FC4","CP4","Cz")))}
MONTAGE["longrest"]=MONTAGE["net"]

def spatial_contrast(x,names,domain):
    x=np.asarray(x,float);names=list(names)
    if x.ndim!=2 or x.shape[0]!=len(names) or len(set(names))!=len(names):raise ValueError("Invalid montage")
    out=[]
    for central,neighbors in MONTAGE[domain]:
        if not set(central+neighbors)<=set(names):raise ValueError("Physical neighbor missing")
        out.append(x[[names.index(k) for k in central]].mean(0)-x[[names.index(k) for k in neighbors]].mean(0))
    return np.stack(out)

def logpower(x,rate,end,ok):
    if x.shape[0]!=2 or rate not in (200,250) or len(ok)!=len(end):raise ValueError("Focal trace")
    width=rate*2;start=np.rint((end-2)*rate).astype(int)
    if np.any(start<0) or np.any(start+width>x.shape[1]) or not np.allclose(start/rate+2,end):raise ValueError("Focal timeline mismatch")
    out=np.full((len(end),8),np.nan)
    for a in np.array_split(np.flatnonzero(ok),max(1,math.ceil(ok.sum()/128))):
        if not len(a):continue
        w=np.stack([x[:,start[i]:start[i]+width] for i in a]);z=np.fft.rfft((w-w.mean(-1,keepdims=True))*np.hanning(width),axis=-1)
        f=np.fft.rfftfreq(width,1/rate);p=[]
        for lo,hi in old.BANDS:p.append(np.maximum((np.abs(z[...,(f>=lo)&(f<hi)])**2).sum(-1)/(width**2),1e-12))
        out[a]=np.log(np.stack(p,axis=1)).reshape(len(a),8)
    return out.astype(np.float32)

def sources(domain):
    return old.sources(domain) if domain in ("shin_a","cmx") else fresh.sources(domain)

def origin(domain,k,rows):
    if domain in ("shin_a","cmx"):return [old.load(domain,*k,rows)]
    return fresh.load(domain,*k,rows)

def path(domain,p,d,r):
    return fresh.ROOT/"focal"/domain/f"{p}_{d}_{r}.npz"

def load(domain,k,rows):
    dest=path(domain,*k);meta=json.loads(dest.with_suffix(".json").read_text())
    if meta!=dict(schema=SCHEMA,source=rows,sha256=cho.hashfile(dest)):raise ValueError("Invalid focal source or checksum")
    rr=origin(domain,k,rows)
    with np.load(dest,allow_pickle=False) as z:
        for i,r in enumerate(rr):
            a=z[str(i)]
            if a.shape!=(len(r["end"]),8) or not np.isfinite(a[r["ok"]]).all():raise ValueError("Focal feature mismatch")
            r["x"]=np.concatenate([r["x"],a],axis=1)
    return rr

def prepare(domain,k,rows):
    dest=path(domain,*k);dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.with_suffix(".json").exists():return load(domain,k,rows)
    prior=origin(domain,k,rows)
    files=[old.fetch(domain,r) if domain in ("shin_a","cmx") else fresh.fetch(domain,r) for r in rows]
    import mne
    names=old.SHIN if domain=="shin_a" else old.CMX if domain=="cmx" else fresh.CHANNELS
    if domain=="longrest":
        raw=mne.io.read_raw_eeglab(files[0],preload=False,verbose="ERROR");picks=fresh.physical_picks(raw.ch_names)
    else:
        reader=mne.io.read_raw_bdf if domain=="shin_a" else mne.io.read_raw_edf
        raw=reader(files[0],include=list(names),preload=False,verbose="ERROR");picks=list(names)
    try:
        rate=int(round(raw.info["sfreq"]))
        if abs(raw.info["sfreq"]-rate)>.05:raise ValueError("Rate discrepancy")
        x=spatial_contrast(raw.get_data(picks=picks)*1e6,names,domain)
        annotations=list(zip(raw.annotations.onset,raw.annotations.description))
    finally:raw.close()
    pieces=[x[:,a:b] for a,b in fresh.rest_segments(annotations,x.shape[1])] if domain=="longrest" else [x]
    data={str(i):logpower(v,rate,r["end"],r["ok"]) for i,(v,r) in enumerate(zip(pieces,prior))}
    tmp=dest.with_suffix(".part.npz");np.savez_compressed(tmp,**data);tmp.replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(dict(schema=SCHEMA,source=rows,sha256=cho.hashfile(dest)))+"\n")
    return load(domain,k,rows)

def acquire(domain):
    spec=sources(domain)
    with ThreadPoolExecutor(4) as ex:
        for i,q in enumerate(as_completed([ex.submit(prepare,domain,k,v) for k,v in spec.items()]),1):
            q.result()
            if i%20==0 or i==len(spec):print(domain,"focal",i,len(spec),flush=True)

def records(domain):
    return [r for k,v in sources(domain).items() for r in load(domain,k,v)]

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("domain",choices=MONTAGE);a=p.parse_args();acquire(a.domain)
