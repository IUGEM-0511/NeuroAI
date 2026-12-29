"""Offline MetaRDK behavioral change-of-mind proxies and preprocessed sEEG HGA.

No scalp EEG, no motor veto labels, no physical EMG, no causal online claim.
Use the pinned source manifest, verify bytes, and never unpickle arbitrary globals.
"""
import argparse,csv,hashlib,json,pickle
from dataclasses import dataclass
from pathlib import Path
import numpy as np

SOURCE="NEMAR on006253/v1.0.0"
FIT=(4,2,23)
HELD=(12,13,9)
FS=512

@dataclass(frozen=True)
class Trial:
    trial:int
    start:float
    stim:float
    move:float
    click:float
    end:float
    change:float
    label:int
    direction:int
    intensity:float

def parse(path):
    rows=[];excluded=0;last=-np.inf;seen=set()
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                t=int(r["trial"]);y=int(r["ch_mind"]);d=int(r["stim_dir"])
                a,b,c,e,g,h,j=map(float,(r["trial_onset"],r["stim_onset"],r["mv_onset"],r["r1"],r["trial_offset"],r["rt_chmind"],r["stim_int"]))
                if not np.isfinite([a,b,c,e,g,h,j]).all() or t in seen or a<=last:raise ValueError("identity")
                last=a;seen.add(t)
                if not a<b<=c<e<=g or y not in (0,1) or (y==1 and not c<h<e) or (y==0 and h!=0):raise ValueError("chronology")
                rows.append(Trial(t,a,b,c,e,g,h,y,d,j))
            except (ValueError,KeyError,OverflowError):excluded+=1
    return rows,excluded

def find_behavior(root,p):
    paths=list(Path(root).glob(f"derivatives/**/sub-{p:02d}_beh.csv"))
    if len(paths)!=1:raise ValueError("missing/ambiguous behavior")
    return paths[0]

def verified(path,record):
    path=Path(path)
    if path.stat().st_size!=record["size"]:raise ValueError("file size mismatch")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=record["checksum"]:raise ValueError("checksum mismatch")

def safe_array(buf,dtype,shape,order):
    if type(buf) not in (bytes,bytearray) or not isinstance(dtype,np.dtype) or dtype.kind not in "biufU" or dtype.fields or dtype.hasobject or type(shape) is not tuple or len(shape)>3 or any(type(s) is not int or not 0<=s<=20_000_000 for s in shape) or order not in ("C","F"):
        raise pickle.UnpicklingError("unsupported numpy array")
    import math
    if math.prod(shape)*dtype.itemsize!=len(buf):raise pickle.UnpicklingError("invalid array buffer")
    return np.frombuffer(buf,dtype=dtype).reshape(shape,order=order)

class Restricted(pickle.Unpickler):
    def find_class(self,module,name):
        if module=="numpy" and name=="dtype":return np.dtype
        if module in ("numpy.core.numeric","numpy._core.numeric") and name=="_frombuffer":return safe_array
        raise pickle.UnpicklingError("unapproved global")

def open_hga(path,record):
    verified(path,record)
    with Path(path).open("rb") as f:z=Restricted(f).load()
    if type(z) is not dict or set(z)!={"fsample","ch_names","sampleinfo","time","trial"} or z["fsample"]!=FS:
        raise ValueError("source schema")
    sample=np.asarray(z["sampleinfo"]);n=len(z["trial"])
    if sample.shape!=(n,2) or len(z["time"])!=n or not np.isfinite(sample).all() or not np.equal(sample,np.round(sample)).all() or not np.all(np.diff(sample[:,0])>0):raise ValueError("native sample clock")
    return z

def match_pairs(rows):
    """No reuse; match direction and relative time after initial movement."""
    stable=[r for r in rows if r.label==0];used=set();out=[]
    for r in rows:
        if r.label!=1:continue
        lag=r.change-r.move
        if lag<.9 or r.change-.3>=r.click:continue
        eligible=[q for q in stable if q.trial not in used and q.direction==r.direction and abs((q.move-q.stim)-(r.move-r.stim))<=.75 and q.move+lag<q.click]
        if not eligible:continue
        q=min(eligible,key=lambda q:(abs((q.move-q.stim)-(r.move-r.stim)),abs(q.trial-r.trial),q.trial))
        used.add(q.trial);out.append((r,q,lag))
    return out

def features(z,r,start,end):
    """Return common-dimensional robust all-contact log HGA summaries."""
    s=np.asarray(z["sampleinfo"])
    ii=np.flatnonzero(np.abs(s[:,0]/FS-r.start)<=1/FS)
    if len(ii)!=1:return None
    i=int(ii[0]);time=np.asarray(z["time"][i]).reshape(-1)
    x=np.asarray(z["trial"][i])
    if x.ndim!=2 or x.shape!=(len(z["ch_names"]),len(time)) or len(time)!=s[i,1]-s[i,0]+1 or abs(time[0])>1/FS or np.max(np.abs(time-np.arange(len(time))/FS))>1/FS:return None
    def segment(a,b):
        if a<r.start or b>r.click or a>=b:return None
        lo=int(np.ceil((a-r.start)*FS));hi=int(np.floor((b-r.start)*FS))
        if lo<0 or hi>len(time) or hi-lo<100:return None
        v=x[:,lo:hi]
        if not np.isfinite(v).all() or (v<=0).any():return None
        return np.log(v.astype(float))
    a=segment(start,end);b=segment(r.stim-.4,r.stim-.1)
    if a is None or b is None:return None
    mean=a.mean(1);base=b.mean(1);delta=mean-base;half=a.shape[1]//2;slope=a[:,half:].mean(1)-a[:,:half].mean(1)
    def quant(v):return np.quantile(v,[.1,.25,.5,.75,.9])
    return np.r_[quant(mean),quant(delta),quant(slope),quant(base),quant(a.std(1))]

def clock(r,anchor):
    # Timing nuisance arm only; no future click, choice outcome or label input.
    return [r.trial,r.direction,r.intensity,r.move-r.stim,anchor-r.move,anchor-r.stim]

def build(rows,z):
    px=[];pc=[];py=[];pg=[];sx=[];sc=[];sy=[];sg=[]
    for k,(a,b,lag) in enumerate(match_pairs(rows)):
        ta=a.change;tb=b.move+lag
        fa=features(z,a,ta-.8,ta-.3);fb=features(z,b,tb-.8,tb-.3)
        if fa is None or fb is None:continue
        px.extend([fa,fb]);pc.extend([clock(a,ta),clock(b,tb)]);py.extend([1,0]);pg.extend([k,k])
    for r in rows:
        if not r.label or r.move-.8<r.stim or r.move+.7>=r.change or r.change+.7>=r.click:continue
        windows=[(r.move-.8,r.move-.3),(r.move+.2,r.move+.7),(r.change+.2,r.change+.7)]
        vv=[features(z,r,a,b) for a,b in windows]
        if any(v is None for v in vv):continue
        sx.extend(vv);sc.extend([clock(r,(a+b)/2) for a,b in windows]);sy.extend([0,1,2]);sg.extend([r.trial]*3)
    out={}
    for k,v in dict(px=px,pc=pc,py=py,pg=pg,sx=sx,sc=sc,sy=sy,sg=sg).items():
        out[k]=np.asarray(v,float).reshape(-1,25 if k.endswith("x") else 6) if k.endswith(("x","c")) else np.asarray(v,int)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--meta",type=Path,required=True);p.add_argument("--hga",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--person",type=int,required=True,choices=FIT+HELD);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    person=a.person;manifest=json.loads(a.manifest.read_text());record=next(r for r in manifest if r["path"].endswith(f"sub-{person:02d}_smhga.pickle"))
    behavior=find_behavior(a.meta,person);br=next(r for r in manifest if r["path"].endswith(f"sub-{person:02d}_beh.csv"));verified(behavior,br)
    rows,excluded=parse(behavior);z=open_hga(a.hga,record);data=build(rows,z)
    a.out.mkdir(parents=True,exist_ok=True);f=a.out/f"sub-{person:02d}.npz"
    np.savez_compressed(f,**data);m=dict(source=SOURCE,person=person,valid=len(rows),excluded=excluded,changes=sum(r.label for r in rows),pairs=len(data["py"])//2,triples=len(data["sy"])//3,neural_source_sha256=record["checksum"],behavior_source_sha256=br["checksum"])
    f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n");print(m,flush=True)

if __name__=="__main__":main()
