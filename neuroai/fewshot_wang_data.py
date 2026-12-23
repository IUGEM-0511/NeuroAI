"""Verified Wang2025 covariance replay cache for cross-date few-shot research."""
import argparse,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from . import cross_day as cd
from . import cho_temporal_data as cho
from . import rhythm_data as rd
from . import rhythm_features as rf
from . import physio_transfer as pt

CACHE=Path("data/wang_v39_cov")
SCHEMA="wang-v39-9ch-4band-cov-v1"
EARLY=20
def rows():
    return [v for v in rf.records(rd.manifest(rd.CACHE)) if v[0]=="Wang2025"]
def paths(cache,p,run):
    f=cache/f"wang-{p:02d}-{run}"
    return f.with_suffix(".npz"),f.with_suffix(".json")
def extract(root,p,run):
    b=loadmat(root/f"sourcedata/sub-{p:02d}/{run}.mat")
    x=b["EEG_data"];y=b["labels"].ravel();n=240 if run=="s1_calibration" else 160
    if x.shape!=(62,1280,n) or y.shape!=(n,) or set(y)!=set(rf.WANG_LABEL) or not all((y==k).sum()==n//4 for k in rf.WANG_LABEL):raise ValueError("Unexpected Wang file")
    x=x[[rf.WANG_CHANNELS.index(k) for k in cd.CHANNELS]].transpose(2,0,1)
    a=np.stack([x[:,:,384:768],x[:,:,768:1152]],axis=1).reshape(-1,cd.N,384)
    q=rf.observed(a);c=np.full((len(a),len(cd.BANDS),cd.N,cd.N),np.nan)
    if q.any():c[q]=cd.covariance(resample_poly(a[q],125,128,axis=-1))
    c=c.reshape(n,2,*c.shape[1:]);ok=q.reshape(n,2).all(1)
    early=np.arange(n)<EARLY;pre=c[early&ok].reshape(-1,len(cd.BANDS),cd.N,cd.N)
    ref_ok=len(pre)>=30
    ref=cd.reference(pre) if ref_ok else np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N)).copy()
    return dict(c=c,ok=ok,trial=np.arange(n),y=np.asarray([rf.WANG_LABEL[int(v)] for v in y]),ref=ref,ref_ok=ref_ok,prefix_good=len(pre),p=p)
def load(cache,p,run,rs):
    a,b=paths(cache,p,run)
    if json.loads(b.read_text())!=dict(schema=SCHEMA,person=p,run=run,sha256=cho.hashfile(a),source=rs):raise ValueError("Wrong Wang cache identity")
    with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    n=240 if run=="s1_calibration" else 160
    if int(z["p"])!=p or z["c"].shape!=(n,2,len(cd.BANDS),cd.N,cd.N) or z["y"].shape!=(n,):raise ValueError("Wrong Wang record")
    return dict(z,p=p,run=run,domain="Wang2025",day=1 if run=="s1_calibration" else 2,ref_ok=bool(z["ref_ok"]))
def prepare(cache,p,run,rs):
    a,b=paths(cache,p,run)
    if a.exists() and b.exists():load(cache,p,run,rs);return
    root=rd.CACHE/"raw"/"Wang2025"
    for row in rs:
        f=root/row["path"]
        if not f.exists():rd.fetch_row(root,row)
        cho.verify(f,row)
    z=extract(root,p,run)
    # Match existing verified fine-spectrum labels and quality, including tongue.
    old=rf.load(rd.CACHE,"Wang2025",p,run,rs)
    for k in ("y","trial"):
        if not np.array_equal(z[k],old[k]):raise ValueError("Spectrum/covariance identity mismatch")
    if not np.array_equal(z["ok"],old["physical"]):raise ValueError("Quality mismatch")
    t=a.with_suffix(".part.npz");np.savez_compressed(t,**z);t.replace(a)
    b.write_text(json.dumps(dict(schema=SCHEMA,person=p,run=run,sha256=cho.hashfile(a),source=rs))+"\n")
    load(cache,p,run,rs)
def run(cache=CACHE,workers=5):
    cache.mkdir(parents=True,exist_ok=True)
    rr=rows()
    with ThreadPoolExecutor(workers) as e:
        fs=[e.submit(prepare,cache,p,r,rs) for _,p,r,rs in rr]
        for n,f in enumerate(as_completed(fs),1):f.result();print("WANG COV",n,"/",len(rr),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=5);a=p.parse_args();run(a.cache,a.workers)
if __name__=="__main__":main()
