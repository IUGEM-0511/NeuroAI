"""Independent rest-only negative control; no target labels or personal fitting.

Ten lexicographically first t1 EDFs from pinned SRM NEMAR release. First
60 seconds are unlabeled reference; remaining 180s are 60 disjoint 3s units.
"""
import argparse,json,hashlib,shutil,time
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import resample_poly
from . import autonomous_data as ad
from . import cross_day as cd
from . import rhythm_data as rd
from . import cho_temporal_data as cho
from . import fewshot_benchmark as v39
from . import fewshot_personal as f
from . import transfer_risk as risk
CACHE=Path("data/srm_v40")
URL="https://data.nemar.org/on003775/v1.0.0/"
SCHEMA="SRM-9ch-cov-v40"
def rows():
    CACHE.mkdir(parents=True,exist_ok=True);p=CACHE/"manifest.json"
    if not p.exists():
        with urlopen(URL+"manifest.json",timeout=60) as r:p.write_bytes(r.read())
    m={r["path"]:r for r in json.loads(p.read_text())}
    prefixes=sorted(k.rsplit("_eeg.",1)[0] for k in m if k.startswith("sub-") and "/ses-t1/" in k and k.endswith("_eeg.edf"))[:10]
    out={int(k.split("/")[0].split("-")[1]):[m[k+s] for s in ("_eeg.edf","_eeg.json","_channels.tsv")] for k in prefixes}
    if len(out)!=10 or any(r["bytes_url"]!=URL+r["path"] for b in out.values() for r in b):raise ValueError("Bad SRM manifest")
    return out
def verify_source(path,row):
    # Imported OpenNeuro EDFs use an upstream MD5 digest; metadata uses git.
    if row["checksum_algorithm"]!="md5":
        cho.verify(path,row);return
    if path.stat().st_size!=row["size"]:raise ValueError("SRM source size")
    h=hashlib.md5(usedforsecurity=False)
    with path.open("rb") as r:
        for b in iter(lambda:r.read(1024*1024),b""):h.update(b)
    if h.hexdigest()!=row["checksum"]:raise ValueError("SRM source checksum")
def fetch_source(row):
    dest=CACHE/"raw"/row["path"];dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():verify_source(dest,row);return dest
    # Reuse prior complete temporary download only after checking the pinned digest.
    tmp=dest.with_suffix(dest.suffix+".part")
    if tmp.exists():
        try:verify_source(tmp,row);tmp.replace(dest);return dest
        except ValueError:pass
    for i in range(4):
        try:
            with urlopen(row["bytes_url"],timeout=120) as r,tmp.open("wb") as w:shutil.copyfileobj(r,w,1024*1024)
            verify_source(tmp,row);tmp.replace(dest);return dest
        except Exception:
            if i==3:raise
            time.sleep(i+1)
def paths(p):
    a=CACHE/f"sub-{p:03d}-t1";return a.with_suffix(".npz"),a.with_suffix(".json")
def cov(x):
    if x.shape!=(cd.N,240*1024):raise ValueError("Unexpected SRM shape")
    a=x.reshape(cd.N,160,1536).transpose(1,0,2)
    ok=np.isfinite(a).all((1,2))&(np.ptp(a,axis=-1).max(1)<=300)&(np.std(a,axis=-1).min(1)>=.1)
    c=np.full((160,len(cd.BANDS),cd.N,cd.N),np.nan)
    if ok.any():c[ok]=cd.covariance(resample_poly(a[ok],125,512,axis=-1))
    return c,ok
def load(p,rr):
    a,b=paths(p)
    if json.loads(b.read_text())!=dict(schema=SCHEMA,person=p,source=rr,sha256=cho.hashfile(a)):raise ValueError("SRM cache identity")
    with np.load(a,allow_pickle=False) as z:r={k:z[k] for k in z.files}
    if r["c"].shape!=(60,2,len(cd.BANDS),cd.N,cd.N) or r["ok"].shape!=(60,):raise ValueError("SRM cache shape")
    return dict(r,y=np.zeros(60,int),trial=np.arange(60),p=p,day=1,domain="SRM-resteyesc",ref_ok=bool(r["ref_ok"]))
def prepare(p,rr):
    import mne
    a,b=paths(p)
    if a.exists() and b.exists():return load(p,rr)
    fs=[fetch_source(r) for r in rr]
    meta=json.loads(fs[1].read_text());channels={r["name"]:r for r in ad.read_tsv(fs[2])}
    if meta["TaskName"]!="resteyesc" or meta["SamplingFrequency"]!=1024 or meta["RecordingDuration"]!=240 or any(k not in channels or channels[k]["type"]!="EEG" for k in cd.CHANNELS):raise ValueError("Unexpected SRM protocol")
    raw=mne.io.read_raw_edf(fs[0],include=list(cd.CHANNELS),preload=False,verbose="ERROR")
    try:
        if raw.info["sfreq"]!=1024:raise ValueError("SRM rate")
        c,ok=cov(raw.get_data(picks=list(cd.CHANNELS))*1e6)
    finally:raw.close()
    pre=c[:40][ok[:40]];ref_ok=len(pre)>=30
    ref=cd.reference(pre) if ref_ok else np.broadcast_to(np.eye(cd.N),(4,9,9)).copy()
    t=a.with_suffix(".part.npz");np.savez_compressed(t,c=c[40:].reshape(60,2,4,9,9),ok=ok[40:].reshape(60,2).all(1),ref=ref,ref_ok=ref_ok,prefix_good=len(pre));t.replace(a)
    b.write_text(json.dumps(dict(schema=SCHEMA,person=p,source=rr,sha256=cho.hashfile(a)))+"\n")
    return load(p,rr)
def run(report):
    rr=rows()
    with ThreadPoolExecutor(6) as ex:z=list(ex.map(lambda v:prepare(*v),rr.items()))
    source=f.Shared(v39.sources());out=[]
    for a in z:
        s=source.score(a);ok=f.usable(a);p=v39.baseline(s,ok)
        out.append(dict(person=a["p"],segments=len(p),quality_rejected=int((~ok).sum()),left=int((p==1).sum()),right=int((p==2).sum())))
    n=len(out);bad=sum(x["left"]+x["right"]>0 for x in out)
    result=dict(protocol="No target labels or personal fit. First 60s unlabeled reference; 180s evaluated as 60 non-overlapping 3s segments/person. Closed eyes only.",
        cohort="SRM on003775 v1.0.0 t1 first ten sorted IDs",people=n,total=sum(x["segments"] for x in out),quality_rejected=sum(x["quality_rejected"] for x in out),
        false_left=sum(x["left"] for x in out),false_right=sum(x["right"] for x in out),people_with_false=bad,upper95_people_any_false=risk.upper_binomial(bad,n),participants=out)
    report.mkdir(parents=True,exist_ok=True);(report/"rest_only.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True);return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=Path("reports/v4.0.0"));a=p.parse_args();run(a.report)
if __name__=="__main__":main()
