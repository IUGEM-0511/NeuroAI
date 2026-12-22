"""Acquire previously unscored OpenBMI session 2 online imagery test runs.
Separate acquisition/cache identity from the offline run-1 benchmark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import partial
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import numpy as np
from . import openbmi_benchmark as ob
from . import openbmi_scale_data as old

AUDIT=tuple(range(13,25))
TEST=tuple(range(49,55))
PEOPLE=AUDIT+TEST
CACHE=Path("data/openbmi_v31_online")
MANIFEST=CACHE/"online_manifest.json"
SCHEMA="online-run4-v1"

def prefix(p,d,people=PEOPLE):
    if d!=2 or p not in people:raise ValueError("Outside fixed online cohort")
    return f"sub-{p}/ses-{d}/eeg/sub-{p}_ses-{d}_task-imagery_acq-test_run-4"

def dest(root,p,d,suffix,people=PEOPLE):
    return root/f"sub-{p}"/f"ses-{d}"/(prefix(p,d,people).split("/")[-1]+suffix)

def paths(cache,p):
    a=cache/f"sub-{p:02d}-ses2-online4"
    return a.with_suffix(".npz"),a.with_suffix(".json")

def load(cache,p,expected=None,people=PEOPLE):
    file,meta=paths(cache,p)
    if not file.exists() or not meta.exists():raise FileNotFoundError(file)
    m=json.loads(meta.read_text())
    if m["schema"]!=SCHEMA or m["sha256"]!=ob.sha(file):raise ValueError("Online cache checksum/schema mismatch")
    rows=m["manifest"]
    if [(r["subject"],r["day"],r["url"]) for r in rows]!=[(p,2,ob.URL+prefix(p,2,people)+s) for s in ob.SUFFIXES]:raise ValueError("Online source identity mismatch")
    old.verify(rows,expected or {})
    with np.load(file,allow_pickle=False) as a:z={k:a[k] for k in a.files}
    for k in ("p","day","prefix_good","n_samples"):z[k]=int(z[k])
    z["ref_ok"]=bool(z["ref_ok"])
    if z["p"]!=p or z["day"]!=2:raise ValueError("Wrong online cache identity")
    return z,rows

def fetch(cache,p,expected,people=PEOPLE):
    file,meta=paths(cache,p)
    if file.exists() and meta.exists():return load(cache,p,expected,people)[1]
    root=cache/"temporary_raw"
    rows=[]
    for suffix in ob.SUFFIXES:
        u=ob.URL+prefix(p,2,people)+suffix;f=dest(root,p,2,suffix,people)
        f.parent.mkdir(parents=True,exist_ok=True)
        if not f.exists():
            for attempt in range(3):
                try:
                    tmp=f.with_suffix(f.suffix+".part")
                    with urlopen(u,timeout=120) as r,tmp.open("wb") as stream:
                        size=r.headers.get("Content-Length");shutil.copyfileobj(r,stream,1024*1024)
                    if size and tmp.stat().st_size!=int(size):raise IOError("Incomplete source file")
                    if suffix.endswith(".bdf") and tmp.stat().st_size<100_000_000:raise IOError("Invalid raw file")
                    tmp.replace(f);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2)
        rows.append(dict(subject=p,day=2,url=u,bytes=f.stat().st_size,sha256=ob.sha(f)))
    old.verify(rows,expected)
    z=old.extract(root,p,2,resolve=partial(dest,people=people))
    tmp=file.with_suffix(".part.npz");np.savez_compressed(tmp,**z);tmp.replace(file)
    tmp=meta.with_suffix(".part.json");tmp.write_text(json.dumps(dict(schema=SCHEMA,sha256=ob.sha(file),manifest=rows)));tmp.replace(meta)
    load(cache,p,expected,people)
    for s in ob.SUFFIXES:dest(root,p,2,s,people).unlink()
    return rows

def acquire(cache,workers=12,people=PEOPLE):
    cache.mkdir(parents=True,exist_ok=True);expected=old.digest_rows(cache/"online_manifest.json");fail=[];n=0
    with ThreadPoolExecutor(workers) as pool:
        jobs={pool.submit(fetch,cache,p,expected,people):p for p in people}
        for f in as_completed(jobs):
            p=jobs[f]
            try:
                r=f.result();n+=1;print(f"OK online {p} {n}/{len(people)} {sum(x['bytes'] for x in r)/1e6:.1f} MB",flush=True)
            except Exception as e:fail.append((p,str(e)));print("FAIL",p,type(e).__name__,str(e),flush=True)
    if fail:raise RuntimeError(str(fail))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=12);a=p.parse_args();acquire(a.cache,a.workers)
if __name__=="__main__":main()
