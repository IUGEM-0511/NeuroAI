"""Pinned raw EEG retrieval for v3.8 fine-spectrum experiments.

Source cohorts: Cho and Weibo, IDs 1–10. Completely separate Wang2025
all 15 subjects, day 1 calibration and day 2 feedback. Cache private.
"""
import argparse,json,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen
import numpy as np
from . import cho_temporal_data as cho
from . import weibo_split_data as weibo

CACHE=Path("data/rhythm_v38_cache")
WANG_URL="https://data.nemar.org/nm000325/v1.0.1/"
SOURCE_PEOPLE=tuple(range(1,11))
WANG_PEOPLE=tuple(range(1,16))
WANG_RUNS=("s1_calibration","s2_feedback")
SCHEMA="v38-rhythm-1hz-v1"

def manifest(cache):
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/"pinned_manifest.json"
    selected={}
    for d,src in (("Cho2017",cho),("Weibo2014",weibo)):
        rows=src.manifest(src.CACHE)
        selected[d]=[rows[src.prefix(p)+s] for p in SOURCE_PEOPLE for s in src.SUFFIXES]
    expected={f"sourcedata/sub-{p:02d}/{run}.mat" for p in WANG_PEOPLE for run in WANG_RUNS}
    if path.exists():
        data=json.loads(path.read_text())
        if {k:data[k] for k in selected}!=selected:raise ValueError("Source manifests changed")
        w=data["Wang2025"]
    else:
        with urlopen(WANG_URL+"manifest.json",timeout=60) as f:w=[r for r in json.load(f) if r["path"] in expected]
        data=dict(selected,Wang2025=w)
        path.write_text(json.dumps(data,indent=2)+"\n")
    if {r["path"] for r in w}!=expected or len(w)!=len(expected) or any(r["bytes_url"]!=WANG_URL+r["path"] for r in w):raise ValueError("Wrong Wang source")
    return data

def fetch_row(root,row):
    f=root/row["path"];f.parent.mkdir(parents=True,exist_ok=True)
    if f.exists():cho.verify(f,row);return f
    for i in range(4):
        try:
            t=f.with_suffix(f.suffix+".part")
            with urlopen(row["bytes_url"],timeout=120) as r,t.open("wb") as out:shutil.copyfileobj(r,out,1024*1024)
            cho.verify(t,row);t.replace(f);return f
        except Exception:
            if i==3:raise
            time.sleep(i+1)

def acquire(cache=CACHE,workers=12):
    data=manifest(cache);jobs=[(domain,r) for domain,rs in data.items() for r in rs]
    # Only raw acquisition here; never fit or score from unverified data.
    with ThreadPoolExecutor(workers) as e:
        f={e.submit(fetch_row,cache/"raw"/d,r):(d,r) for d,r in jobs}
        for n,t in enumerate(as_completed(f),1):
            t.result()
            if n%10==0 or n==len(f):print("Verified files",n,"/",len(f),flush=True)
    print("BYTES",sum(r["size"] for _,r in jobs),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=12);a=p.parse_args();acquire(a.cache,a.workers)
if __name__=="__main__":main()
