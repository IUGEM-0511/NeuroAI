"""Source-pinned expansion of Forenzo cohort; no eligible randomized mixed runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from . import conditional_intent_data as source,physio_trajectory_data as td

FIT=(1,2,3)
CAL=(4,5)
HELD=(6,7,8)
ROOT=Path("data/coexist_v76/raw")
CACHE=Path("data/coexist_v76/features")
HISTORICAL=source.CACHE

def load(people,cache=CACHE,historical=HISTORICAL):
    rows=[];meta=[]
    for p in people:
        for s in source.SESSIONS:
            for k in source.MODES:
                f=Path(historical if p in FIT else cache)/f"forenzo-{p}-{s}-{k}.npz"
                m=json.loads(f.with_suffix(".json").read_text())
                if (m["schema"],m["source"],m["person"],m["session"],m["mode"],m["strict_gate_eligible"])!=(source.SCHEMA,source.VERSION,p,s,k,False):raise ValueError("source provenance")
                checksum=m["checksum"]
                if not isinstance(checksum,str) or len(checksum)!=64 or any(c not in "0123456789abcdef" for c in checksum.lower()):raise ValueError("source checksum")
                with np.load(f,allow_pickle=False) as z:r={a:z[a] for a in z.files}
                n=m["eligible_trials"]
                if len(r["y"])!=n or not 0<n<=25 or not (r["person"]==p).all() or not (r["session"]==s).all() or not (r["task"]==k).all() or not (r["y"]==int(k!="OSA")).all() or not np.isin(r["target"],[1,2]).all() or len(np.unique(r["trial"]))!=n or not (r["record"]==f"forenzo-{p}-{s}-{k}").all():raise ValueError("cached record provenance")
                rows.append(r);meta.append(m)
    return td.concat(rows),meta

def acquire(root=ROOT,cache=CACHE,workers=2,discard_raw=False):
    # Obtain manifest once before concurrent reads. A download error is retained,
    # not substituted by another participant. Raw files deleted only if created
    # here AND successfully extracted, or explicitly incomplete temporary files.
    from urllib.request import urlopen
    root=Path(root);cache=Path(cache);root.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    manifest=root/"manifest.json"
    if not manifest.exists():
        with urlopen("https://data.nemar.org/"+source.VERSION+"/manifest.json",timeout=60) as z:manifest.write_bytes(z.read())
    def one(item):
        p,s,k=item; f=cache/f"forenzo-{p}-{s}-{k}.npz"
        if f.exists() and f.with_suffix(".json").exists():return
        raw=root/f"Subject{p:02d}_Session{s}_LR_{k}_R01.mat";existed=raw.exists()
        r,m=source.extract(p,s,k,root,True)
        np.savez_compressed(f,**r);f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
        if discard_raw and not existed:raw.unlink()
        print(p,s,k,m["eligible_trials"],flush=True)
    tasks=[(p,s,k) for p in (*HELD,*CAL) for s in source.SESSIONS for k in source.MODES]
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(one,tasks))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--cache",type=Path,default=CACHE);p.add_argument("--workers",type=int,default=2);p.add_argument("--discard-raw",action="store_true");a=p.parse_args()
    acquire(a.root,a.cache,a.workers,a.discard_raw)
