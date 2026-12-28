"""Predeclared new source-pinned cohorts. Retain only private features."""
import argparse,json,shutil,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import numpy as np
from . import coexistence_data as cd,conditional_intent_data as f,coexistence_distraction as b,independent_intent_data as dd,physio_trajectory_data as td

NEW_FORENZO=(9,10,11)
NEW_SIT=(13,14,15)
NEW_BRANDL=(3,4)
BRANDL_CONDITIONS={"calibration":0,**b.CONDITIONS}
# Source-verified events TSV for participant 4/news contains 71, not 72.
BRANDL_TRIALS={(4,"news"):71}
ROOT=Path("data/support_v77")

def acquire(root=ROOT,tmpdir=None):
    root=Path(root)
    for k in ("forenzo","sit","brandl"): (root/k).mkdir(parents=True,exist_ok=True)
    def manifest(version):
        with urlopen("https://data.nemar.org/"+version+"/manifest.json",timeout=60) as z:return z.read()
    fm=manifest(f.VERSION);bm={x["path"]:x for x in json.loads(manifest(b.VERSION))}
    def save(stem,r,m):
        np.savez_compressed(stem,**r);stem.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
        print(stem.name,len(r["y"]),flush=True)
    def one_f(item):
        p,s,k=item;dst=root/"forenzo"/f"forenzo-{p}-{s}-{k}.npz"
        if dst.exists() and dst.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:
                raw=Path(d);(raw/"manifest.json").write_bytes(fm);r,m=f.extract(p,s,k,raw,True)
            save(dst,r,m)
        except Exception as e:print("ERROR",dst.name,repr(e),flush=True)
    def one_s(p):
        dst=root/"sit"/f"sit-{p}.npz"
        if dst.exists() and dst.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:r,m=dd.sit(p,Path(d),True)
            save(dst,r,m)
        except Exception as e:print("ERROR",dst.name,repr(e),flush=True)
    def one_b(item):
        p,k=item;dst=root/"brandl"/f"brandl-{p}-{k}.npz"
        if dst.exists() and dst.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as d:r,m=b.extract(p,k,bm,Path(d),conditions=BRANDL_CONDITIONS,expected_trials=BRANDL_TRIALS.get((p,k),72))
            save(dst,r,m)
        except Exception as e:print("ERROR",dst.name,repr(e),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(one_f,[(p,s,k) for p in NEW_FORENZO for s in f.SESSIONS for k in f.MODES]))
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(one_s,NEW_SIT))
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one_b,[(p,k) for p in NEW_BRANDL for k in BRANDL_CONDITIONS]))

def load_f(root=ROOT):
    return cd.load(NEW_FORENZO,Path(root)/"forenzo",cd.HISTORICAL)

def load_s(root=ROOT):
    root=Path(root);rows=[];meta=[]
    for p in NEW_SIT:
        path=root/"sit"/f"sit-{p}.npz";m=json.loads(path.with_suffix(".json").read_text())
        if (m["schema"],m["source"],m["person"])!=(dd.SCHEMA,dd.VERSIONS["sit"],p) or not m["checksums"]:raise ValueError("source provenance")
        r=dd.cache_one("sit",p,cache=path.parent)
        if not (r["person"]==p).all() or not (r["domain"]=="sit").all() or len(r["y"])!=m["trials"]*3 or np.unique(r["run"]).size!=6:raise ValueError("source labels")
        rows.append(r);meta.append(m)
    return td.concat(rows),meta

def load_b(p,k,root=ROOT):
    root=Path(root);path=root/"brandl"/f"brandl-{p}-{k}.npz";m=json.loads(path.with_suffix(".json").read_text())
    if (m["schema"],m["source"],m["person"],m["condition"],m["positive_only"])!=(b.SCHEMA,b.VERSION,p,k,True) or not m["checksums"]:raise ValueError("source provenance")
    with np.load(path,allow_pickle=False) as z:r={key:z[key] for key in z.files}
    if not (r["person"]==p).all() or not (r["task"]==k).all() or not (r["y"]==1).all() or len(r["y"])!=BRANDL_TRIALS.get((p,k),72) or len(r["y"])!=m["annotated_trials"] or not (r["run"]==BRANDL_CONDITIONS[k]).all():raise ValueError("positive-only record labels")
    return r,m

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--tmpdir");a=p.parse_args();acquire(a.root,a.tmpdir)
