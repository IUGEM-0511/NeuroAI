"""New participant-disjoint EEG cohorts; source-pinned, private features only.

Protocol limits retained: mixed Triana runs have different displayed cues;
Forenzo and CMx7 have task blocks. No strict identical-stimulus claim.
"""
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import argparse,json,tempfile
import numpy as np
from . import evidence_reliability_data as e, independent_intent_data as dd, conditional_intent_data as ff, physio_trajectory_data as td

ROOT=Path("data/personal_reliability_v79")
NEW_SIT=(5,6,7,8)
NEW_FORENZO=(14,15,16)
# Incomplete original source manifest for 5 and 6, 8; choose next complete records before any held scoring.
NEW_CMX=(4,7,9)

def tasks():
    return [("sit",p,0,"",0) for p in NEW_SIT]+[
        ("forenzo",p,s,k,r) for p in NEW_FORENZO for s in (1,2) for r in (1,2) if s==1 or r==1 for k in ff.MODES]+[
        ("cmx",p,s,k,0) for p in NEW_CMX for s in (1,2,3) for k in e.TASKS]

def name(source,p,s,k,r):
    if source=="sit":return f"sit-{p}.npz"
    if source=="forenzo":return f"forenzo-{p}-{s}-{k}-R{r:02d}.npz"
    return f"cmx-{p}-{s}-{k}.npz"

def acquire(root=ROOT,tmpdir=None):
    root=Path(root)
    for d in ("sit","forenzo","cmx"):(root/d).mkdir(parents=True,exist_ok=True)
    with urlopen("https://data.nemar.org/"+ff.VERSION+"/manifest.json",timeout=60) as z:fm=z.read()
    with urlopen("https://data.nemar.org/"+e.VERSION+"/manifest.json",timeout=60) as z:cm={x["path"]:x for x in json.load(z)}
    def one(item):
        source,p,s,k,r=item;dest=root/source/name(*item)
        if dest.exists() and dest.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory(dir=tmpdir) as tmp:
                a=Path(tmp)
                if source=="sit":x,m=dd.sit(p,a,True)
                elif source=="cmx":x,m=e.cmx(p,s,k,cm,a)
                else:
                    (a/"manifest.json").write_bytes(fm);x,m=ff.extract(p,s,k,a,True,run=r);m["source_run"]=r
            np.savez_compressed(dest,**x);dest.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(dest.name,len(x["y"]),flush=True)
        except Exception as err:print("ERROR",dest.name,repr(err),flush=True)
    # Source order priority; bound concurrency and ephemeral disk consumption.
    with ThreadPoolExecutor(5) as pool:list(pool.map(one,tasks()))

def load(root=ROOT,source="sit"):
    rows=[];metadata=[]
    for item in tasks():
        d,p,s,k,r=item
        if d!=source:continue
        f=Path(root)/d/name(*item);m=json.loads(f.with_suffix(".json").read_text())
        if m.get("person")!=p:raise ValueError("identity")
        with np.load(f,allow_pickle=False) as a:x={key:a[key] for key in a.files}
        if not (x["person"]==p).all() or not (x["domain"]==d).all():raise ValueError("feature identity")
        if d=="sit":
            if (m["schema"],m["source"])!=(dd.SCHEMA,dd.VERSIONS["sit"]) or not m["checksums"] or len(x["y"])!=m["trials"]*3 or np.unique(x["run"]).size!=6:raise ValueError("Triana provenance")
        elif d=="cmx":
            if (m["schema"],m["source"],m["session"],m["task"],m["strict_gate_eligible"])!=(e.SCHEMA,e.VERSION,s,k,False) or not m["checksums"] or len(x["y"])!=m["eligible"] or not (x["task"]==k).all() or not (x["y"]==int(k=="motorimagery")).all() or not (x["session"]==s).all():raise ValueError("CMx provenance")
        else:
            if (m["schema"],m["source"],m["session"],m["mode"],m["source_run"],m["strict_gate_eligible"])!=(ff.SCHEMA,ff.VERSION,s,k,r,False) or len(m["checksum"])!=64 or len(x["y"])!=m["eligible_trials"] or not (x["task"]==k).all() or not (x["y"]==int(k!="OSA")).all() or not (x["session"]==s).all() or not (x["run"]==r-1).all():raise ValueError("Forenzo provenance")
        rows.append(x);metadata.append(m)
    return td.concat(rows),metadata

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--tmpdir");a=p.parse_args();acquire(a.root,a.tmpdir)
