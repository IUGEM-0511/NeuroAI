"""Three-date independent EEG, pinned native data and original task labels.
Forenzo 2D differs from LR and uses blocked task modes, not randomized equal
stimuli. CMx7 likewise has separate, differently rendered tasks.
"""
import argparse,json,tempfile
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import conditional_intent_data as ff,evidence_reliability_data as ed,physio_trajectory_data as td
ROOT=Path("data/stability_v80")
PEOPLE={"forenzo2d":(17,18,19),"cmx":(10,11,15,16,19)}
def tasks(source):
    if source=="forenzo2d":
        return [(p,s,k,r) for p in PEOPLE[source] for s in (1,2,3) for r in ((1,2,3) if s==1 else (1,)) for k in ff.MODES]
    if source=="cmx":return [(p,s,k,1) for p in PEOPLE[source] for s in (1,2,3) for k in ed.TASKS]
    raise ValueError("unknown source")
def filename(source,p,s,k,r):
    return f"{source}-{p}-{s}-{k}-R{r:02d}.npz"
def acquire(source,root=ROOT,workers=5):
    version=ff.VERSION if source=="forenzo2d" else ed.VERSION
    with urlopen("https://data.nemar.org/"+version+"/manifest.json",timeout=60) as z:manifest=z.read()
    mapping={x["path"]:x for x in json.loads(manifest)}
    root=Path(root)/source;root.mkdir(parents=True,exist_ok=True)
    def one(item):
        p,s,k,r=item;f=root/filename(source,*item)
        if f.exists() and f.with_suffix(".json").exists():return
        try:
            with tempfile.TemporaryDirectory() as a:
                a=Path(a)
                if source=="forenzo2d":
                    (a/"manifest.json").write_bytes(manifest)
                    x,m=ff.extract(p,s,k,a,True,run=r,axis="2D")
                else:x,m=ed.cmx(p,s,k,mapping,a)
            np.savez_compressed(f,**x);f.with_suffix(".json").write_text(json.dumps(m,indent=2)+"\n")
            print(f.name,len(x["y"]),int(np.isfinite(x["power"]).all((1,2)).sum()),flush=True)
        except Exception as err:print("ERROR",item,repr(err),flush=True)
    with ThreadPoolExecutor(workers) as ex:list(ex.map(one,tasks(source)))
def load(source,root=ROOT):
    rows=[];records=[]
    for p,s,k,r in tasks(source):
        f=Path(root)/source/filename(source,p,s,k,r)
        m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        if m["person"]!=p or m["session"]!=s or not np.all(x["domain"]==source) or not np.all(x["person"]==p) or not np.all(x["session"]==s) or not np.all(x["task"]==k) or m["strict_gate_eligible"] is not False:raise ValueError("identity/protocol")
        if source=="forenzo2d":
            if (m["schema"],m["source"],m["axis"],m["source_run"],m["mode"])!=("stability-v80-forenzo-2d-v1",ff.VERSION,"2D",r,k) or len(m["checksum"])!=64 or len(x["y"])!=m["eligible_trials"] or not np.isin(x["target"],[1,2,3,4]).all() or not np.all(x["run"]==r-1) or not np.all(x["y"]==int(k!="OSA")):raise ValueError("Forenzo source")
        elif (m["schema"],m["source"],m["task"])!=(ed.SCHEMA,ed.VERSION,k) or len(m["checksums"])!=4 or len(x["y"])!=m["eligible"] or not np.all(x["y"]==int(k=="motorimagery")):raise ValueError("CMx source")
        rows.append(x);records.append(m)
    return td.concat(rows),records
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",choices=tuple(PEOPLE));p.add_argument("--workers",type=int,default=5);p.add_argument("--root",type=Path,default=ROOT);a=p.parse_args();acquire(a.source,a.root,a.workers)
