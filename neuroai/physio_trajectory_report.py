"""Descriptive paired negative controls and historical multiclass diagnostic.

This is a report-only follow-up. It cannot modify the frozen route or held scores.
"""
import argparse,json
from pathlib import Path
import numpy as np
from . import physio_trajectory as pt,physio_trajectory_benchmark as b
from . import rhythm_alignment as ra
from .delayed_intent_benchmark import lock

def paired(r,s):
    result={}
    for head in pt.HEADS:
        real=s[head+"_trajectory_shared"];selected=s[head+"_selected"]
        result[head]=dict(real_trajectory_vs_pre=pt.metric(r,s[head+"_pre_shared"],real,head),
                          selected_vs_pre=pt.metric(r,s[head+"_pre_shared"],selected,head),
                          real_trajectory_vs_permutations={str(seed):pt.metric(r,s[f"{head}_permuted_{seed}"],real,head) for seed in b.SEEDS})
    return b.public(result)

def report(out,cache,bnci_root,oldcache,destination):
    agg=json.loads((out/"aggregate.json").read_text());freeze=json.loads((out/"freeze.json").read_text())
    for dom,held in agg["held"].items():
        path=out/f"{dom}-scores.npz"
        if not path.exists():continue
        with np.load(path,allow_pickle=False) as z:
            r={k:z[k] for k in ("y","kind","task","record","trial","person","domain","session","start","phase")}
            s={k:z[k] for k in z.files if k not in r}
            held["paired_negative_controls"]=paired(r,s)
    # Already-used historical BNCI tune/check dates, not a new test cohort.
    m={}
    for k,v in freeze["models"].items():
        h,mode=k.split(":");m[(h,mode)]=pt.Head.restore(h,mode,v)
    sh={int(seed):{(h,"trajectory"):pt.Head.restore(h,"trajectory",v) for h,v in models.items()} for seed,models in freeze["permuted_models"].items()}
    old,meta=b.oldbench.assemble(b.oldbench.FIT,oldcache,False)
    if json.loads(json.dumps(meta))!=freeze["legacy_sources"]:raise ValueError("Legacy source mismatch")
    st=ra.Study().fit(old)
    r,s,a=b.cohort({"bnci":(7,8)},st,m,sh,cache,bnci_root)
    d=b.public(b.summary(r,s,freeze["selected_route"]))
    d["paired_negative_controls"]=paired(r,s)
    d["note"]="Post-freeze descriptive audit of already-used historical tune/confirmation participants; no new held or policy selection."
    agg["historical_bnci_diagnostic"]=d
    lock(out/"historical-bnci-diagnostic.json",dict(d,private_selection=a))
    lock(destination,agg)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v7.0.0"));p.add_argument("--cache",type=Path,default=b.data.CACHE);p.add_argument("--bnci-root",type=Path,default=b.data.BNCI_ROOT);p.add_argument("--old-cache",type=Path,default=Path("data/rhythm_v67/features"));p.add_argument("--output",type=Path,default=Path("docs/v7.0.0-aggregate.json"));a=p.parse_args();report(a.report,a.cache,a.bnci_root,a.old_cache,a.output)
