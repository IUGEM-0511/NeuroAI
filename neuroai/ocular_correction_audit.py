"""Descriptive real held-date coupling audit; never used for model selection."""
import argparse,json
from pathlib import Path
import numpy as np
from . import ocular_correction as oc, ocular_correction_data as data
from .delayed_intent_benchmark import lock

def coupling(x,e):
    x=oc.center(x);e=oc.center(e)
    num=np.einsum("nct,net->nce",x,e)
    den=np.sqrt(np.sum(x*x,axis=-1)[:,:,None]*np.sum(e*e,axis=-1)[:,None,:])
    return np.mean(np.abs(num/np.maximum(den,1e-12)),axis=(1,2))

def audit(path):
    for f in sorted(path.glob("*-history.json")):
        name=f.name.removesuffix("-history.json")
        if name.startswith("cog") or not (path/(name+"-held.json")).exists():continue
        dest=path/(name+"-coupling.json")
        if dest.exists():continue
        h=json.loads(f.read_text());regime="a2" if name.startswith("bnci-") else "b2";p=int(name.split("-")[-1])
        model=oc.OcularRegression()
        if h["coef"] is None:continue
        model.coef=np.asarray(h["coef"]);model.n=h["ocular_windows"]
        rows,_,signals=data.eeg_eog(regime,p,2 if regime=="a2" else 5)
        results={}
        for row,(x,e) in zip(rows,signals,strict=True):
            if row["state"]!="unknown":continue
            starts=np.rint(row["tick"][row["tick"]%4==0]*250/4).astype(int)
            a,b=oc.windows(x,starts,250),oc.windows(e,starts,250);c,q,_=model.correct(a,b)
            if q.any():
                z=oc.predictor(b[q],250);u=a[q];v=c[q]
                if regime=="a2":u=u-u.mean(1,keepdims=True);v=v-v.mean(1,keepdims=True)
                before=coupling(u,z);after=coupling(v,z)
                results[str(row["run"])]=dict(n=len(before),before=float(np.median(before)),after=float(np.median(after)))
        lock(dest,results);print(name,results,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.6.0"));audit(p.parse_args().report)
