"""Private paired risk/coverage and cross-record stability summaries."""
import argparse,json
from pathlib import Path
import numpy as np
from . import cognitive_evidence as ce, cognitive_evidence_benchmark as bench
from . import typed_ocular_benchmark as old
from .delayed_intent_benchmark import lock

def cluster_interval(r,raw,candidate,seed=650,n_boot=2000):
    """Descriptive participant-block bootstrap; not a safety certificate.
    Resampling entire numeric source-person blocks conservatively avoids
    inflating support from serial windows and repeated recording days."""
    p,q=old.commands(raw),old.commands(candidate);y=r["y"];valid=r["valid"]
    rng=np.random.default_rng(seed);ids=np.unique(r["person"][valid])
    out={}
    masks={"left":valid&(y==1),"right":valid&(y==2),"negative":valid&(y==0)}
    for key in np.unique(r["kind"][valid&(y==0)]):masks["negative_"+str(key)]=valid&(y==0)&(r["kind"]==key)
    for k,mask in masks.items():
        if not mask.any():continue
        target=y if k in ("left","right") else None
        if target is not None:delta=(q==y).astype(int)-(p==y).astype(int)
        else:delta=(q>0).astype(int)-(p>0).astype(int)
        rows=np.array([(int((mask&(r["person"]==j)).sum()),int(delta[mask&(r["person"]==j)].sum())) for j in ids],float)
        rows=rows[rows[:,0]>0];n=len(rows)
        draw=rng.integers(0,n,(n_boot,n));a=rows[draw].sum(1);sample=a[:,1]/a[:,0]
        out[k]=dict(people=n,windows=int(rows[:,0].sum()),delta=float(rows[:,1].sum()/rows[:,0].sum()),
                    descriptive_95_percentile=np.quantile(sample,[.025,.975]).tolist())
    return out

def contrasts(r):
    x=r["motor"];valid=r["valid"];eff=[];records=[]
    for rec in np.unique(r["record"][valid&(r["y"]>0)]):
        q=valid&(r["record"]==rec)
        base=q&(r["y"]==0)&np.isin(r["kind"],["rest","fixation"])
        parts=[x[base],x[q&(r["y"]==1)],x[q&(r["y"]==2)]]
        if min(map(len,parts))<8:continue
        scale=np.maximum(x[q].std(0),.05)
        eff.append(np.stack([(parts[1].mean(0)+parts[2].mean(0))/2-parts[0].mean(0),parts[1].mean(0)-parts[2].mean(0)])/scale);records.append(str(rec))
    return np.stack(eff) if eff else np.empty((0,2,ce.D)),records

def stable_audit(f,held):
    a,ar=contrasts(f);b,br=contrasts(held)
    if not len(a):raise ValueError("no historical contrasts")
    sign=np.sign(np.median(a,axis=0))
    use=(np.mean(np.sign(a)==sign,axis=0)>=.65)&(np.median(abs(a),axis=0)>=.1)
    out={}
    for j,k in enumerate(("motion","direction")):
        selected=use[j]
        out[k]=dict(fit_records=len(ar),held_records=len(br),supported_features=int(selected.sum()),
            held_feature_record_comparisons=int(len(b)*selected.sum()),
            held_sign_agreements=int((np.sign(b[:,j,selected])==sign[j,selected]).sum()))
    return out

def run(out,cache):
    fit,_,_,_=bench.partitions()
    f,_=bench.assemble(fit,cache,False);summary={}
    for name in ("held","external"):
        with np.load(out/f"{name}-checkpoint.npz",allow_pickle=False) as a:
            r={k:a[k] for k in a.files if not k.startswith("score_") and k!="gate"}
            raw=a["score_retain"];z={k[6:]:a[k] for k in a.files if k.startswith("score_")}
            s=json.loads((out/f"{name}.json").read_text())
            # Every arm must have exactly the same valid score mask.
            if any(not np.array_equal(np.isfinite(p).all(1),r["valid"]) for p in z.values()):raise ValueError("mismatched valid score coverage")
            summary[name]=dict(cohort=s["cohort"],route=s["route"],comparisons=s["comparison"],attribution=s["attribution"],
                cluster_delta={k:cluster_interval(r,raw,p) for k,p in z.items()},
                stable_sign=stable_audit(f,r))
            sf=out/f"supplement-{name}-scores.npz"
            if sf.exists():
                with np.load(sf,allow_pickle=False) as b:
                    for k in ("record","trial","phase","y","valid"):
                        if not np.array_equal(a[k],b[k]):raise ValueError("supplement row mismatch")
                    if not np.allclose(raw,b["score_retain"],equal_nan=True,rtol=1e-6,atol=1e-7):raise ValueError("supplement raw score mismatch")
                    ss=json.loads((out/f"supplement-{name}.json").read_text())
                    summary[name]["supplement"]=dict(route=ss["route"],comparisons=ss["comparison"],
                        cluster_delta={k[6:]:cluster_interval(r,raw,b[k]) for k in b.files if k.startswith("score_")})
    lock(out/"aggregate.json",summary)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v6.5.0"));p.add_argument("--cache",type=Path,default=Path("data/cognitive_v65/features"));a=p.parse_args();run(a.report,a.cache)
