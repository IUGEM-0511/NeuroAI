"""Frozen-cohort offline decision-revision audit. Not an authorization model."""
import argparse, json, io, zipfile
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from .revision_evidence_data import SOURCE, open_hga, verified, parse, build, find_behavior

FIT=(4,2,23)
REUSED=(12,13,9)
NEW=(19,20)

def extract(root,manifest,person,out):
    if person not in NEW:raise ValueError("frozen new cohort")
    manifest=json.loads(Path(manifest).read_text())
    h=next(r for r in manifest if r["path"].endswith(f"sub-{person:02d}_smhga.pickle"))
    b=next(r for r in manifest if r["path"].endswith(f"sub-{person:02d}_beh.csv"))
    behavior=find_behavior(root,person);verified(behavior,b)
    rows,excluded=parse(behavior)
    z=open_hga(Path(root)/h["path"],h)
    data=build(rows,z)
    out.mkdir(parents=True,exist_ok=True)
    dest=out/f"sub-{person:02d}.npz";np.savez_compressed(dest,**data)
    meta=dict(source=SOURCE,person=person,valid=len(rows),excluded=excluded,changes=sum(r.label for r in rows),
        pairs=len(data["py"])//2,triples=len(data["sy"])//3,neural_source_sha256=h["checksum"],behavior_source_sha256=b["checksum"])
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta

def load(old_zip,new_dir,manifest):
    m=json.loads(Path(manifest).read_text());all_data={};metadata={}
    with zipfile.ZipFile(old_zip) as old:
        for p in FIT+REUSED+NEW:
            name=f"sub-{p:02d}"
            if p in NEW:
                f=Path(new_dir)/f"{name}.npz";raw=f.read_bytes();meta=json.loads(f.with_suffix(".json").read_text())
            else:
                raw=old.read(f"features/{name}.npz");meta=json.loads(old.read(f"features/{name}.json"))
            for field,suffix in (("neural_source_sha256","_smhga.pickle"),("behavior_source_sha256","_beh.csv")):
                if meta[field]!=next(r["checksum"] for r in m if r["path"].endswith(name+suffix)):raise ValueError("source manifest mismatch")
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                x,c,y,g=[data[k] for k in ("px","pc","py","pg")]
            if (x.shape!=(len(y),25) or c.shape!=(len(y),6) or g.shape!=y.shape or
                not np.isfinite(x).all() or not np.isfinite(c).all() or not set(np.unique(y))<={0,1} or
                any(sorted(y[g==pair].tolist())!=[0,1] for pair in np.unique(g)) or meta["pairs"]*2!=len(y)):
                raise ValueError("invalid matched features")
            all_data[p]=(x,c,y,g);metadata[p]=meta
    return all_data,metadata

def evaluate(data,metadata):
    families={"absolute":slice(0,5),"relative":slice(5,10),"slope":slice(10,15),"baseline":slice(15,20),
              "dispersion":slice(20,25),"combined":slice(0,25),"timing":None}
    def vector(p,sl):
        x,c,y,g=data[p]
        return (c if sl is None else x[:,sl]),y,g
    def model(sl, permutation=None):
        xx=np.concatenate([vector(p,sl)[0] for p in FIT]);yy=np.concatenate([data[p][2] for p in FIT])
        w=np.concatenate([np.full(len(data[p][2]),1/len(data[p][2])) for p in FIT]);w*=len(w)/w.sum()
        if permutation is not None:
            yy=yy.copy();offset=0
            for p in FIT:
                g=data[p][3]
                for pair in np.unique(g):
                    if permutation.integers(2):yy[offset+np.flatnonzero(g==pair)]=1-yy[offset+np.flatnonzero(g==pair)]
                offset+=len(g)
        scale=StandardScaler().fit(xx,sample_weight=w)
        clf=LogisticRegression(C=1,max_iter=1000).fit(scale.transform(xx),yy,sample_weight=w)
        return lambda a:clf.decision_function(scale.transform(a))
    def score(p,sl,predict):
        x,y,g=vector(p,sl)
        if not len(y):return dict(pairs=0,rank=None,auc=None,balanced_accuracy=None)
        prob=predict(x)
        delta=np.array([prob[(g==k)&(y==1)][0]-prob[(g==k)&(y==0)][0] for k in np.unique(g)])
        return dict(pairs=len(delta),rank=float(np.mean((delta>0)+.5*(delta==0))),auc=float(roc_auc_score(y,prob)),balanced_accuracy=float(balanced_accuracy_score(y,prob>=0)))
    rows={}
    for name,sl in families.items():
        pred=model(sl)
        rows[name]={str(p):score(p,sl,pred) for p in REUSED+NEW}
    def macro(row,cohort):
        values=[row[str(p)]["rank"] for p in cohort if row[str(p)]["pairs"]]
        return float(np.mean(values)) if values else None
    rng=np.random.default_rng(9462)
    null=[]
    for _ in range(200):
        pred=model(families["combined"],rng)
        s={str(p):score(p,families["combined"],pred) for p in NEW}
        null.append(macro(s,NEW))
    observed=macro(rows["combined"],NEW)
    return dict(source=SOURCE,scope="behavioral perceptual decision revision; smoothed intracranial HGA, offline; not motor cancellation or authorization",
        fit=list(FIT),historical_test=list(REUSED),new_test=list(NEW),metadata=metadata,models=rows,
        new_macro_pair_rank={k:macro(r,NEW) for k,r in rows.items()},historical_macro_pair_rank={k:macro(r,REUSED) for k,r in rows.items()},
        combined_fit_pair_permutation=dict(n=200,seed=9462,upper_tail=(1+sum(x>=observed for x in null))/201 if observed is not None else None,
        median=float(np.median(null)),description="fit-only label swaps within matched pairs; descriptive, not population inference"),
        operational_admission=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path);p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--person",type=int,choices=NEW);p.add_argument("--features",type=Path,required=True)
    p.add_argument("--old-zip",type=Path);p.add_argument("--output",type=Path);a=p.parse_args()
    if a.person:
        print(extract(a.root,a.manifest,a.person,a.features),flush=True)
    else:
        r=evaluate(*load(a.old_zip,a.features,a.manifest));a.output.write_text(json.dumps(r,indent=2)+"\n");print(r["new_macro_pair_rank"],flush=True)
