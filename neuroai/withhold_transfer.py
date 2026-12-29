"""Retrospective real EEG diagnostic: ordinary response speed vs cued withholding.

Neither label is voluntary cancellation; all evaluation people have appeared
in v9.0.0. New analysis, NOT an independent fresh cohort.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from .intent_stage import Probe, binary, weights
from .chronology_isolation import nearest_pairs, pool, paired_rank, FIT, FRESH
from . import cancellation_decomposition as v89

ARMS=("joint","slow","beta_long","beta_short","precue","posterior","frontal","hf","timing")

def speed_pairs(meta):
    """Fast <=350 ms, slow >=450 ms: same Go cue/block, fixed order caliper.
    Label defines response speed, not intentional inhibition or hesitation.
    """
    a=np.asarray(meta)
    ids=np.flatnonzero((a[:,1]==0)&(a[:,2]==1)&((a[:,3]<=.35)|(a[:,3]>=.45)))
    pseudo=a[ids].copy()
    pseudo[:,1]=1
    pseudo[:,2]=(pseudo[:,3]<=.35)
    return ids[nearest_pairs(pseudo)]


def speed_pool(data):
    rows=[]
    for p,x,a,*_ in data:
        pairs=speed_pairs(a)
        if len(pairs):
            idx=pairs.ravel()
            rows.append(({k:x[k][idx] for k in ARMS},np.tile([1,0],len(pairs)),
                         np.full(len(idx),p),np.array([f"{p}:{i}" for i in np.repeat(np.arange(len(pairs)),2)])))
    if not rows:raise ValueError("insufficient Go response speed pair support")
    return {k:np.concatenate([r[0][k] for r in rows]) for k in ARMS},*[np.concatenate([r[j] for r in rows]) for j in (1,2,3)]


class SpeedResidual:
    """Remove one linearly predictive Go-speed direction, fitted only on Go.
    This is a predictive ablation, NOT physiological or causal separation.
    """
    def fit(self,x,y,p):
        self.sc=StandardScaler().fit(x,sample_weight=weights(y,p))
        z=self.sc.transform(x)
        model=Probe().fit(z,y,p)
        # Logistic normal is in Probe's additionally standardized coordinates.
        w=model.model.coef_[0]/model.scaler.scale_
        norm=np.linalg.norm(w)
        if norm<=1e-12:raise ValueError("unidentifiable direction")
        self.w=w/norm
        return self
    def transform(self,x):
        z=self.sc.transform(x)
        return z-np.outer(z@self.w,self.w)


def normal_risk(data,model,key,transform=lambda x:x):
    rows=[]
    for p,x,a,*_ in data:
        go=(a[:,1]==0)&(a[:,2]==1)
        for typ,idx in (("all",go),("slow",go&(a[:,3]>=.45)),("fast",go&(a[:,3]<=.35))):
            if idx.sum()>=3:
                s=model.score(transform(x[key][idx]),1)
                rows.append(dict(person=p,group=typ,n=int(idx.sum()),false_veto=float((s>=.5).mean())))
    return {k:dict(n=sum(r["n"] for r in rows if r["group"]==k),
                   macro_false_veto=float(np.mean([r["false_veto"] for r in rows if r["group"]==k])) if any(r["group"]==k for r in rows) else None)
            for k in ("all","slow","fast")}


def verify_checkpoint(root):
    root=Path(root)
    expected=json.loads((root/"checkpoint_sha256.json").read_text())
    if not isinstance(expected,dict) or not expected:raise ValueError("checkpoint digests")
    resolved=root.resolve()
    for path,digest in expected.items():
        f=(root/path).resolve()
        if not f.is_relative_to(resolved) or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError("checkpoint checksum mismatch")
    # Refuse unlisted individual data that could accidentally bypass validation.
    actual={str(f.relative_to(root)) for f in root.rglob("*") if f.is_file() and f.suffix in (".npz",".json") and f.name!="checkpoint_sha256.json"}
    if not actual.issubset(expected):raise ValueError("unlisted checkpoint data")
    return len(expected)


def run(prior,fresh):
    prior=Path(prior)
    verified=verify_checkpoint(prior)+verify_checkpoint(fresh)
    train=v89.read(prior/"fit",tuple(range(13,25)))+v89.read(prior/"fresh",tuple(range(25,37)))
    test=v89.read(fresh,FRESH)
    hashes=[r[3]["hashes"]["_eeg.eeg"] for r in train+test]
    if len(set(hashes))!=len(hashes):raise ValueError("duplicate raw EEG")
    gs,gy,gp,gg=speed_pool(train);hs,hy,hp,hg=speed_pool(test)
    x,y,p,g,md=pool(train,"local");z,v,q,j,hd=pool(test,"local")
    result={}
    for key in ARMS:
        go=Probe().fit(gs[key],gy,gp)
        no=Probe().fit(x[key],y,p)
        row=dict(go_speed_auc=binary(hy,go.score(hs[key],1),hp)["auc"],
            go_speed_pair=paired_rank(hy,go.score(hs[key],1),hp,hg)["macro"],
            speed_to_withhold_pair=paired_rank(v,go.score(z[key],1),q,j)["macro"],
            withhold_to_speed_pair=paired_rank(hy,no.score(hs[key],1),hp,hg)["macro"],
            withhold_pair=paired_rank(v,no.score(z[key],1),q,j)["macro"],
            normal=normal_risk(test,no,key))
        if key!="timing":
            ablation=SpeedResidual().fit(gs[key],gy,gp)
            res=Probe().fit(ablation.transform(x[key]),y,p)
            row.update(residual_pair=paired_rank(v,res.score(ablation.transform(z[key]),1),q,j)["macro"],
                       residual_normal=normal_risk(test,res,key,ablation.transform))
        result[key]=row
    # Paired training-label permutation after projection; fixed model
    # family and score threshold, no selection by held labels.
    ablation=SpeedResidual().fit(gs["joint"],gy,gp)
    X=ablation.transform(x["joint"]);Z=ablation.transform(z["joint"])
    rng=np.random.default_rng(91);null=[]
    for _ in range(128):
        yp=y.copy()
        for k in np.unique(g):
            ix=np.flatnonzero(g==k);yp[ix]=rng.permutation(yp[ix])
        null.append(paired_rank(v,Probe().fit(X,yp,p).score(Z,1),q,j)["macro"])
    obs=result["joint"]["residual_pair"]
    return dict(version="9.1.0",source="nm001799/v1.0.3",scope="retrospective reused participants, not new independent data or autonomous cancel",
                verified_checkpoint_files=verified,fit_people=list(FIT),evaluation_people=list(FRESH),fit_speed_pairs=len(gy)//2,eval_speed_pairs=len(hy)//2,
                eval_speed_people=len(np.unique(hp)),fit_nogo_pairs=len(y)//2,eval_nogo_pairs=len(v)//2,eval_nogo_people=len(np.unique(q)),
                arms=result,permutation=dict(n=len(null),q95=float(np.quantile(null,.95)),p=float((1+sum(n>=obs for n in null))/(1+len(null)))),
                voluntary_cancel_admitted=False,operational=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--fresh",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.prior,a.fresh),indent=2)+"\n")
