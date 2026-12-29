"""Frozen-cohort beta-specificity audit; never licenses EEG-only cancellation."""
import argparse,json
from pathlib import Path
import numpy as np
from . import suppression_evidence as s
from . import suppression_evidence_data as d
from .beta_specificity_data import FRESH
from .intent_stage import Probe,binary

def read(root,ids):
    out=[]
    for p in ids:
        f=Path(root)/f"sub-{p:03d}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x,a=z["x"],z["meta"]
        if m["person"]!=p or m["source"]!=d.SOURCE or x.shape!=(len(a),2,len(d.NAMES),4) or a.shape!=(len(x),5) or not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isin(a[:,1:3],(0,1)).all() or not np.isin(a[:,0],(1,2)).all():raise ValueError("provenance or shape")
        out.append((p,x,a,m))
    return out

def features(x,a):
    pre=x[:,0];delta=x[:,1]-pre;beta=delta[:,:6,2]
    values=s.arms(x,a)
    return dict(central_beta=beta,central_beta_contrast=np.c_[beta.mean(1),beta[:,::2].mean(1)-beta[:,1::2].mean(1),beta.std(1)],
                central_mu=values["mu"],frontal_theta=values["theta"],
                posterior_beta=delta[:,9:,2],precue_beta=pre[:,:6,2],
                timing=values["timing"],combined=values["relative"],hf=values["hf"])

def normal(test,model,key,t):
    rows=[]
    for p,x,a,_ in test:
        z=model.score(features(x,a)[key],1)
        for kind,mask in (("all_go",(a[:,1]==0)&(a[:,2]==1)),("fast_go",(a[:,1]==0)&(a[:,2]==1)&(a[:,3]<=.35)),("slow_go",(a[:,1]==0)&(a[:,2]==1)&(a[:,3]>=.45))):
            if mask.sum()>=3:rows.append(dict(person=p,kind=kind,n=int(mask.sum()),false_veto=float((z[mask]>=t).mean())))
    return {k:dict(people=sum(r["kind"]==k for r in rows),n=sum(r["n"] for r in rows if r["kind"]==k),false_veto=float(np.mean([r["false_veto"] for r in rows if r["kind"]==k])) if any(r["kind"]==k for r in rows) else None) for k in ("all_go","fast_go","slow_go")}|{"per_person":rows}

def movement(root,model,key,t):
    groups={}
    for f in sorted(Path(root).glob("*.npz")):
        m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x=z["x"]
        if m["eligible"]!=len(x):raise ValueError("count")
        scores=model.score(features(x,np.zeros((len(x),5)))[key],1) if len(x) else np.array([])
        groups.setdefault((m["person"],m["day"],m["date"]),[]).extend(scores.tolist())
    rows=[dict(person=p,day=day,date=date,n=len(z),false_veto=float(np.mean(np.asarray(z)>=t))) for (p,day,date),z in groups.items() if z]
    if any(len({r["date"] for r in rows if r["person"]==p})!=2 for p in {r["person"] for r in rows}):raise ValueError("date integrity")
    return dict(per_date=[dict(day=day,people=sum(r["day"]==day for r in rows),n=sum(r["n"] for r in rows if r["day"]==day),false_veto=float(np.mean([r["false_veto"] for r in rows if r["day"]==day]))) for day in (1,2)],per_person=rows)

def phases(root,ids):
    rows=[]
    for p in ids:
        f=Path(root)/f"sub-{p:03d}.npz"
        with np.load(f,allow_pickle=False) as z:x,a=z["x"],z["meta"]
        if a.shape!=(len(x),6) or x.shape!=(len(a),2,len(d.NAMES),4):raise ValueError("phase shape")
        change=(x[:,1,:6,2]-x[:,0,:6,2]).mean(1)
        go=(a[:,1]==0)&(a[:,2]==1)
        paired=[]
        for pair in set(a[a[:,1]==1,5]):
            ia=np.flatnonzero((a[:,5]==pair)&(a[:,1]==1))
            if len(ia)==2 and set(a[ia,2])=={0,1}:paired.append(ia[np.argsort(a[ia,2])])
        out=dict(person=p,go_n=int(go.sum()),go_median=float(np.median(change[go])) if go.any() else None,pairs=len(paired))
        if paired:
            i=np.asarray(paired);out["held_median"]=float(np.median(change[i[:,0]]));out["commission_median"]=float(np.median(change[i[:,1]]));out["paired_difference"]=float(np.median(change[i[:,0]]-change[i[:,1]]))
        rows.append(out)
    return dict(scope="log beta power change after observed button press or matched pseudo-response; no EMG or offset labels; descriptive only",
                go_n=sum(r["go_n"] for r in rows),matched_pairs=sum(r["pairs"] for r in rows),
                macro={k:float(np.mean([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows) else None for k in ("go_median","held_median","commission_median","paired_difference")},per_person=rows)

def run(fit_root,fresh_root,movement_root,ids=FRESH):
    if set(ids)&set(d.FIT+d.HELD) or not ids:raise ValueError("independent cohort required")
    train=read(fit_root,d.FIT);test=read(Path(fresh_root)/"cue",ids)
    x,y,a,p,g=s.pool(train,d.FIT,"withhold")
    z,v,b,q,h=s.pool(test,ids,"withhold")
    allx,ally,allmeta,allp,_=s.pool(test,ids,"withhold",False)
    if not s.adequate(y,p) or not s.adequate(v,q):raise ValueError("insufficient class support")
    X,Z,A=features(x,a),features(z,b),features(allx,allmeta);results={}
    for key in X:
        model=Probe().fit(X[key],y,p);t=s.threshold(X[key],y,p)
        so=model.score(Z[key],1);sa=model.score(A[key],1)
        results[key]=dict(matched=s.score(v,so,q,t),full=s.score(ally,sa,allp,t),normal=normal(test,model,key,t))
        if key in ("central_beta","combined"):results[key]["cross_date_normal"]=movement(movement_root,model,key,t)
    observed=results["central_beta"]["matched"]["auc"];rng=np.random.default_rng(880);null=[]
    for _ in range(128):
        yp=y.copy()
        for k in np.unique(g):
            ix=np.flatnonzero(g==k);yp[ix]=rng.permutation(yp[ix])
        ss=Probe().fit(X["central_beta"],yp,p).score(Z["central_beta"],1)
        null.append(binary(v,ss,q)["auc"])
    controls=[results[k]["matched"]["auc"] for k in ("timing","precue_beta","posterior_beta","hf")]
    q95=float(np.quantile(null,.95))
    return dict(version="8.8.0",source=d.SOURCE,fit_people=list(d.FIT),fresh_people=list(ids),
        fit_pairs=len(y)//2,fresh_pairs=len(v)//2,fresh_eligible=sum(len(a) for _,_,a,_ in test),
        records=[m for _,_,_,m in test],full_nogo=len(ally),full_withhold=int(ally.sum()),arms=results,
        beta_permutation=dict(n=len(null),q95=q95,p=(1+sum(k>=observed for k in null))/(len(null)+1)),
        beta_beats_controls=bool(observed>max(controls+[q95,.5])),
        phase=phases(Path(fresh_root)/"phase",ids),voluntary_cancel_admitted=False,operational=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fit",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True);p.add_argument("--movement",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.fit,a.fresh,a.movement),indent=2)+"\n")
