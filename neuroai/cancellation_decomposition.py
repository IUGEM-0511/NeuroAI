"""Held-person RP-like/Beta decomposition with controls. No authorization grant."""
import argparse,json
from pathlib import Path
import numpy as np
from . import suppression_evidence as s
from . import cancellation_decomposition_data as d
from .intent_stage import Probe,binary

def arms(slow,bands,meta):
    beta=bands[:,1,:6,2]-bands[:,0,:6,2]
    short=bands[:,3,:6,2]-bands[:,2,:6,2]
    # Keep both midline and lateral central topology. Avoid ordinal phase flags.
    c=slow[:,:,d.CENTRAL]
    rp=np.c_[c.reshape(len(c),-1),c[:,-1,:6:2].mean(1)-c[:,-1,1:6:2].mean(1)]
    spatial=np.c_[beta,beta.mean(1),beta[:,::2].mean(1)-beta[:,1::2].mean(1),beta.std(1)]
    return dict(slow=rp,beta_long=spatial,beta_short=short,joint=np.c_[rp,spatial],
                precue=np.c_[slow[:,:2,d.CENTRAL].reshape(len(c),-1),bands[:,0,:6,2]],
                posterior=np.c_[slow[:,:,9:12].reshape(len(c),-1),bands[:,1,9:12,2]-bands[:,0,9:12,2]],
                frontal=slow[:,:,6:9].reshape(len(c),-1),timing=meta[:,[0,4]],hf=bands[:,1,:9,3]-bands[:,0,:9,3])

def read(root,ids):
    out=[]
    for p in ids:
        f=Path(root)/f"sub-{p:03d}.npz";m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:
            v,a,b=z["slow"],z["bands"],z["meta"];phase,pm,rs=z["phase"],z["phase_meta"],z["response_slow"]
        if m["person"]!=p or m["source"]!=d.d.SOURCE or v.shape!=(len(b),3,len(d.NAMES)) or a.shape!=(len(b),4,12,4) or b.shape!=(len(v),5) or phase.shape!=(len(pm),4,12,4) or rs.shape!=(len(pm),2,len(d.NAMES)) or pm.shape!=(len(phase),6) or not all(np.isfinite(x).all() for x in (v,a,b,phase,pm,rs)) or not np.isin(b[:,1:3],(0,1)).all() or not np.isin(b[:,0],(1,2)).all():raise ValueError("provenance/shape")
        X=arms(v,a,b)
        out.append((p,X,b,m,phase,pm,rs))
    return out

def pool(data,matched):
    rows=[]
    for p,X,a,m,_,_,_ in data:
        y=(1-a[:,2]).astype(int);idx=np.flatnonzero(a[:,1]==1)
        if matched:
            pairs=[]
            for block in (1,2):
                ix=[i for i in idx if a[i,0]==block and y[i]]
                neg={i for i in idx if a[i,0]==block and not y[i]}
                for i in ix:
                    if not neg:break
                    j=min(neg,key=lambda k:(abs(a[i,4]-a[k,4]),k));neg.remove(j);pairs.extend([i,j])
            idx=np.asarray(pairs,int);g=np.arange(len(idx))//2
        else:g=np.arange(len(idx))
        if len(idx):rows.append(({k:v[idx] for k,v in X.items()},y[idx],np.full(len(idx),p),np.array([f"{p}:{j}" for j in g])))
    if not rows:raise ValueError("no trials")
    return {k:np.concatenate([r[0][k] for r in rows]) for k in rows[0][0]},*[np.concatenate([r[j] for r in rows]) for j in (1,2,3)]

def normal(data,model,key,t):
    rows=[]
    for p,x,a,*_ in data:
        z=model.score(x[key],1)
        for label,mask in (("all_go",(a[:,1]==0)&(a[:,2]==1)),("fast_go",(a[:,1]==0)&(a[:,2]==1)&(a[:,3]<=.35)),("slow_go",(a[:,1]==0)&(a[:,2]==1)&(a[:,3]>=.45))):
            if mask.sum()>=3:rows.append(dict(person=p,kind=label,n=int(mask.sum()),false_veto=float((z[mask]>=t).mean())))
    return {k:dict(people=sum(r["kind"]==k for r in rows),n=sum(r["n"] for r in rows if r["kind"]==k),false_veto=float(np.mean([r["false_veto"] for r in rows if r["kind"]==k])) if any(r["kind"]==k for r in rows) else None) for k in ("all_go","fast_go","slow_go")}|{"per_person":rows}

def response_phases(data):
    rows=[]
    for p,_,_,_,x,a,rs in data:
        go=(a[:,1]==0)&(a[:,2]==1)
        # Equal-duration 500ms reference/post; independently compare the
        # equal-duration 200ms pre-button and pre-cue reference.
        post=(x[:,1,:6,2]-x[:,0,:6,2]).mean(1);lat=(x[:,1,:6:2,2]-x[:,0,:6:2,2]).mean(1)-(x[:,1,1:6:2,2]-x[:,0,1:6:2,2]).mean(1)
        prebeta=(x[:,2,:6,2]-x[:,3,:6,2]).mean(1);rp=rs[:,-1,d.CENTRAL].mean(1)
        pairs=[]
        for pair in set(a[a[:,1]==1,5]):
            ix=np.flatnonzero((a[:,5]==pair)&(a[:,1]==1))
            if len(ix)==2 and set(a[ix,2])=={0,1}:pairs.append(ix[np.argsort(a[ix,2])])
        row=dict(person=p,go_n=int(go.sum()),go_post=float(np.median(post[go])) if go.any() else None,go_lateral=float(np.median(lat[go])) if go.any() else None,go_prebeta=float(np.median(prebeta[go])) if go.any() else None,go_slow_uv=float(np.median(rp[go])) if go.any() else None,pairs=len(pairs))
        if pairs:
            ii=np.asarray(pairs);row.update(held_post=float(np.median(post[ii[:,0]])),commission_post=float(np.median(post[ii[:,1]])),paired_difference=float(np.median(post[ii[:,0]]-post[ii[:,1]])),paired_prebeta_difference=float(np.median(prebeta[ii[:,0]]-prebeta[ii[:,1]])),paired_slow_difference_uv=float(np.median(rp[ii[:,0]]-rp[ii[:,1]])))
        rows.append(row)
    return dict(go_n=sum(r["go_n"] for r in rows),pairs=sum(r["pairs"] for r in rows),macro={k:float(np.mean([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows) else None for k in ("go_post","go_lateral","go_prebeta","go_slow_uv","held_post","commission_post","paired_difference","paired_prebeta_difference","paired_slow_difference_uv")},per_person=rows,scope="button or matched pseudo-response alignment; pre-voltage can straddle cue; button is not actual movement onset/offset, no EMG; descriptive, no prospective use")

def run(fit_root,fresh_root):
    train=read(fit_root,d.FIT);test=read(fresh_root,d.FRESH)
    hashes=[r[3]["hashes"]["_eeg.eeg"] for r in train+test]
    if len(set(hashes))!=len(hashes):raise ValueError("duplicate raw recordings")
    X,y,p,g=pool(train,True);Z,v,q,h=pool(test,True);A,u,j,_=pool(test,False)
    if set(p)&set(q) or not s.adequate(y,p) or not s.adequate(v,q):raise ValueError("independent class support")
    results={}
    for k in X:
        model=Probe().fit(X[k],y,p);t=s.threshold(X[k],y,p)
        results[k]=dict(matched=s.score(v,model.score(Z[k],1),q,t),full=s.score(u,model.score(A[k],1),j,t),normal=normal(test,model,k,t))
    observed=results["joint"]["matched"]["auc"];rng=np.random.default_rng(890);null=[]
    for _ in range(128):
        yp=y.copy()
        for pair in np.unique(g):
            ix=np.flatnonzero(g==pair);yp[ix]=rng.permutation(yp[ix])
        null.append(binary(v,Probe().fit(X["joint"],yp,p).score(Z["joint"],1),q)["auc"])
    q95=float(np.quantile(null,.95));control=max(results[k]["matched"]["auc"] for k in ("precue","posterior","frontal","timing","hf"))
    return dict(version="8.9.0",source=d.d.SOURCE,fit_people=list(d.FIT),fresh_people=list(d.FRESH),fit_pairs=len(y)//2,fresh_pairs=len(v)//2,eligible=sum(len(r[2]) for r in test),full_nogo=len(u),full_withhold=int(u.sum()),records=[r[3] for r in test],arms=results,permutation=dict(n=len(null),q95=q95,p=(1+sum(k>=observed for k in null))/(len(null)+1)),beats_controls=bool(observed>max(.5,control,q95)),phases=response_phases(test),voluntary_cancel_admitted=False,operational=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fit",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.fit,a.fresh),indent=2)+"\n")
