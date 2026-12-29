"""Frozen last-cohort chronology audit. Cued withholding is not voluntary cancellation."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import cancellation_decomposition as v89
from . import suppression_evidence as s
from .intent_stage import Probe,binary
FIT=tuple(range(13,37));FRESH=tuple(range(37,51))
CALIPER=12

def nearest_pairs(meta,caliper=CALIPER):
    """Maximize matched same-block cardinality, then minimize order distance.
    Dummy columns allow unmatched positives; no outcome-feature or RT fitting.
    """
    if type(caliper) is not int or caliper<1:raise ValueError("caliper")
    a=np.asarray(meta);pairs=[]
    for block in (1,2):
        pos=np.flatnonzero((a[:,0]==block)&(a[:,1]==1)&(a[:,2]==0))
        neg=np.flatnonzero((a[:,0]==block)&(a[:,1]==1)&(a[:,2]==1))
        if not len(pos) or not len(neg):continue
        cost=np.abs(a[pos,4,None]-a[neg,4])
        # One unmatched penalty dominates total feasible order distance,
        # making cardinality before total cost explicit.
        penalty=(min(len(pos),len(neg))+1)*(caliper+1)
        matrix=np.c_[np.where(cost<=caliper,cost,3*penalty),np.full((len(pos),len(pos)),penalty)]
        r,c=linear_sum_assignment(matrix)
        for i,j in zip(r,c):
            if j<len(neg) and cost[i,j]<=caliper:pairs.append((int(pos[i]),int(neg[j])))
    return np.asarray(pairs,dtype=int).reshape(-1,2)

def greedy_pairs(a):
    pairs=[]
    for block in (1,2):
        pos=np.flatnonzero((a[:,0]==block)&(a[:,1]==1)&(a[:,2]==0))
        neg=set(np.flatnonzero((a[:,0]==block)&(a[:,1]==1)&(a[:,2]==1)))
        for i in pos:
            if not neg:break
            j=min(neg,key=lambda k:(abs(a[i,4]-a[k,4]),k));neg.remove(j);pairs.append((i,j))
    return np.asarray(pairs,int).reshape(-1,2)

def pool(data,method):
    rows=[];dist=[]
    for p,X,a,*_ in data:
        pair=nearest_pairs(a) if method=="local" else greedy_pairs(a)
        if len(pair):
            idx=pair.ravel();gap=a[pair[:,0],4]-a[pair[:,1],4]
            dist.extend(gap.tolist())
            rows.append(({k:v[idx] for k,v in X.items()},np.tile([1,0],len(pair)),np.full(len(idx),p),np.array([f"{p}:{i}" for i in np.repeat(np.arange(len(pair)),2)])))
    if not rows:raise ValueError("no matched pairs")
    return {k:np.concatenate([r[0][k] for r in rows]) for k in rows[0][0]},*[np.concatenate([r[j] for r in rows]) for j in (1,2,3)],dict(pairs=len(dist),mean_abs=float(np.mean(np.abs(dist))),median_abs=float(np.median(np.abs(dist))),mean_signed=float(np.mean(dist)),max_abs=float(np.max(np.abs(dist))))

def paired_rank(y,score,p,g):
    rows=[]
    for person in np.unique(p):
        d=[]
        for pair in np.unique(g[p==person]):
            ix=np.flatnonzero(g==pair)
            if len(ix)!=2 or set(y[ix])!={0,1}:raise ValueError("pair")
            z=score[ix[y[ix]==1]][0]-score[ix[y[ix]==0]][0]
            d.append(float(z>0)+.5*float(z==0))
        if d:rows.append(dict(person=int(person),pairs=len(d),accuracy=float(np.mean(d))))
    return dict(macro=float(np.mean([x["accuracy"] for x in rows])),per_person=rows)

def run(prior,fresh):
    prior=Path(prior);train=v89.read(prior/"fit",tuple(range(13,25)))+v89.read(prior/"fresh",tuple(range(25,37)))
    test=v89.read(fresh,FRESH)
    hashes=[r[3]["hashes"]["_eeg.eeg"] for r in train+test]
    if len(set(hashes))!=len(hashes):raise ValueError("recording duplication")
    A,u,j,_=v89.pool(test,False)
    results={}
    for method in ("greedy","local"):
        X,y,p,g,md=pool(train,method);Z,v,q,h,hd=pool(test,method)
        if set(p)&set(q) or not s.adequate(y,p) or not s.adequate(v,q):raise ValueError("independent support")
        arms={}
        for k in ("joint","slow","beta_long","beta_short","precue","posterior","frontal","timing","hf"):
            model=Probe().fit(X[k],y,p);t=s.threshold(X[k],y,p)
            scores=model.score(Z[k],1)
            arms[k]=dict(matched=s.score(v,scores,q,t),paired=paired_rank(v,scores,q,h),full=s.score(u,model.score(A[k],1),j,t),normal=v89.normal(test,model,k,t))
        rng=np.random.default_rng(900);null=[];observed=arms["joint"]["paired"]["macro"]
        # Fit-label flips only inside fixed training pairs; held identity and
        # exact matching remain frozen. Pair rank avoids between-pair levels.
        for _ in range(128):
            yp=y.copy()
            for pair in np.unique(g):
                ix=np.flatnonzero(g==pair);yp[ix]=rng.permutation(yp[ix])
            scores=Probe().fit(X["joint"],yp,p).score(Z["joint"],1)
            null.append(paired_rank(v,scores,q,h)["macro"])
        q95=float(np.quantile(null,.95))
        controls=[arms[k]["paired"]["macro"] for k in ("precue","posterior","frontal","timing","hf")]
        results[method]=dict(fit_matching=md,held_matching=hd,arms=arms,paired_permutation=dict(n=len(null),q95=q95,p=(1+sum(k>=observed for k in null))/(len(null)+1)),beats_all_controls=bool(observed>max([.5,q95]+controls)))
    return dict(version="9.0.0",source="nm001799/v1.0.3",fit_people=list(FIT),fresh_people=list(FRESH),eligible=sum(len(r[2]) for r in test),full_nogo=len(u),withhold=int(u.sum()),records=[r[3] for r in test],
        caliper_trials=CALIPER,methods=results,response_phases=v89.response_phases(test),voluntary_cancel_admitted=False,operational=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",type=Path,required=True);p.add_argument("--fresh",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.prior,a.fresh),indent=2)+"\n")
