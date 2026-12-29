"""Held-person scalp EEG cue-withholding and slow-response diagnostics.
Separate cross-date movement-only stress test, not true cancellation recall.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .intent_stage import Probe,binary
from .suppression_evidence_data import FIT,HELD,SOURCE,NAMES

def arms(x,meta):
    post=x[:,1];pre=x[:,0];d=post-pre
    return dict(relative=d[:,:9,0:3].reshape(len(x),-1),theta=d[:,6:9,0],mu=d[:,:6,1],beta=d[:,:6,2],
                absolute=post[:,:9,:3].reshape(len(x),-1),precue=pre[:,:9,:3].reshape(len(x),-1),
                posterior=d[:,9:,:3].reshape(len(x),-1),hf=d[:,:9,3],timing=meta[:,[0,4]])

def load(root):
    data=[]
    for p in FIT+HELD:
        f=Path(root)/f"sub-{p:03d}.npz";m=json.loads(f.with_suffix(".json").read_text())
        if m["person"]!=p or m["source"]!=SOURCE:raise ValueError("provenance")
        with np.load(f,allow_pickle=False) as z:x=z["x"];a=z["meta"]
        if x.shape!=(len(a),2,len(NAMES),4) or a.shape!=(len(x),5) or not np.isfinite(x).all() or not np.isfinite(a).all() or not np.isin(a[:,1:3],(0,1)).all() or not np.isin(a[:,0],(1,2)).all():raise ValueError("shape")
        data.append((p,x,a,m))
    return data

def pool(data,ids,kind,matched=True):
    out=[]
    for p,x,a,m in data:
        if p not in ids:continue
        if kind=="withhold":q=a[:,1]==1;y=(1-a[:,2]).astype(int)
        elif kind=="slow":q=(a[:,1]==0)&(a[:,2]==1)&((a[:,3]<=.35)|(a[:,3]>=.45));y=(a[:,3]>=.45).astype(int)
        else:raise ValueError("kind")
        idx=np.flatnonzero(q)
        if matched:
            pairs=[]
            for b in (1,2):
                pos=[i for i in idx if y[i] and a[i,0]==b];neg={i for i in idx if not y[i] and a[i,0]==b}
                for i in pos:
                    if not neg:break
                    j=min(neg,key=lambda k:(abs(a[i,4]-a[k,4]),k));neg.remove(j);pairs.extend([i,j])
            idx=np.asarray(pairs,int);group=np.arange(len(idx))//2
        else:group=np.arange(len(idx))
        if len(idx):
            out.append((x[idx],y[idx],a[idx],np.full(len(idx),p),np.array([f"{p}:{k}" for k in group])))
    if not out:raise ValueError("no eligible samples")
    return [np.concatenate(v) for v in zip(*out)]

def score(y,s,p,t):
    r=binary(y,s,p);eligible=[q["person"] for q in r["per_person"]];rows=[]
    for i in eligible:
        a=(p==i);v=y[a];z=s[a];rows.append(dict(person=i,positive=int((v==1).sum()),negative=int((v==0).sum()),miss=float((z[v==1]<t).mean()),false_veto=float((z[v==0]>=t).mean())))
    return dict(auc=r["auc"],people=len(rows),miss=float(np.mean([v["miss"] for v in rows])) if rows else None,false_veto=float(np.mean([v["false_veto"] for v in rows])) if rows else None,per_person=rows,threshold=t)

def adequate(y,p):
    return sum(all(np.sum((p==i)&(y==c))>=3 for c in (0,1)) for i in np.unique(p))>=2

def threshold(x,y,p):
    ss=np.full(len(y),np.nan)
    for i in np.unique(p):
        q=p!=i
        if len(np.unique(y[q]))!=2:raise ValueError("training split")
        ss[~q]=Probe().fit(x[q],y[q],p[q]).score(x[~q],1)
    if not np.isfinite(ss).all():raise ValueError("training predictions")
    return float(np.quantile(ss[y==1],.1)) # exploratory high-recall operating point

def audit(data,kind):
    x,y,a,p,g=pool(data,FIT,kind);z,v,b,q,h=pool(data,HELD,kind)
    if set(p)&set(q):raise ValueError("person leakage")
    if not adequate(y,p) or not adequate(v,q):return dict(reason="insufficient class support"),None,None
    X,Z=arms(x,a),arms(z,b)
    results={}
    for key in X:
        clf=Probe().fit(X[key],y,p);s=clf.score(Z[key],1);results[key]=score(v,s,q,.5)
    model=Probe().fit(X["relative"],y,p);t=threshold(X["relative"],y,p)
    allx,ally,allmeta,allp,_=pool(data,HELD,kind,False)
    pred=model.score(arms(allx,allmeta)["relative"],1)
    r=results["relative"]["auc"];rng=np.random.default_rng(870);perm=[]
    for _ in range(64):
        yr=y.copy()
        for k in np.unique(g):
            ix=np.flatnonzero(g==k);yr[ix]=rng.permutation(yr[ix])
        ss=Probe().fit(X["relative"],yr,p).score(Z["relative"],1);perm.append(binary(v,ss,q)["auc"])
    q95=float(np.quantile(perm,.95));controls=[results[k]["auc"] for k in ("precue","posterior","hf","timing")]
    return dict(fit_pairs=len(y)//2,held_pairs=len(v)//2,fit_people=len(set(p)),held_people=len(set(q)),arms=results,permutation=dict(n=len(perm),q95=q95,p=(1+sum(k>=r for k in perm))/(len(perm)+1)),
                 beats_all_controls=bool(r>max(controls+[q95])),held_all_count=len(ally),held_all_positive=int(ally.sum()),held_all_at_half=score(ally,pred,allp,.5),held_all_at_fit_threshold=score(ally,pred,allp,t),voluntary_veto_admitted=False),model,t

def movement(root,model,t):
    rows=[]
    for f in sorted(Path(root).glob("*.npz")):
        m=json.loads(f.with_suffix(".json").read_text())
        with np.load(f,allow_pickle=False) as z:x=z["x"]
        if m["eligible"]!=len(x):raise ValueError("count")
        if len(x):s=model.score(arms(x,np.zeros((len(x),5)))["relative"],1)
        else:s=np.zeros(0)
        rows.append(dict(person=m["person"],day=m["day"],date=m["date"],n=len(x),veto_half=int((s>=.5).sum()),veto_fit=int((s>=t).sum())))
    out=[]
    for person in sorted({r["person"] for r in rows}):
        pp=[r for r in rows if r["person"]==person];dates=[{r["date"] for r in pp if r["day"]==d} for d in (1,2)]
        if any(len(d)!=1 for d in dates) or dates[0]==dates[1]:raise ValueError("native independent date")
        for d in (1,2):
            aa=[r for r in pp if r["day"]==d];n=sum(r["n"] for r in aa);h=sum(r["veto_half"] for r in aa);v=sum(r["veto_fit"] for r in aa)
            out.append(dict(person=person,day=d,n=n,veto_half=h,veto_fit=v))
    summary=[]
    for d in (1,2):
        aa=[r for r in out if r["day"]==d and r["n"]]
        summary.append(dict(day=d,people=len(aa),n=sum(r["n"] for r in aa),false_veto_half=float(np.mean([r["veto_half"]/r["n"] for r in aa])),false_veto_fit=float(np.mean([r["veto_fit"]/r["n"] for r in aa]))))
    return dict(per_date=summary,per_person_date=out,scope="outside-domain actual movement preparation windows, no cancellation labels")

def duplicate_audit(manifest):
    by={r["path"]:r for r in manifest};pairs=[]
    for r in manifest:
        if "ses-02" in r["path"] and r["path"].endswith("_events.tsv"):
            a=by.get(r["path"].replace("ses-02","ses-01"))
            if a:pairs.append(a["checksum"]==r["checksum"])
    return dict(paired_event_tables=len(pairs),exact_event_checksum_matches=sum(pairs),admit_independent_date=False)

def run(root,movement_root,manifest):
    data=load(root);r,model,t=audit(data,"withhold");slow,_,_=audit(data,"slow")
    return dict(version="8.7.0",source=SOURCE,records=[m for p,x,a,m in data],withhold=r,slow_response=slow,movement=movement(movement_root,model,t) if model is not None else None,duplicate_date=duplicate_audit(manifest),admission=dict(voluntary_cancel=False,subjective_hesitation=False,direction_revision=False,true_cross_date_cancel=False,operational=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--movement",type=Path,required=True);p.add_argument("--date-audit-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.root,a.movement,json.loads(a.date_audit_manifest.read_text())),indent=2)+"\n")
