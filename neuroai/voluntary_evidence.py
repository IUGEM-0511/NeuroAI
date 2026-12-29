"""Research-only disjoint-date and disjoint-person evidence audit."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from .intent_stage import Probe,binary
from .voluntary_evidence_data import FIT,HELD,DURATION,ROOT,SOURCE

def load(root):
    records=[]
    for f in sorted(Path(root).glob("*.npz")):
        m=json.loads(f.with_suffix(".json").read_text())
        if m["source"]!=SOURCE or m["person"] not in FIT+HELD or m["day"] not in (1,2):raise ValueError("record identity")
        with np.load(f,allow_pickle=False) as z:x={k:z[k] for k in z.files}
        n=m["eligible"];k=m["pairs"]*2;d=len(m.get("durations",DURATION))
        if x["x"].shape!=(n,d,16,9) or x["ref"].shape!=x["x"].shape or x["pair_x"].shape!=(k,d,16,9) or x["pair_ref"].shape!=x["pair_x"].shape or x["pair_accelerometer"].shape!=(k,d):raise ValueError("record shape")
        if any(not np.isfinite(v).all() for v in x.values()) or not np.isin(x["target"],[1,2,3,4]).all() or len(set(x["order"]))!=n or len(set(x["pair_order"]))!=k:raise ValueError("record contents")
        for i in range(0,k,2):
            if list(x["pair_y"][i:i+2])!=[1,0] or np.ptp(x["pair_target"][i:i+2]) or np.ptp(x["pair_anchor"][i:i+2]) or x["pair_onset"][i+1]-x["pair_onset"][i]<125:raise ValueError("pair identity")
        records.append((m,x))
    for p in FIT+HELD:
        dates=[]
        for d in (1,2):
            m=[m for m,x in records if (m["person"],m["day"])==(p,d)]
            if len(m)!=3 or len({r["stem"] for r in m})!=3 or len({r["date"] for r in m})!=1:raise ValueError("session support")
            dates.append(m[0]["date"])
        if dates[0]>=dates[1]:raise ValueError("date separation")
    if len({(m.get("quiet_policy","strict"),tuple(m.get("durations",DURATION))) for m,x in records})!=1:raise ValueError("mixed eligibility")
    return records

def pooled(records,ids,day,paired):
    out={}
    keys=("x","ref","target","order","anchor","y","accelerometer") if paired else ("x","ref","target","order","latency")
    for m,x in records:
        if m["person"] not in ids or m["day"]!=day:continue
        prefix="pair_" if paired else ""
        values={k:x[prefix+k] for k in keys};n=len(values["x"])
        values["person"]=np.full(n,m["person"])
        values["run"]=np.full(n,int(m["stem"].rsplit("-",1)[-1]))
        if paired:values["pair"]=np.array([f'{m["stem"]}:{i//2}' for i in range(n)])
        for k,v in values.items():out.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in out.items()}

def flatten(x):return x.reshape(len(x),int(np.prod(x.shape[1:])))
def feature(x,mode):
    c=x[:,:6]
    if mode=="rp":return flatten(c[:,:,:4])
    if mode=="rhythm":
        b=c[:,:,4:7];return np.c_[flatten(b),b[:,0]-b[:,1],b[:,2]-b[:,3],b[:,4]-b[:,5]]
    if mode=="combined":return np.c_[feature(x,"rp"),feature(x,"rhythm")]
    if mode=="peripheral":return flatten(x[:,6:12,:7])
    if mode=="ocular":return flatten(x[:,12:,:])
    if mode=="hf_amplitude":return flatten(x[:,:12,7:])
    raise ValueError("unknown mode")

def vectors(a,i,paired):
    x=a["x"][:,i];ref=a["ref"][:,i]
    r={k:feature(x,k) for k in ("rp","rhythm","combined","peripheral","ocular","hf_amplitude")}
    r["relative_combined"]=r["combined"]-feature(ref,"combined")
    r["precue"]=feature(ref,"combined")
    r["order"]=a["order"][:,None]
    if paired:
        r["matched_clock"]=a["anchor"][:,None]
        r["acceleration_audit"]=a["accelerometer"][:,i:i+1]
    else:r["clock_audit"]=np.c_[a["order"],a["latency"]]
    return r

def adequacy(y,p,classes):
    return sum(all(np.sum((p==i)&(y==c))>=3 for c in classes) for i in np.unique(p))>=2

def multiclass(y,prob,p,classes):
    rows=[]
    for pid in np.unique(p):
        q=(p==pid)&np.isfinite(prob).all(1);a=y[q]
        if not all(np.sum(a==c)>=3 for c in classes):continue
        b=np.asarray(classes)[np.argmax(prob[q],axis=1)]
        rows.append(dict(person=int(pid),balanced_accuracy=float(balanced_accuracy_score(a,b)),n=len(a)))
    return dict(people=len(rows),balanced_accuracy=float(np.mean([z["balanced_accuracy"] for z in rows])) if rows else None,per_person=rows)

def score(x,z,y,v,p,q,paired):
    classes=[0,1] if paired else [1,2,3,4]
    if not adequacy(y,p,classes) or not adequacy(v,q,classes):return {"metric":None,"reason":"insufficient independent class support"}
    h=Probe().fit(x,y,p)
    if paired:
        r=binary(v,h.score(z,1),q);r["metric"]=r["auc"]
    else:
        if not np.array_equal(h.classes,classes):raise ValueError("target classes")
        r=multiclass(v,h.prob(z),q,classes);r["metric"]=r["balanced_accuracy"]
    return r

def permutation(x,z,y,v,p,q,groups,paired,n=64):
    rng=np.random.default_rng(850);scores=[]
    unique=np.unique(groups)
    indexes=[np.flatnonzero(groups==g) for g in unique]
    if paired and any(len(i)!=2 or set(y[i])!={0,1} for i in indexes):raise ValueError("pair permutation")
    for _ in range(n):
        yy=y.copy()
        for i in indexes:yy[i]=rng.permutation(yy[i])
        r=score(x,z,yy,v,p,q,paired)
        if r["metric"] is not None:scores.append(r["metric"])
    return dict(n=len(scores),q95=float(np.quantile(scores,.95)) if scores else None,median=float(np.median(scores)) if scores else None)

def experiment(records,paired):
    a=pooled(records,FIT,1,paired);y=a["y" if paired else "target"];p=a["person"]
    results={}
    for name,ids,day in (("unseen_day1",HELD,1),("unseen_day2",HELD,2),("known_people_later_day",FIT,2)):
        b=pooled(records,ids,day,paired);v=b["y" if paired else "target"];q=b["person"]
        if day==1 and set(p)&set(q):raise ValueError("person overlap")
        modes={}
        for i,length in enumerate(records[0][0].get("durations",DURATION)):
            xx=vectors(a,i,paired);zz=vectors(b,i,paired)
            r={k:score(x,zz[k],y,v,p,q,paired) for k,x in xx.items()}
            groups=a["pair"] if paired else np.array([f"{p}:{r}" for p,r in zip(a["person"],a["run"])])
            perm=permutation(xx["combined"],zz["combined"],y,v,p,q,groups,paired)
            r["permutation"]=perm
            modes[str(length)]=r
        results[name]=dict(fit_samples=len(y),held_samples=len(v),durations=modes)
    return results

def voluntary_cancel_admission(*,independently_labeled=False,matched_conditions=False,independent_dates=False,controls_pass=False):
    checks=dict(independent_self_chosen_execute_cancel=independently_labeled,matched_conditions=matched_conditions,independent_dates=independent_dates,negative_controls_pass=controls_pass)
    return dict(checks=checks,admitted=all(v is True for v in checks.values()),operational_promotion=False)

def external_stop_comparator(root):
    """Re-fit a separate externally cued stop-success diagnostic using v8.4
    cached real data, not self-chosen veto. No outcome enters authorization."""
    from . import decision_stop_data as d,decision_evidence as old
    rows,_meta=d.load(root)
    out={}
    for phase,x in rows.items():
        train=np.isin(x["person"],d.FIT);test=np.isin(x["person"],d.HELD)
        y=1-x["y"] # positive = successful externally prompted stop
        features={
            "combined":old.combined(x["window"],slice(4,9)),
            "rhythm":old.rhythms(x["window"]),
            "rp_like":old.slow(x["window"],slice(4,9)),
            "precue":old.combined(x["reference"],slice(4,9)),
            "hf_amplitude":old.artifacts(x["window"]),
            "order":x["trial"][:,None]}
        out[str(phase)]={"fit_pairs":int(train.sum()//2),"held_pairs":int(test.sum()//2),"arms":{}}
        for k,z in features.items():
            r,_=old.evaluate(z[train],z[test],y[train],y[test],x["person"][train],x["person"][test])
            out[str(phase)]["arms"][k]=r
    return dict(label="external stop success, not voluntary cancellation",source=d.SOURCE,phases=out,admitted=False,operational_promotion=False)

def run(root=ROOT,stop_root=None):
    records=load(root)
    return dict(version="8.5.0",source=SOURCE,quiet_policy=records[0][0].get("quiet_policy","strict"),durations=records[0][0].get("durations",DURATION),policy=dict(
        fit_day=1,fit_rule="fixed fitting people, day one only; frozen windows, controls and thresholds",
        held_rule="unseen person day 1, unseen person day 2, known person different native date",
        preparation_proxy="same run/target and same cue-relative time; earlier versus later future kinematic onset",
        choice_proxy="four freely selected eventual target labels, actual movement; no subjective decision time",
        cancel="no valid voluntary cancel annotations; missing target excluded",
        features="past-only configured 0.5/1.5/3 second cohorts, 400ms kinematic guard; no physical EMG; no true readiness potential confirmation",
        authorization="separate virtual gate only; EEG cannot authorize"),
        counts=dict(people=len({m["person"] for m,x in records}),sessions=len({(m["person"],m["day"]) for m,x in records}),runs=len(records),
                    annotated=sum(m["annotated"] for m,x in records),eligible=sum(m["eligible"] for m,x in records),pairs=sum(m["pairs"] for m,x in records)),
        records=[m for m,x in records],preparation=experiment(records,True),target_choice=experiment(records,False),
        external_stop=external_stop_comparator(stop_root) if stop_root is not None else None,
        voluntary_cancel=voluntary_cancel_admission(),operational_promotion=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);p.add_argument("--output",type=Path,required=True);p.add_argument("--stop-root",type=Path);a=p.parse_args()
    r=run(a.root,a.stop_root);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2)+"\n")
