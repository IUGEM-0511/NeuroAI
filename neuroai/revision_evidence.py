"""Independent offline revision-proxy audit; never grants command authority."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score,confusion_matrix
from .intent_stage import Probe,binary
from .revision_evidence_data import FIT,HELD,SOURCE,parse,verified

def load(root):
    rows=[]
    for f in sorted(Path(root).glob("sub-*.npz")):
        m=json.loads(f.with_suffix(".json").read_text())
        if m["source"]!=SOURCE or m["person"] not in FIT+HELD or f.stem!=f"sub-{m['person']:02d}":raise ValueError("subject identity")
        with np.load(f,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        for k,n,classes in (("p",2,[0,1]),("s",3,[0,1,2])):
            x,c,y,g=(a[k+i] for i in "xcyg")
            if x.shape!=(len(y),25) or c.shape!=(len(y),6) or g.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(c).all() or not np.isin(y,classes).all():raise ValueError("shape")
            for group in np.unique(g):
                q=g==group
                if q.sum()!=n or sorted(y[q])!=classes:raise ValueError("pair/triple integrity")
        rows.append((m,a))
    if len({m["person"] for m,a in rows})!=len(rows):raise ValueError("duplicate subject")
    return rows

def pool(rows,ids,key):
    a={}
    for m,row in rows:
        if m["person"] not in ids:continue
        y=row[key+"y"];d={k:row[key+k] for k in "xcy"}
        d["p"]=np.full(len(y),m["person"]);d["g"]=np.array([f"{m['person']}:{g}" for g in row[key+"g"]],dtype=str)
        for k,v in d.items():a.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in a.items()}

def adequate(y,p,classes):
    return sum(all(np.sum((p==i)&(y==c))>=3 for c in classes) for i in np.unique(p))>=2

def evaluate(a,b,x,z,y,key):
    classes=[0,1] if key=="p" else [0,1,2]
    if not adequate(y,a["p"],classes) or not adequate(b["y"],b["p"],classes):return dict(metric=None,reason="insufficient class support")
    h=Probe().fit(x,y,a["p"])
    if key=="p":
        r=binary(b["y"],h.score(z,1),b["p"]);return dict(metric=r["auc"],**r)
    pred=h.classes[h.prob(z).argmax(1)];per=[]
    for p in np.unique(b["p"]):
        q=b["p"]==p
        if min((b["y"][q]==c).sum() for c in classes)>=3:
            per.append(dict(person=int(p),balanced_accuracy=float(balanced_accuracy_score(b["y"][q],pred[q]))))
    return dict(metric=float(np.mean([r["balanced_accuracy"] for r in per])),people=len(per),per_person=per,confusion=confusion_matrix(b["y"],pred,labels=classes).tolist())

def audit(rows,key):
    a,b=pool(rows,FIT,key),pool(rows,HELD,key)
    if not a or not b:return dict(reason="missing fit/held data")
    if set(a["p"])&set(b["p"]):raise ValueError("participant overlap")
    def arms(v):
        return dict(hga=v["x"][:,:15],absolute=v["x"][:,:5],relative=v["x"][:,5:10],slope=v["x"][:,10:15],prestim=v["x"][:,15:20],dispersion=v["x"][:,20:25],timing=v["c"],order=v["c"][:,:1])
    x,z=arms(a),arms(b)
    results={k:evaluate(a,b,x[k],z[k],a["y"],key) for k in x}
    rng=np.random.default_rng(860);groups=[np.flatnonzero(a["g"]==g) for g in np.unique(a["g"])];perm=[]
    for _ in range(64):
        y=a["y"].copy()
        for ix in groups:y[ix]=rng.permutation(y[ix])
        r=evaluate(a,b,x["hga"],z["hga"],y,key)
        if r["metric"] is not None:perm.append(r["metric"])
    r=results["hga"]["metric"];q95=float(np.quantile(perm,.95)) if perm else None
    controls=[results[k]["metric"] for k in ("prestim","timing","order")]
    return dict(fit_n=len(a["y"]),held_n=len(b["y"]),fit_people=len(set(a["p"])),held_people=len(set(b["p"])),arms=results,permutation=dict(n=len(perm),q95=q95,p=(1+sum(v>=r for v in perm))/(len(perm)+1) if perm and r is not None else None),beats_all_controls=bool(r is not None and q95 is not None and all(q is not None and r>q for q in controls+[q95])),voluntary_veto_admitted=False)

def timing_audit(meta,manifest):
    """Hypothetical wait from initial mouse motion, not a consent/stop deadline."""
    train=[];test=[];people=[];excluded=0
    for r in manifest:
        if not r["path"].endswith("_beh.csv"):continue
        f=Path(meta)/r["path"];verified(f,r);rows,e=parse(f);excluded+=e
        p=int(f.name.split("_")[0].split("-")[1]);split=int(len(rows)*.6)
        a,b=rows[:split],rows[split:];history=[1000*(r.change-r.move) for r in a if r.label]
        train.extend(history)
        # No actual confirmation; use measured initial movement as proxy time zero.
        test.extend((p,1000*(r.change-r.move) if r.label else None) for r in b)
        people.append(dict(person=p,train_trials=len(a),held_trials=len(b),train_changes=len(history),held_changes=sum(r.label for r in b),historical_q90=float(np.quantile(history,.9)) if len(history)>=5 else None))
    historical={r["person"]:r["historical_q90"] for r in people}
    def policy(v,p):
        if v!="personal":return v
        q=historical[p]
        return int(np.clip(np.ceil((q+250)/50)*50,300,2000)) if q is not None else 1000
    table=[]
    for v in (300,500,750,1000,1500,2000,"personal"):
        for delay in (0,100,250,500):
            changes=[(p,x) for p,x in test if x is not None];stable=[p for p,x in test if x is None]
            late=sum(x+delay>policy(v,p) for p,x in changes)
            table.append(dict(policy=v,delay_ms=delay,held_changes=len(changes),late=late,miss_rate=late/len(changes) if changes else None,
                              miss_rate_with_independent_10pct_dropout=(late+.1*(len(changes)-late))/len(changes) if changes else None,
                              stable_mean_wait_ms=float(np.mean([policy(v,p) for p in stable])) if stable else None))
    return dict(people=people,excluded=excluded,train_trials=sum(r["train_trials"] for r in people),held_trials=len(test),held_changes=sum(x is not None for _,x in test),train_changes=len(train),policy="first 60% chronological within one session; q90 + 250ms, 300–2000ms cap, >=5 historical revisions or 1000ms fallback; no cross-date or true consent",table=table)

def run(root,meta,manifest):
    rows=load(root);m=json.loads(Path(manifest).read_text())
    return dict(version="8.6.0",source=SOURCE,records=[r for r,a in rows],planned_people=list(FIT+HELD),cohort_complete=set(r["person"] for r,a in rows)==set(FIT+HELD),timing=timing_audit(meta,m),revision=audit(rows,"p"),stages=audit(rows,"s"),admission=dict(voluntary_motor_cancellation=False,scalp_eeg=False,synchronized_emg=False,causal_online_signal=False,independent_date=False,operational_promotion=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--meta",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(run(a.root,a.meta,a.manifest),indent=2)+"\n")
