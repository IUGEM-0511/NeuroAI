"""Frozen held-participant v8.4 diagnostic suite; no command-policy change."""
import argparse,json
from pathlib import Path
import numpy as np
from . import decision_evidence as s,decision_evidence_data as d,decision_stop_data as stop

def arms(a,fit,held,metadata,means,peripheral,emg):
    y=a["y"];p=a["person"];tr=np.isin(p,fit);te=np.isin(p,held);v=y[te]
    if np.any(tr&te) or not np.all(tr|te):raise ValueError("partition")
    results={};confidence=None
    x=a["window"];r=a["reference"]
    features={"mu_beta":s.rhythms(x),"rp_like":s.slow(x,means),"combined":s.combined(x,means),
              "relative_combined":s.combined(x,means)-s.combined(r,means),
              "precue":s.combined(r,means),
              "peripheral":s.nuisance(x,means,peripheral),"high_frequency_amplitude":s.artifacts(x),
              "physical_emg_guard_audit":emg}
    features.update(metadata)
    for k,z in features.items():
        results[k],score=s.evaluate(z[tr],z[te],y[tr],v,p[tr],p[te])
        if k=="combined":confidence=score
    z=features["combined"]
    perm=s.permutation(z[tr],z[te],y[tr],v,p[tr],p[te],a["pair"][tr])
    counts=None if confidence is None else dict(positive_accepted=int(((confidence>=.5)&(v==1)).sum()),positive_total=int((v==1).sum()),negative_accepted=int(((confidence>=.5)&(v==0)).sum()),negative_total=int((v==0).sum()))
    return dict(fit_pairs=int(tr.sum()//2),held_pairs=int(te.sum()//2),fit_participants=len(set(p[tr])),held_participants=len(set(p[te])),
                arms=results,permutation=perm,held_point5=counts)

def stops(a):
    results={}
    for phase,x in a.items():
        md=np.c_[x["trial"],x["block"],x["ssd"],x["hand"]]
        meta={"metadata":md,"trial_order":md[:,:1],"ssd":md[:,2:3],"hand":md[:,3:4]}
        m=arms(x,stop.FIT,stop.HELD,meta,slice(4,9),slice(3,9),x["emg"])
        m["gate"]=s.gate(m["arms"]["combined"]["auc"],[m["arms"][k]["auc"] for k in ("precue","peripheral","high_frequency_amplitude","physical_emg_guard_audit","metadata","trial_order","ssd")]+[m["permutation"]["q95"]],same_stimulus=True,physical_emg=True,voluntary_labels=False,independent_date=False)
        results[str(phase)]=m
    return results

def prehension(x):
    results={}
    for prefix,name in (("","primary_250ms"),("sens_","exploratory_100ms")):
        a={k:x[prefix+k] for k in ("y","person","trial","block","anchor","pair","grip","reference","windows","emg")}
        a["pair"]=np.array([f"{p}:{i}" for p,i in zip(a["person"],a["pair"])])
        a["window"]=a["windows"][:,1]
        md=np.c_[a["trial"],a["block"],a["anchor"],(a["grip"]=="PG"),(a["grip"]=="UG")]
        results[name]=arms(a,d.FIT,d.HELD,{"metadata":md,"trial_order":md[:,:1]},slice(4,7),slice(8,12),a["emg"][:,1])
    w=x["progress"].reshape(-1,14,8)
    y=np.tile([0,1],len(x["progress"]));p=np.repeat(x["progress_person"],2)
    a=dict(y=y,person=p,pair=np.repeat(np.arange(len(x["progress"])),2),window=w,reference=np.repeat(x["progress_reference"],2,axis=0))
    # Same execution, early vs late; different cue clock, not a stop outcome.
    md=np.repeat(x["progress_latency"],2)[:,None]-np.tile(d.GUARDS,len(x["progress"]))[:,None]
    results["within_execution_progression"]=arms(a,d.FIT,d.HELD,{"cue_relative_time":md},slice(4,7),slice(8,12),x["progress_emg"].reshape(-1,13))
    return results

def run(root=d.ROOT):
    p,pm=d.load(root);z,zm=stop.load(root)
    return dict(version="8.4.0",stop_source=stop.SOURCE,prehension_source=d.VERSION,
                policy=dict(stop_label="externally prompted successful stop vs failed stop button response",stop_fit=stop.FIT,stop_held=stop.HELD,preh_fit=d.FIT,preh_held=d.HELD,
                    candidates="regularized independent local scalp RP-like and Mu/Beta probes only; no EMG or metadata enters candidate",
                    guard="500ms EEG ending -100/+75ms relative to stop, 100ms physical EMG guard; 600ms prehension ending 450/150ms pre measured onset",
                    limit="No independently labelled voluntary veto; no independent date; no authorization or command-path change."),
                stop_records=zm,prehension_records=pm,stopping=stops(z),prehension=prehension(p),operational_promotion=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=d.ROOT);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=run(a.root);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+"\n")
