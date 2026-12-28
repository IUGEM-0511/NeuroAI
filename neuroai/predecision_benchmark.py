"""Frozen participant-held retrospective diagnostics, not device validation."""
import argparse,json
from pathlib import Path
import numpy as np
from . import predecision as s,predecision_data as d,predecision_emg as e
from .intent_stage import Probe,binary
from .independent_intent_benchmark import write

POLICY=dict(version="8.3.0",go_fit=d.FIT,go_held=d.HELD,emg_fit=e.FIT,emg_held=e.HELD,
    choices="New Go/NoGo participants chosen by increasing available ID before EEG; raw nominal EMG IDs 1–8, set A only, fixed hand open/close. No replacement on results.",
    guard="500ms local EEG windows end 400/200ms before physical button or same-run target+matched reaction-time pseudobutton. No full-record acausal filtering performed by extractor.",
    features="central Mu/Beta, spatial contrasts and local signed slope; frontal-parietal, EOG/HF, matched metadata and within-pair training label permutation controls",
    emg="detected sustained three-block robust derivative-energy burst after 2s quiet; 512ms EEG windows end 1200/200ms before EMG proxy; no EMG in EEG candidate",
    gate="offline evidence only; do not interpret external target/EMG activity as consent or an independently annotated final decision; no operational promotion")

def rows(records,fit):
    c=[];k=[];p=[];r=[];prec=[];label=[];person=[];run=[];pair=[];mt=[]
    for pid,rid,x,m in records:
        if pid not in fit:continue
        c.extend(x["cue"]);k.extend(x["condition"]);p.extend([pid]*len(x["cue"]));r.extend([rid]*len(x["cue"]))
        prec.extend(x["pre"]);label.extend(x["pair_label"]);person.extend([pid]*len(x["pre"]));run.extend([rid]*len(x["pre"]))
        pair.extend([f"{pid}:{rid}:{i}" for i in x["pair"]]);mt.extend(np.c_[x["rt"],x["delay"],x["pair_trial"],np.full(len(x["rt"]),rid)])
    return dict(cue=np.asarray(c),k=np.asarray(k),p=np.asarray(p),run=np.asarray(r),pre=np.asarray(prec),y=(np.asarray(label)=="go").astype(int),
                person=np.asarray(person),pair_run=np.asarray(run),pair=np.asarray(pair),meta=np.asarray(mt))

def contrast(a,b,key,labels,phase,delta=False):
    tr=np.isin(a["k"],labels);te=np.isin(b["k"],labels)
    y=(a["k"][tr]==labels[0]).astype(int);v=(b["k"][te]==labels[0]).astype(int)
    ff=lambda z: key(z["cue"][:,phase])-key(z["cue"][:,0]) if delta else key(z["cue"][:,phase])
    return s.evaluate(ff(a)[tr],ff(b)[te],y,v,a["p"][tr],b["p"][te])[0]

def go_analysis(a,b):
    y,v,p,q=a["y"],b["y"],a["person"],b["person"]
    arms={}
    for phase,offset in enumerate((400,200)):
        for k,fn in (("central",s.central),("peripheral",s.peripheral),("eog_hf",s.artifact)):
            arms[f"{k}_{offset}"]=s.evaluate(fn(a["pre"][:,phase]),fn(b["pre"][:,phase]),y,v,p,q)[0]
    x=s.central(a["pre"][:,1])-s.central(a["pre"][:,0]);z=s.central(b["pre"][:,1])-s.central(b["pre"][:,0])
    arms["central_increment"],head=s.evaluate(x,z,y,v,p,q)
    arms["metadata"]=s.evaluate(a["meta"],b["meta"],y,v,p,q)[0]
    for i,k in enumerate(("reaction_time","target_delay","trial_order","run")):
        arms["metadata_"+k]=s.evaluate(a["meta"][:,i:i+1],b["meta"][:,i:i+1],y,v,p,q)[0]
    perm=s.matched_permutation(x,z,y,v,p,q,a["pair"])
    # Fixed held-out false-accept audit: .5 default, not calibrated risk.
    scores=head.score(z,1)
    counts=dict(go_accepted=int(((scores>=.5)&(v==1)).sum()),go_total=int((v==1).sum()),nogo_accepted=int(((scores>=.5)&(v==0)).sum()),nogo_total=int((v==0).sum()))
    cue={}
    for labels,name in ((["go","nogo"],"future_go_vs_nogo"),(["cue_only","passive"],"active_cue_only_vs_passive")):
        cue[name]={}
        for phase in (0,1):
            for k,fn in (("central",s.central),("peripheral",s.peripheral),("eog_hf",s.artifact)):
                cue[name][f"{k}_{phase}"]=contrast(a,b,fn,labels,phase)
        cue[name]["central_increment"]=contrast(a,b,s.central,labels,1,True)
    # Audit whether prebutton windows even include samples after the distinct target tone.
    timing={str(ms):int((b["meta"][:,0]>ms*d.FS/1000).sum()) for ms in (400,200)}
    return dict(arms=arms,permutation=perm,held_point5=counts,cue=cue,posttarget_window_ends=timing,
        fit_trials=len(a["cue"]),held_trials=len(b["cue"]),fit_paired_windows=len(y),held_paired_windows=len(v),
        fit_conditions={str(k):int((a["k"]==k).sum()) for k in set(a["k"])},
        held_conditions={str(k):int((b["k"]==k).sum()) for k in set(b["k"])},
        gate=s.gate(arms["central_increment"]["auc"],[arms["peripheral_200"]["auc"],arms["eog_hf_200"]["auc"],arms["metadata"]["auc"],perm["q95"]],False,False,False))

def emg_analysis(records):
    counts={str(p):len(x["onset"]) for p,x,m in records}
    def prep(ids):
        # Pair-specific early reference subtraction is only computed on later
        # window; absolute spectral models audited separately. Units unknown.
        blocks=[(p,x["windows"]) for p,x,m in records if p in ids and len(x["onset"])]
        if not blocks:return np.empty((0,13,5)),np.empty(0,int),np.empty(0,int)
        return np.concatenate([w.reshape(-1,13,5) for p,w in blocks]),np.concatenate([np.tile([0,1],len(w)) for p,w in blocks]),np.concatenate([np.full(2*len(w),p) for p,w in blocks])
    a,y,p=prep(e.FIT);b,v,q=prep(e.HELD)
    out=dict(counts=counts,fit_pairs=len(y)//2,held_pairs=len(v)//2,eligible_fit_people=len(set(p)),eligible_held_people=len(set(q)),
             no_independent_onset_ground_truth=True,admitted=False)
    if len(set(p))>=2 and len(set(q))>=1 and len(y)>=6:
        for name,idx in (("rhythm",slice(1,4)),("high_frequency",slice(4,5))):
            # Normalize channel spectra across scalp, reducing arbitrary unit sensitivity.
            ff=lambda t:(t[:,:,idx]-t[:,:,idx].mean(1,keepdims=True)).reshape(len(t),-1)
            out[name]=s.evaluate(ff(a),ff(b),y,v,p,q)[0]
    else:out["reason"]="insufficient separated EMG bursts"
    def audit(ids):
        xs=[(p,x) for p,x,m in records if p in ids]
        return np.concatenate([x["audit"] for p,x in xs]),np.concatenate([x["audit_y"] for p,x in xs]),np.concatenate([np.full(len(x["audit_y"]),p) for p,x in xs])
    a,y,p=audit(e.FIT);b,v,q=audit(e.HELD)
    concurrent=dict(fit_windows=len(y),held_windows=len(v),label="within-record high vs low physical EMG derivative-energy quartiles; offline, not pre-onset")
    for name,idx in (("rhythm",slice(1,4)),("high_frequency",slice(4,5))):
        ff=lambda t:(t[:,:,idx]-t[:,:,idx].mean(1,keepdims=True)).reshape(len(t),-1)
        concurrent[name]=s.evaluate(ff(a),ff(b),y,v,p,q)[0]
    out["concurrent_artifact_audit"]=concurrent
    return out

def main(out,root,emg_root):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);write(out/"freeze.json",POLICY)
    records=d.load(root);a,b=rows(records,d.FIT),rows(records,d.HELD)
    go=go_analysis(a,b)
    emg_records=e.load(emg_root)
    result=dict(policy=POLICY,go=go,emg=emg_analysis(emg_records),operational_promotion=False,
                sources=[m for p,r,x,m in records]+[m for p,x,m in emg_records])
    write(out/"report.json",result)
    print(json.dumps(dict(go={k:v for k,v in go.items() if k not in ("arms","cue")},arms={k:v["auc"] for k,v in go["arms"].items()},cue={k:{z:v["auc"] for z,v in a.items()} for k,a in go["cue"].items()},emg=result["emg"]),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v8.3.0"));p.add_argument("--root",type=Path,default=d.ROOT);p.add_argument("--emg-root",type=Path,default=e.ROOT)
    a=p.parse_args();main(a.out,a.root,a.emg_root)
