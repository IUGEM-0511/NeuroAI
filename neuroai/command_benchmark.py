"""v0.6 aggregate-only command and transfer benchmark; all fitting uses 2a T."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score,accuracy_score,confusion_matrix
from .command_data import (download_dataset,runs,training_windows,binary_windows,epochs_at,stream_truth,
                           quality,A_IX,WINDOW,STEP,RATE,LABELS)
from .command_model import (describe,concat,sub,fit_hierarchy,predict_hierarchy,fit_binary,binary_probs,
                            choose_gate,CommandGate)


def safe_json(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {k:safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [safe_json(x) for x in obj]
    return obj


def write(path,value):
    Path(path).write_text(json.dumps(safe_json(value),indent=2,allow_nan=False)+"\n")


def metrics(y,p,g,classes):
    labels=np.arange(classes)
    subjects=[balanced_accuracy_score(y[g==s],p[g==s]) for s in sorted(set(g))
              if len(np.unique(y[g==s]))==classes]
    cm=confusion_matrix(y,p,labels=labels)
    return {"mean_subject_balanced_accuracy":float(np.mean(subjects)),
            "participant_count":len(subjects),"n_windows":int(len(y)),
            "pooled_accuracy":float(accuracy_score(y,p)),
            "pooled_balanced_accuracy":float(balanced_accuracy_score(y,p)),
            "confusion_matrix":cm.tolist(),
            "class_recall":(np.diag(cm)/np.maximum(cm.sum(1),1)).tolist()}


def wait_file(cache,kind,subject,session):
    p=Path(cache)/("bnci2"+kind)/f"{kind.upper()}{subject:02d}{session}.mat"
    for _ in range(240):
        if p.exists():return p
        time.sleep(2)
    raise RuntimeError(f"Data not available: {p.name}")


def prepare_a(path):
    fs=[];ys=[]
    for i,raw,starts,y,bad in runs(path,"a"):
        x,t=training_windows(raw,starts,y,bad)
        ok=quality(x)
        fs.append(describe(x[ok]));ys.append(t[ok])
    if len(fs)!=6:raise ValueError("Expected six task runs.")
    return fs,ys


def learn_a(cache):
    models={};val_a=[];val_i=[];val_y=[];total=0
    fbin=[];ybin=[];gbin=[]
    for s in range(1,10):
        path=wait_file(cache,"a",s,"T")
        f,y=prepare_a(path)
        training=concat(f[:-1]);labels=np.concatenate(y[:-1]);validation=f[-1]
        vmodel=fit_hierarchy(training,labels)
        _,a,i=predict_hierarchy(validation,vmodel)
        val_a.extend(a);val_i.extend(i);val_y.extend(y[-1])
        all_f=concat(f);all_y=np.concatenate(y)
        models[s]=fit_hierarchy(all_f,all_y);total+=len(all_y)
        x,yy,_,_=binary_windows(path,"a")
        fbin.append(describe(x,average_reference=False));ybin.extend(yy);gbin.extend([s]*len(yy))
        print("T calibration complete",s,"windows",len(all_y),flush=True)
    gate=choose_gate(np.array(val_a),np.array(val_i),np.array(val_y))
    f=concat(fbin);y=np.array(ybin);g=np.array(gbin)
    # Candidate choice: subject-disjoint inner split 1..6 vs 7..9 on source T.
    tr=g<=6;va=~tr;validation=[]
    for mode in ("spectral","covariance"):
        for c in (.03,.1,1.):
            m=fit_binary(sub(f,tr),y[tr],c,mode)
            p=binary_probs(sub(f,va),m).argmax(1)
            score=metrics(y[va],p,g[va],2)["mean_subject_balanced_accuracy"]
            validation.append({"mode":mode,"C":c,"mean_subject_balanced_accuracy":score})
    choice=max(validation,key=lambda q:q["mean_subject_balanced_accuracy"])
    binary=fit_binary(f,y,choice["C"],choice["mode"])
    return models,gate,binary,total,len(y),validation,choice


def score_a(cache,models,gate):
    ys=[];ps=[];gs=[];all_truth=[];all_valid=[];all_commands=[];all_candidates=[]
    demo=None
    for s in range(1,10):
        path=wait_file(cache,"a",s,"E")
        for rid,raw,starts,y,bad in runs(path,"a"):
            ends=np.arange(WINDOW,len(raw)+1,STEP)
            truth=stream_truth(ends,starts,y,bad)
            x=epochs_at(raw,ends,A_IX);ok=quality(x)
            probs=np.zeros((len(x),5));act=np.zeros(len(x));intent=np.zeros((len(x),4))
            for off in range(0,len(x),128):
                ix=np.arange(off,min(off+128,len(x)));ix=ix[ok[ix]]
                if len(ix):
                    probs[ix],act[ix],intent[ix]=predict_hierarchy(describe(x[ix]),models[s])
            gate_engine=CommandGate(gate["active"],gate["intent"])
            commands=np.array([gate_engine.step(a,i,bool(v)) for a,i,v in zip(act,intent,ok)])
            candidates=(act>=gate["active"])&(intent.max(1)>=gate["intent"])&ok
            valid=(truth>=0)&ok
            ys.extend(truth[valid]);ps.extend(probs[valid].argmax(1));gs.extend([s]*int(valid.sum()))
            all_truth.extend(truth);all_valid.extend(ok);all_commands.extend(commands);all_candidates.extend(candidates)
            if demo is None:
                # Private local replay; no individual outputs go into public files.
                demo={"kind":"recorded EEG replay","step_s":STEP/RATE,"events":[
                    {"t":float(e/RATE),"scores":p.tolist() if q else None,"command":int(c),"valid":bool(q)}
                    for e,p,c,q in zip(ends,probs,commands,ok)]}
        print("E stream evaluated",s,flush=True)
    truth=np.array(all_truth);commands=np.array(all_commands);valid=np.array(all_valid);candidate=np.array(all_candidates)
    idle=truth==0;active=truth>0;unknown=truth<0
    issued=commands>0
    active_issued=active&issued
    summary={"five_state":metrics(np.array(ys),np.array(ps),np.array(gs),5),
             "continuous_windows":int(len(truth)),"quality_rejected":int((~valid).sum()),
             "labeled_idle_windows":int(idle.sum()),"labeled_active_windows":int(active.sum()),
             "unscored_transition_or_artifact_windows":int(unknown.sum()),
             "idle_candidates":int((idle&candidate).sum()),"idle_command_events":int((idle&issued).sum()),
             "idle_candidate_rate":float(candidate[idle].mean()),"idle_command_window_rate":float(issued[idle].mean()),
             "active_command_events":int(active_issued.sum()),"active_correct_commands":int((active_issued&(commands==truth)).sum()),
             "active_window_command_rate":float(issued[active].mean()),
             "active_issued_accuracy":float((commands[active_issued]==truth[active_issued]).mean()) if active_issued.any() else None,
             "unscored_command_events":int((unknown&issued).sum()),
             "all_command_events":int(issued.sum())}
    return summary,demo


def score_b(cache,binary):
    # Model frozen before opening any 2b recording. No participant calibration.
    ys=[];ps=[];gs=[];ann=excluded=0
    for s in range(1,10):
        for session in "TE":
            path=wait_file(cache,"b",s,session)
            x,y,a,e=binary_windows(path,"b")
            p=binary_probs(describe(x,average_reference=False),binary).argmax(1)
            ys.extend(y);ps.extend(p);gs.extend([s]*len(y));ann+=a;excluded+=e
        print("Independent 2b evaluated",s,flush=True)
    return {"metrics":metrics(np.array(ys),np.array(ps),np.array(gs),2),
            "annotated_trials":ann,"excluded_trials":excluded,"files":18,
            "note":"Three shared electrode names; 2a monopolar vs 2b bipolar montage, two hand classes only. No 2b model fitting or calibration."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.6.0")
    p.add_argument("--preloaded",action="store_true",help="Wait for separate local downloader instead of downloading.")
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if not a.preloaded:download_dataset(a.cache,"a");download_dataset(a.cache,"b")
    models,gate,binary,n,nb,cv,choice=learn_a(a.cache)
    # No participant model/recording is published; these optional profiles remain local.
    write(out/"local_profiles.json",{"format":"neuroai-command-v1","models":models,"gate":gate,"binary":binary})
    print("Locked T-only gate",gate,"binary choice",choice,flush=True)
    a_score,demo=score_a(a.cache,models,gate)
    b_score=score_b(a.cache,binary)
    report={"version":"0.6.0","model":"Personalized shrinkage log-covariance + spectral logistic hierarchy; separate 3-channel binary transfer",
           "protocol":"2a T per-person training, last run T validation for shared gate, E retrospective continuous grid; 2b entirely withheld; score only fully contained pre-cue/imagery windows.",
           "labels":list(LABELS),"window_s":WINDOW/RATE,"step_s":STEP/RATE,
           "training_windows":n,"binary_training_trials":nb,"gate":gate,"dwell_windows":2,"cooldown_windows":3,
           "binary_source_validation":cv,"binary_selection":choice,"bnci2a":a_score,"bnci2b":b_score}
    write(out/"metrics.json",report)
    from .command_demo import render
    render(demo,out/"recorded_demo.html")
    print("Results",json.dumps(report,indent=2),flush=True)

if __name__=="__main__":main()
