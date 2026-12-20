"""v0.7 retrospective 2a replay and new eyes-open/closed rest benchmark."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import shutil
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score
from .command_data import (runs,download_dataset,quality,epochs_at,stream_truth,A_IX,WINDOW,STEP,RATE,CHANNELS,LABELS)
from .command_model import describe,concat,sub,predict_hierarchy,CommandGate
from .command_benchmark import metrics,write
from .reliable_model import fit_reliable,component_probs,predict_reliable,select_fusion,select_policy,run_policy

REST_SUBJECTS=range(80,110)


def fetch_rest(cache):
    folder=Path(cache)/"rest";folder.mkdir(parents=True,exist_ok=True)
    def one(item):
        s,r=item;name=f"S{s:03d}R{r:02d}.edf";p=folder/name
        if not p.exists():
            tmp=p.with_suffix(".download")
            for attempt in range(5):
                try:
                    with urlopen(f"https://physionet.org/files/eegmmidb/1.0.0/S{s:03d}/{name}",timeout=90) as source,tmp.open("wb") as dest:
                        shutil.copyfileobj(source,dest)
                    tmp.replace(p);break
                except OSError:
                    if attempt==4:raise
                    time.sleep(2+attempt*3)
        return p
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(one,[(s,r) for s in REST_SUBJECTS for r in (1,2)]))


def full_grid(raw):
    ends=np.arange(WINDOW,len(raw)+1,STEP)
    x=epochs_at(raw,ends,A_IX);ok=quality(x)
    return ends,x,ok


def descriptors(x,ok):
    if not ok.any():raise ValueError("No quality-valid windows.")
    return concat([describe(x[ix]) for j in range(0,len(x),128)
                   if len(ix:=np.flatnonzero(ok[j:j+128])+j)])


def clean_training(ends,starts,bad):
    # Expert artifact flags for training mask only; never used by live inference.
    idx=np.searchsorted(starts,ends-1,side="right")-1
    return (idx<0)|~bad[np.maximum(idx,0)]


def baseline(path):
    data=np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])
    # Only use files with the complete, documented sequence of three EOG baseline blocks.
    # First block corresponds to eyes open; skip missing/ambiguous blocks.
    if len(data)!=9 or any(np.atleast_1d(r.y).size for r in data[:3]):return None
    r=data[0]
    if r.fs!=RATE or r.X.shape[1]!=25 or not 90*RATE<=len(r.X)<=160*RATE:return None
    cut=int(len(r.X)*.75)
    result=[]
    for raw in (r.X[:cut],r.X[cut:]):
        _,x,ok=full_grid(raw)
        if not ok.any():return None
        result.append(descriptors(x,ok))
    return result


def evaluate_features(f,ok,model):
    a=np.zeros(len(ok));t=np.zeros((len(ok),4));c=t.copy()
    if len(f[0]):
        a[ok],t[ok],c[ok]=component_probs(f,model)
    return a,t,c


def train(cache):
    models={};records=[];n=rest_n=0;rest_people=0
    for s in range(1,10):
        path=Path(cache)/"bnci2a"/f"A{s:02d}T.mat";f=[];labels=[]
        last=None
        for rid,raw,starts,y,bad in runs(path,"a"):
            ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad)
            use=ok&clean_training(ends,starts,bad)
            f.append(descriptors(x,use));labels.append(truth[use])
            last=(x,ok,truth)
        if len(f)!=6:raise ValueError("Expected six task runs.")
        b=baseline(path)
        train_f=f[:-1].copy();train_y=labels[:-1].copy()
        if b is not None:
            rest_people+=1
            train_f.append(b[0]);train_y.append(np.full(len(b[0][0]),-2))
        m=fit_reliable(concat(train_f),np.concatenate(train_y))
        x,ok,truth=last;a,t,c=evaluate_features(descriptors(x,ok),ok,m)
        records.append({"active":a,"tangent":t,"csp":c,"ok":ok,"truth":truth})
        if b is not None:
            a,t,c=component_probs(b[1],m);records.append({"active":a,"tangent":t,"csp":c,
                "ok":np.ones(len(a),bool),"truth":np.full(len(a),-2)})
            full=concat(b);f.append(full);labels.append(np.full(len(full[0]),-2));rest_n+=len(full[0])
        target=np.concatenate(labels);models[s]=fit_reliable(concat(f),target);n+=len(target)
        print("T action and nonactionable training",s,len(target),flush=True)
    w,cv=select_fusion(records)
    policy,val,grid=select_policy(records,w)
    return models,w,cv,policy,val,grid,n,rest_n,rest_people


def score_stream(cache,models,w,p):
    ys=[];ps=[];gs=[];a_all=[];cmd_all=[];cand_all=[];ok_all=[]
    for s in range(1,10):
        path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat"
        for rid,raw,starts,y,bad in runs(path,"a"):
            ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad)
            a,t,c=evaluate_features(descriptors(x,ok),ok,models[s])
            i=w*t+(1-w)*c;probs=np.column_stack((1-a,a[:,None]*i))
            cmd,cand=run_policy(a,i,ok,p)
            valid=(truth>=0)&ok
            ys.extend(truth[valid]);ps.extend(probs[valid].argmax(1));gs.extend([s]*int(valid.sum()))
            a_all.extend(truth);cmd_all.extend(cmd);cand_all.extend(cand);ok_all.extend(ok)
        print("2a E replay evaluated",s,flush=True)
    truth=np.asarray(a_all);cmd=np.asarray(cmd_all);cand=np.asarray(cand_all);ok=np.asarray(ok_all);issue=cmd>0
    idle=truth==0;active=truth>0;unknown=truth<0
    events=active&issue;correct=int((events&(cmd==truth)).sum())
    return {"five_state":metrics(np.asarray(ys),np.asarray(ps),np.asarray(gs),5),
            "continuous_windows":len(truth),"quality_rejected":int((~ok).sum()),
            "labeled_idle_windows":int(idle.sum()),"labeled_active_windows":int(active.sum()),
            "unscored_transition_or_artifact_windows":int(unknown.sum()),
            "idle_candidates":int((idle&(cand>0)).sum()),"idle_command_events":int((idle&issue).sum()),
            "idle_candidate_rate":float((cand[idle]>0).mean()),"idle_command_window_rate":float(issue[idle].mean()),
            "active_command_events":int(events.sum()),"active_correct_commands":correct,
            "active_window_command_rate":float(issue[active].mean()),
            "active_issued_accuracy":float(correct/events.sum()) if events.any() else None,
            "unscored_command_events":int((unknown&issue).sum()),
            "unscored_command_rate":float(issue[unknown].mean()),"all_command_events":int(issue.sum())}


def rest_features(path):
    import mne
    raw=mne.io.read_raw_edf(path,preload=True,verbose="ERROR")
    ch={c.rstrip(".").upper():c for c in raw.ch_names}
    if raw.info["sfreq"]!=160 or not all(c.upper() in ch for c in CHANNELS):
        raise ValueError("Unexpected PhysioNet sampling rate/montage.")
    x=raw.get_data(picks=[ch[c.upper()] for c in CHANNELS])*1e6
    ends=np.arange(240,x.shape[1]+1,80)
    # Resample each completed 1.5 s window separately, never the full stream.
    native=x[:,ends[:,None]-240+np.arange(240)].transpose(1,0,2)
    w=resample_poly(native,25,16,axis=-1).astype(np.float32)
    ok=quality(w)
    return descriptors(w,ok),ok,len(ends)*.5/60


def score_rest(paths,models,w,p,old):
    from .command_stream import load_local_profile
    old_models={s:load_local_profile(old,s) for s in range(1,10)} if old else None
    # Only aggregate counts; each recording scored by each of nine frozen profiles.
    totals={k:{"recordings":0,"windows":0,"valid":0,"model_minutes":0.,"new_events":0,"old_events":0} for k in ("eyes_open","eyes_closed")}
    for j,path in enumerate(paths):
        f,ok,minutes=rest_features(path);k="eyes_open" if path.name.endswith("R01.edf") else "eyes_closed"
        r=totals[k];r["recordings"]+=1
        for s,m in models.items():
            a,t,c=evaluate_features(f,ok,m)
            cmd,_=run_policy(a,w*t+(1-w)*c,ok,p)
            r["windows"]+=len(ok);r["valid"]+=int(ok.sum());r["model_minutes"]+=minutes
            r["new_events"]+=int((cmd>0).sum())
            if old_models:
                m0,g0=old_models[s];act=np.zeros(len(ok));intent=np.zeros((len(ok),4))
                _,act[ok],intent[ok]=predict_hierarchy(f,m0)
                eng=CommandGate(g0["active"],g0["intent"])
                r["old_events"]+=sum(eng.step(a0,i0,bool(v))>0 for a0,i0,v in zip(act,intent,ok))
        if (j+1)%10==0:print("Rest files evaluated",j+1,flush=True)
    for r in totals.values():
        r["new_events_per_model_minute"]=r["new_events"]/r["model_minutes"]
        r["new_window_event_rate"]=r["new_events"]/r["windows"]
        r["old_events_per_model_minute"]=r["old_events"]/r["model_minutes"] if old_models else None
        if not old_models:r["old_events"]=None
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="data");p.add_argument("--output",default="reports/v0.7.0")
    p.add_argument("--old-profiles",default="reports/v0.6.0/local_profiles.json")
    p.add_argument("--preloaded",action="store_true")
    p.add_argument("--regenerate-old",action="store_true",help="Recreate the v0.6 reference profiles on T if absent.")
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if not a.preloaded:download_dataset(a.cache,"a")
    if a.regenerate_old and not Path(a.old_profiles).exists():
        from .command_benchmark import learn_a
        old_models,old_gate,old_binary,*_=learn_a(a.cache)
        previous=Path(a.old_profiles);previous.parent.mkdir(parents=True,exist_ok=True)
        write(previous,{"format":"neuroai-command-v1","models":old_models,"gate":old_gate,"binary":old_binary})
    models,w,cv,policy,val,grid,n,rest_n,rest_people=train(a.cache)
    write(out/"local_profiles.json",{"format":"neuroai-reliable-v1","models":models,"weight":w,"policy":policy})
    print("Frozen T-only fusion and policy",w,policy,val,flush=True)
    score=score_stream(a.cache,models,w,policy)
    paths=[Path(a.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in REST_SUBJECTS for r in (1,2)]
    if not a.preloaded:paths=fetch_rest(a.cache)
    else:
        deadline=time.monotonic()+360
        while not all(x.exists() for x in paths):
            if time.monotonic()>deadline:raise RuntimeError("Incomplete independent rest cohort.")
            time.sleep(2)
    rest=score_rest(paths,models,w,policy,a.old_profiles if Path(a.old_profiles).exists() else None)
    result={"version":"0.7.0","protocol":"BNCI 2a T-only personalized model, last T run and held-back eyes-open segment validation. E historical stream regression. PhysioNet EEGMMIDB baseline runs 1/2, 30 selected people, never used for v0.7 training or selection.",
            "training_windows":n,"training_lab_rest_windows":rest_n,"lab_rest_participant_count":rest_people,
            "intent_covariance_weight":w,"intent_validation_balanced_accuracy":cv,"policy":policy,"policy_validation":val,
            "policy_grid_candidates":grid,"bnci2a":score,"independent_rest":rest,
            "rest_participant_count":30,"rest_model_count":9,"rest_note":"Each baseline recording replayed through nine fixed 2a profiles; model-minutes are not independent people or unique recording minutes. No imagery accuracy measured on rest."}
    write(out/"metrics.json",result);print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
