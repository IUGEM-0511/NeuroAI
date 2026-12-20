"""v0.8 T-only personalized validation, paired 2a E and resting EEG replay."""
import argparse,json,time,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from .command_data import runs,download_dataset,stream_truth,RATE,STEP
from .command_model import concat
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors,clean_training,baseline,rest_features
from .reliable_model import component_probs,run_policy
from .reliable_stream import load_reliable_profile
from .adaptive_model import fit_adaptive,components,choose_classification,choose_policies,run_adaptive


def full_components(f,ok,m):
    a=np.zeros(len(ok));b=a.copy();t=np.zeros((len(ok),4));c=t.copy()
    a[ok],b[ok],t[ok],c[ok]=components(f,m)
    return a,b,t,c


def fit_person(cache,s):
    path=Path(cache)/"bnci2a"/f"A{s:02d}T.mat"
    f=[];y=[];validation=[]
    for rid,raw,starts,labels,bad in runs(path,"a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad)
        use=ok&clean_training(ends,starts,bad)
        f.append(descriptors(x,use));y.append(truth[use])
        if len(f)>=5:validation.append((descriptors(x,ok),ok,truth))
    if len(f)!=6:raise ValueError("Expected six task runs.")
    b=baseline(path);train_f=f[:4].copy();train_y=y[:4].copy();rest_n=0
    if b is not None:
        train_f.append(b[0]);train_y.append(np.full(len(b[0][0]),-2))
        validation.append((b[1],np.ones(len(b[1][0]),bool),np.full(len(b[1][0]),-2)))
        f.append(concat(b));rest_n=len(f[-1][0]);y.append(np.full(rest_n,-2))
    model=fit_adaptive(concat(train_f),np.concatenate(train_y))
    records=[]
    for vf,ok,truth in validation:
        a,b,t,c=full_components(vf,ok,model)
        records.append({"person":s,"active":a,"fixation":b,"tangent":t,"csp":c,"ok":ok,"truth":truth})
    target=np.concatenate(y);model=fit_adaptive(concat(f),target)
    print("T calibration finished",s,len(target),flush=True)
    return s,model,records,len(target),rest_n


def train(cache,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(lambda s:fit_person(cache,s),range(1,10)))
    models={s:m for s,m,*_ in results};records=[r for _,_,rs,_,_ in results for r in rs]
    iw,cw,iv,cv=choose_classification(records)
    global_policy,policies,base_val,val,n,personalized=choose_policies(records,iw)
    info={"training_windows":sum(r[3] for r in results),"lab_rest_windows":sum(r[4] for r in results),
        "participants":9,"lab_rest_participants":sum(r[4]>0 for r in results),
        "intent_weight":iw,"classification_risk_weight":cw,"intent_validation":iv,"classification_validation":cv,
        "global_policy":global_policy,"global_policy_validation":base_val,"selected_policy_validation":val,
        "policy_grid_candidates":n,"personalized_policy_count":personalized}
    print("Frozen T-only settings",json.dumps(info),flush=True)
    return models,policies,info


def trial_counts(ends,truth,cmd,starts):
    """One trial eligible iff its stable imagery window is labeled and present.
    Delay measured from t=2.5 s, conditional on first correct event in that interval.
    """
    ix=np.searchsorted(starts,ends-1,side="right")-1
    eligible=np.unique(ix[truth>0]);delays=[];any_event=0
    for j in eligible:
        mask=(ix==j)&(truth>0)
        any_event+=int((cmd[mask]>0).any())
        hits=np.flatnonzero(mask&(cmd==truth))
        if len(hits):delays.append(float((ends[hits[0]]-starts[j])/RATE-2.5))
    return len(eligible),any_event,delays


def score_person(cache,s,models,policies,info,old):
    path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat"
    old_model,ow,op=old[s];m=models[s];p=policies[s];runs_out=[]
    for rid,raw,starts,labels,bad in runs(path,"a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,labels,bad);f=descriptors(x,ok)
        risk,fix,t,c=full_components(f,ok,m)
        a=info["classification_risk_weight"]*risk+(1-info["classification_risk_weight"])*fix
        i=info["intent_weight"]*t+(1-info["intent_weight"])*c
        pred=np.column_stack((1-a,a[:,None]*i)).argmax(1)
        cmd,cand=run_adaptive(risk,fix,i,ok,p)
        oa=np.zeros(len(ok));ot=np.zeros((len(ok),4));oc=ot.copy()
        oa[ok],ot[ok],oc[ok]=component_probs(f,old_model)
        oi=ow*ot+(1-ow)*oc
        oldcmd,oldcand=run_policy(oa,oi,ok,op)
        oldpred=np.column_stack((1-oa,oa[:,None]*oi)).argmax(1)
        runs_out.append((truth,ok,pred,cmd,cand,oldpred,oldcmd,oldcand,
                         trial_counts(ends,truth,cmd,starts),trial_counts(ends,truth,oldcmd,starts)))
    print("Paired E replay",s,flush=True)
    return s,runs_out


def summary(results,old=False):
    rows=[(s,r) for s,rs in results for r in rs]
    truth=np.concatenate([r[0] for _,r in rows]);ok=np.concatenate([r[1] for _,r in rows])
    offset=5 if old else 2
    pred,cmd,cand=[np.concatenate([r[offset+j] for _,r in rows]) for j in range(3)]
    who=np.concatenate([np.full(len(r[0]),s) for s,r in rows])
    valid=(truth>=0)&ok;issue=cmd>0;idle=truth==0;active=truth>0;unknown=truth<0
    events=active&issue;correct=int((events&(cmd==truth)).sum())
    tr=[r[9 if old else 8] for _,r in rows];n=sum(t[0] for t in tr);any_n=sum(t[1] for t in tr)
    delays=[d for t in tr for d in t[2]]
    return {"five_state":metrics(truth[valid],pred[valid],who[valid],5),
        "continuous_windows":len(truth),"quality_rejected":int((~ok).sum()),
        "labeled_idle_windows":int(idle.sum()),"labeled_active_windows":int(active.sum()),
        "unscored_transition_or_artifact_windows":int(unknown.sum()),
        "idle_command_events":int((idle&issue).sum()),"idle_command_window_rate":float(issue[idle].mean()),
        "active_command_events":int(events.sum()),"active_correct_commands":correct,
        "active_window_command_rate":float(issue[active].mean()),
        "active_issued_accuracy":float(correct/events.sum()) if events.any() else None,
        "unscored_command_events":int((unknown&issue).sum()),"unscored_command_rate":float(issue[unknown].mean()),
        "all_command_events":int(issue.sum()),"eligible_trials":n,"trials_with_any_active_command":any_n,
        "trials_with_correct_active_command":len(delays),"correct_trial_coverage":len(delays)/n,
        "median_first_correct_delay_s":float(np.median(delays)) if delays else None}


def fetch_rest_set(cache,subjects):
    folder=Path(cache)/"rest";folder.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        s,r=item;p=folder/f"S{s:03d}R{r:02d}.edf"
        if p.exists():return p
        tmp=p.with_suffix(".download")
        for attempt in range(4):
            try:
                with urlopen(f"https://physionet.org/files/eegmmidb/1.0.0/S{s:03d}/{p.name}",timeout=90) as source,tmp.open("wb") as out:
                    shutil.copyfileobj(source,out)
                tmp.replace(p);return p
            except OSError:
                if attempt==3:raise
                time.sleep(2+attempt*3)
    with ThreadPoolExecutor(max_workers=4) as pool:return list(pool.map(fetch,[(s,r) for s in subjects for r in (1,2)]))


def rest_one(path,models,policies,info,old):
    f,ok,minutes=rest_features(path);new_events=old_events=0
    for s,m in models.items():
        a,b,t,c=full_components(f,ok,m);i=info["intent_weight"]*t+(1-info["intent_weight"])*c
        code,_=run_adaptive(a,b,i,ok,policies[s]);new_events+=int((code>0).sum())
        om,ow,op=old[s];oa=np.zeros(len(ok));ot=np.zeros((len(ok),4));oc=ot.copy()
        oa[ok],ot[ok],oc[ok]=component_probs(f,om)
        code,_=run_policy(oa,ow*ot+(1-ow)*oc,ok,op);old_events+=int((code>0).sum())
    return ("eyes_open" if path.name.endswith("R01.edf") else "eyes_closed",
            {"recordings":1,"windows":len(ok)*9,"valid":int(ok.sum())*9,
             "model_minutes":minutes*9,"v07_events":old_events,"v08_events":new_events})


def score_rest(paths,models,policies,info,old,workers):
    totals={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j,(k,stats) in enumerate(pool.map(lambda p:rest_one(p,models,policies,info,old),paths)):
            r=totals.setdefault(k,{key:0 for key in stats})
            for key,v in stats.items():r[key]+=v
            if (j+1)%10==0:print("Rest evaluated",j+1,"/",len(paths),flush=True)
    for r in totals.values():
        for v in ("v07","v08"):r[v+"_events_per_model_minute"]=r[v+"_events"]/r["model_minutes"]
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v0.8.0");p.add_argument("--old-profiles",default="reports/v0.7.0/local_profiles.json")
    p.add_argument("--workers",type=int,default=3);p.add_argument("--preloaded",action="store_true")
    p.add_argument("--fresh-rest",action="store_true",help="Also score pre-specified 70–79 baseline recordings.")
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if not a.preloaded:download_dataset(a.cache,"a")
    if not Path(a.old_profiles).exists():
        from .reliable_benchmark import train as train_old
        om,ow,_,op,*_=train_old(a.cache)
        previous=Path(a.old_profiles);previous.parent.mkdir(parents=True,exist_ok=True)
        write(previous,{"format":"neuroai-reliable-v1","models":om,"weight":ow,"policy":op})
    old={s:load_reliable_profile(a.old_profiles,s) for s in range(1,10)}
    models,policies,info=train(a.cache,a.workers)
    write(out/"local_profiles.json",{"format":"neuroai-adaptive-v1","models":models,"policies":policies,
         "intent_weight":info["intent_weight"],"classification_risk_weight":info["classification_risk_weight"]})
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(lambda s:score_person(a.cache,s,models,policies,info,old),range(1,10)))
    e={"v07":summary(results,True),"v08":summary(results)}
    print("Paired E aggregate",json.dumps(e),flush=True)
    cohorts={"matched_80_109":range(80,110)}
    if a.fresh_rest:cohorts["new_70_79"]=range(70,80)
    rest={}
    for name,subjects in cohorts.items():
        paths=[Path(a.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in subjects for r in (1,2)]
        if not a.preloaded:paths=fetch_rest_set(a.cache,subjects)
        if not all(x.exists() for x in paths):raise RuntimeError("Incomplete predeclared resting cohort.")
        rest[name]=score_rest(paths,models,policies,info,old,a.workers)
    result={"version":"0.8.0","protocol":"T first four task runs fit, final two validation; T eyes-open baseline first 75% fit, held-back quarter validation. Freeze choices, refit all T. E previously reported, no E-based model choices. Fixed new rest cohort if enabled; rest replay exposures are model-minutes, not independent participant-minutes.",**info,"bnci2a":e,"rest":rest}
    write(out/"metrics.json",result);print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
