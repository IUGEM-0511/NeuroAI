"""v0.9 paired EEGNet-style hybrid validation; T choices frozen before E/rest."""
import argparse,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score
import torch
from .command_data import runs,stream_truth,download_dataset,CHANNELS,RATE,quality
from .command_model import concat
from .command_benchmark import write
from .reliable_benchmark import full_grid,descriptors,clean_training
from .adaptive_model import fit_adaptive,run_adaptive,parallel_counts,rank,rates
from .adaptive_benchmark import full_components,summary,trial_counts,fetch_rest_set
from .adaptive_stream import load_adaptive_profile
from .hybrid_model import preprocess,fit_net,neural_probs,mix_intent

WEIGHTS=(0.,.25,.5,.75,1.)
POOL_EPOCHS=8
PERSON_EPOCHS=3


def lab_windows(path):
    data=np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])
    if len(data)!=9 or any(np.atleast_1d(r.y).size for r in data[:3]):return None
    r=data[0]
    if r.fs!=RATE or r.X.shape[1]!=25 or not 90*RATE<=len(r.X)<=160*RATE:return None
    cut=int(len(r.X)*.75);out=[]
    for raw in (r.X[:cut],r.X[cut:]):
        _,x,ok=full_grid(raw)
        if not ok.any():return None
        out.append(x[ok])
    return out


def prepare_person(cache,s):
    path=Path(cache)/"bnci2a"/f"A{s:02d}T.mat";f=[];labels=[];xs=[];ys=[];vr=[]
    for _,raw,starts,y,bad in runs(path,"a"):
        ends,x,ok=full_grid(raw);truth=stream_truth(ends,starts,y,bad)
        use=ok&clean_training(ends,starts,bad);act=use&(truth>0)
        xs.append(preprocess(x[act]));ys.append(truth[act])
        if len(f)<4:
            f.append(descriptors(x,use));labels.append(truth[use])
        else:vr.append((descriptors(x,ok),preprocess(x[ok]),ok,truth))
    b=lab_windows(path)
    if b is not None:
        f.append(descriptors(b[0],np.ones(len(b[0]),bool)));labels.append(np.full(len(b[0]),-2))
        vr.append((descriptors(b[1],np.ones(len(b[1]),bool)),preprocess(b[1]),
                   np.ones(len(b[1]),bool),np.full(len(b[1]),-2)))
    m=fit_adaptive(concat(f),np.concatenate(labels));records=[]
    for feat,raw,ok,y in vr:
        r,fix,t,c=full_components(feat,ok,m)
        records.append({"person":s,"active":r,"fixation":fix,"tangent":t,"csp":c,"ok":ok,"truth":y,"raw":raw})
    print("Prepared T-only streams",s,flush=True)
    return s,np.concatenate(xs[:4]),np.concatenate(ys[:4]),np.concatenate(xs),np.concatenate(ys),records


def pool_fit(rows,full):
    k=3 if full else 1
    x=np.concatenate([r[k] for r in rows]);y=np.concatenate([r[k+1] for r in rows])
    m=fit_net(x,y,epochs=POOL_EPOCHS,seed=73)
    print("Pooled neural fit",("all T" if full else "first four T runs"),len(y),flush=True)
    out={}
    for r in rows:
        s=r[0];out[s]=fit_net(r[k],r[k+1],m,epochs=PERSON_EPOCHS,lr=.001,seed=100+s)
    return out,len(y)


def validation(rows,neural,iw,cw,oldpolicy):
    records=[r for row in rows for r in row[-1]]
    for r in records:
        nn=np.zeros((len(r["ok"]),4));nn[r["ok"]]=neural_probs(neural[r["person"]],r["raw"],prepared=True)
        r["neural"]=nn;r["classical"]=iw*r["tangent"]+(1-iw)*r["csp"]
        del r["raw"]
    class_scores={};active_scores={}
    for w in WEIGHTS:
        groups={}
        for r in records:
            y=r["truth"];mask=(y>=0)&r["ok"]
            a=cw*r["active"]+(1-cw)*r["fixation"]
            i=mix_intent(r["classical"],r["neural"],w)
            p=np.column_stack((1-a,a[:,None]*i)).argmax(1)
            if mask.any():groups.setdefault(r["person"],[]).append((y[mask],p[mask],i[mask].argmax(1)+1))
        v=[];act=[]
        for g in groups.values():
            y,p,i=(np.concatenate([x[j] for x in g]) for j in range(3))
            v.append(balanced_accuracy_score(y,p));act.append(balanced_accuracy_score(y[y>0],i[y>0]))
        class_scores[str(w)]=float(np.mean(v));active_scores[str(w)]=float(np.mean(act))
    class_w=float(max(class_scores,key=class_scores.get))
    # Restricted policy search retains v0.8 activity heads and release latch.
    # Every candidate is evaluated only on T validation. Include exact v0.8 policy.
    candidates=[oldpolicy.copy()]
    for alpha in (.6,1.):
        for a in (.7,.8,.9):
            for b in (.45,.5,.55,.6):
                for dw in (1,2):
                    q={**oldpolicy,"smooth":alpha,"active":a,"intent":b,"dwell":dw}
                    if q not in candidates:candidates.append(q)
    best=None;ref=None
    for w in WEIGHTS:
        projected=[{**r,"tangent":mix_intent(r["classical"],r["neural"],w),"csp":mix_intent(r["classical"],r["neural"],w)} for r in records]
        z=sum(parallel_counts(projected,1.,candidates).values())
        if w==0:ref=rates(z[0])
        for k,p in enumerate(candidates):
            # Tie-break in favor of shorter dwell and then previous policy.
            rnk=(*rank(z[k]),-p["dwell"],w==0 and k==0)
            if best is None or rnk>best[0]:best=(rnk,w,p,rates(z[k]))
    return {"classification_neural_weight":class_w,"command_neural_weight":best[1],"policy":best[2],
            "validation_classification":class_scores,"validation_active_intent":active_scores,
            "validation_v08_reference":ref,"validation_selected_policy":best[3],
            "policy_candidate_count":len(candidates)*len(WEIGHTS)}


def pred_arrays(x,ok,f,m,net,iw,cw,info):
    r,b,t,c=full_components(f,ok,m);cl=iw*t+(1-iw)*c
    neural=np.zeros_like(cl)
    neural[ok]=neural_probs(net,x[ok])
    a=cw*r+(1-cw)*b
    ci=mix_intent(cl,neural,info["classification_neural_weight"])
    pi=mix_intent(cl,neural,info["command_neural_weight"])
    pred=np.column_stack((1-a,a[:,None]*ci)).argmax(1)
    return r,b,cl,pi,pred


def score_person(cache,s,models,nets,info):
    m,iw,cw,oldpolicy=models[s];net=nets[s];out=[]
    for _,raw,starts,labels,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,x,ok=full_grid(raw);y=stream_truth(ends,starts,labels,bad);f=descriptors(x,ok)
        r,b,cl,pi,pred=pred_arrays(x,ok,f,m,net,iw,cw,info)
        cmd,cand=run_adaptive(r,b,pi,ok,info["policy"])
        a=cw*r+(1-cw)*b
        oldpred=np.column_stack((1-a,a[:,None]*cl)).argmax(1)
        oldcmd,oldcand=run_adaptive(r,b,cl,ok,oldpolicy)
        out.append((y,ok,pred,cmd,cand,oldpred,oldcmd,oldcand,
                    trial_counts(ends,y,cmd,starts),trial_counts(ends,y,oldcmd,starts)))
    print("Paired E replay",s,flush=True);return s,out


def rest_raw(path):
    import mne
    raw=mne.io.read_raw_edf(path,preload=True,verbose="ERROR")
    ch={c.rstrip(".").upper():c for c in raw.ch_names}
    if raw.info["sfreq"]!=160 or not all(c.upper() in ch for c in CHANNELS):
        raise ValueError("Unexpected PhysioNet sampling rate/montage.")
    x=raw.get_data(picks=[ch[c.upper()] for c in CHANNELS])*1e6
    ends=np.arange(240,x.shape[1]+1,80)
    native=x[:,ends[:,None]-240+np.arange(240)].transpose(1,0,2)
    w=resample_poly(native,25,16,axis=-1).astype(np.float32)
    return w,quality(w),len(ends)*.5/60


def rest_one(path,models,nets,info):
    x,ok,mins=rest_raw(path);f=descriptors(x,ok);old=new=0
    for s,(m,iw,cw,p) in models.items():
        r,b,cl,pi,_=pred_arrays(x,ok,f,m,nets[s],iw,cw,info)
        code,_=run_adaptive(r,b,cl,ok,p);old+=int((code>0).sum())
        code,_=run_adaptive(r,b,pi,ok,info["policy"]);new+=int((code>0).sum())
    return ("eyes_open" if path.name.endswith("R01.edf") else "eyes_closed",
        {"recordings":1,"windows":len(ok)*9,"valid":int(ok.sum())*9,"model_minutes":mins*9,"v08_events":old,"v09_events":new})


def score_rest(paths,models,nets,info):
    totals={}
    for j,path in enumerate(paths):
        k,r=rest_one(path,models,nets,info);z=totals.setdefault(k,{k:0 for k in r})
        for k,v in r.items():z[k]+=v
        if (j+1)%10==0:print("Rest evaluated",j+1,"/",len(paths),flush=True)
    for r in totals.values():
        for v in ("v08","v09"):r[v+"_events_per_model_minute"]=r[v+"_events"]/r["model_minutes"]
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v0.9.0");p.add_argument("--old-profiles",default="reports/v0.8.0/local_profiles.json")
    p.add_argument("--preloaded",action="store_true");p.add_argument("--fresh-rest",action="store_true")
    p.add_argument("--train-only",action="store_true",help="Create local frozen profiles without E or external rest evaluation.")
    p.add_argument("--workers",type=int,default=3);p.add_argument("--torch-threads",type=int,default=3)
    args=p.parse_args();torch.set_num_threads(args.torch_threads);torch.set_num_interop_threads(1)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if not args.preloaded:download_dataset(args.cache,"a")
    if not Path(args.old_profiles).exists():
        from .adaptive_benchmark import train
        m,p,i=train(args.cache,args.workers);dest=Path(args.old_profiles);dest.parent.mkdir(parents=True,exist_ok=True)
        write(dest,{"format":"neuroai-adaptive-v1","models":m,"policies":p,
            "intent_weight":i["intent_weight"],"classification_risk_weight":i["classification_risk_weight"]})
    models={s:load_adaptive_profile(args.old_profiles,s) for s in range(1,10)}
    _,iw,cw,policy=models[1]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda s:prepare_person(args.cache,s),range(1,10)))
    valnet,nval=pool_fit(rows,False)
    info=validation(rows,valnet,iw,cw,policy)
    print("Frozen T selection",json.dumps(info),flush=True)
    nets,nfull=pool_fit(rows,True)
    params=sum(p.numel() for p in nets[1].parameters())
    torch.save({str(s):m.state_dict() for s,m in nets.items()},out/"private_neural_weights.pt")
    write(out/"hybrid_config.json",{"format":"neuroai-hybrid-v1",**{k:info[k] for k in ("classification_neural_weight","command_neural_weight","policy")}})
    del rows,valnet
    if args.train_only:
        print("Frozen local profiles created; no E or external rest evaluation.",flush=True)
        return
    results=[score_person(args.cache,s,models,nets,info) for s in range(1,10)]
    e={"v08":summary(results,True),"v09":summary(results)}
    print("Paired E aggregate",json.dumps(e),flush=True)
    cohorts={"matched_70_109":range(70,110)}
    if args.fresh_rest:cohorts["new_60_69"]=range(60,70)
    rest={}
    for name,subjects in cohorts.items():
        paths=[Path(args.cache)/"rest"/f"S{s:03d}R{r:02d}.edf" for s in subjects for r in (1,2)]
        if not args.preloaded:paths=fetch_rest_set(args.cache,subjects)
        if not all(p.exists() for p in paths):raise RuntimeError("Incomplete predeclared rest cohort.")
        rest[name]=score_rest(paths,models,nets,info)
    data={"version":"0.9.0","protocol":"Pooled and per-person neural intent training: first four T runs fit, final two T runs and held-back lab rest select fusion and command policy; fixed choices, refit neural on all T, historical E paired replay. Prior v0.8 classical models frozen. Rest recordings excluded from fitting and selection.",
          "participants":9,"neural_active_training_windows":nfull,"neural_active_inner_training_windows":nval,
          "network_parameters":params,"pool_epochs":POOL_EPOCHS,"personal_epochs":PERSON_EPOCHS,
          **info,"bnci2a":e,"rest":rest}
    write(out/"metrics.json",data);print(json.dumps(data,indent=2),flush=True)

if __name__=="__main__":main()
