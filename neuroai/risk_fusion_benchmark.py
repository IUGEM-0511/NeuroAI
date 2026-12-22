"""v2.1 chronological personal adaptation, risk-selected fusion and independent veto."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from .command_data import download_dataset,runs,stream_truth,LABELS,WINDOW,A_IX,epochs_at,quality
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .temporal_benchmark import stack
from .transfer_model import fit_alignment
from .signal_guard import SignalShiftGuard
from .dual_stage import choose_motor_weight,motor_temperature,forced_states
from .robust_activity import RobustReference
from .robust_activity_benchmark import pack_raw,make_perturbed,rest_records
from .expert_fusion import EXPERTS,CONTEXT,EPOCHS,WIDTH,FilterBankCSP,fit_tcn,equal_weights,fit_quality_weights,eog_contamination
from .expert_fusion_benchmark import CONDITIONS,vector,feature,label_rows,train_heads,predict,score_proba,eog_block
from .risk_fusion import (IDLE_LIMIT,TIGHT_LIMIT,REST_LIMIT,SELECTION_MARGIN,expert_evidence,choose_risk_policy,audit_policy,risk_decisions)

CONTROL_FILE="benchmarks/v2.0.0/metrics.json"
CONTROL_COMMIT="87e2cdf3fb7db0dc2004249ae60d5149f9a4ee45"
MIX_REST=VALID_REST[:4];GATE_REST=VALID_REST[4:7];AUDIT_REST=VALID_REST[7:]
METHODS=("one_run_risk","three_run_quality","three_run_risk","three_run_tight","three_run_pre_audit")
MODEL_BUDGET={m:(1 if m=="one_run_risk" else 3) for m in METHODS}

def prep(cache,s,extra_features=False):
    start=perf_counter();streams=[];labeled=[];records=[];rng=np.random.default_rng(17100+s);mixrng=np.random.default_rng(19100+s)
    for run,(_,signal,starts,y,bad) in enumerate(runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"),1):
        ends,w,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);truth[~ok]=-1;clean=pack_raw(w,ok)
        if run==1:
            ref=fit_alignment(clean["raw"]);guard=SignalShiftGuard.fit(w[ok]);rob=RobustReference.fit(clean["spectral"],clean["diag"])
        trial=np.searchsorted(starts,ends-1,side="right")-1
        inside=(trial>=0)&(ends-WINDOW>=starts[np.maximum(trial,0)])
        sd=10. if run==1 else float(rng.uniform(5,15))
        raw=(clean,make_perturbed(signal,ends,sd,rng),make_perturbed(signal,ends,0,mixrng,True))
        for g,r in enumerate(raw):
            q=vector(r,ref,guard,rob);q.update(truth=truth,group=g,trial=trial,inside=inside,run=run)
            if extra_features:q["hand"]=r["spectral"]
            m=truth[q["ok"]]>=0
            labeled.append(dict(geometry=q["geometry"][m],cv=q["cv"][m],y=truth[q["ok"]][m]))
            streams.append({k:q[k] for k in ("tx","ok","truth")})
            records.append(q)
    if len(streams)!=18:raise ValueError("Need six task runs and three conditions.")
    print("Prepared v2.1 T",s,round(perf_counter()-start,1),flush=True)
    return dict(subject=s,source=streams,records=records,ref=ref,guard=guard,rob=rob,**{k:stack(labeled,k) for k in labeled[0]})

def target_features(local,csp,enc):
    """Training records restricted to complete trials; runs 4–6 untouched full
    timeline predictions for independent weight/gate/audit stages."""
    out=[]
    for r in local["records"]:
        if r["run"]<=3:
            ok=r["ok"]&r["inside"];ix=ok[r["ok"]]
            q={k:r[k][ix] for k in ("geometry","cv","tx","strata","severity","hand") if k in r}
            q.update(ok=ok,truth=r["truth"],trial=r["trial"],group=r["group"],run=r["run"])
        else:q=r
        f=feature(q,csp,enc)
        out.append({k:f[k] for k in (*EXPERTS,"ok","truth","trial","group","run","severity","strata","hand") if k in f})
    return out

def rest_features(raw,v,csp,enc):
    out=[]
    for r in raw:
        q=feature(v(r),csp,enc);q.update(truth=np.full(len(q["ok"]),-1,int),trial=np.full(len(q["ok"]),-1,int),group=r["eye"]+2)
        out.append({k:q[k] for k in (*EXPERTS,"ok","truth","trial","group","severity","strata","hand") if k in q})
    return out

def fit_personal_calibration(src,ts,rt,mix,budget):
    """Fit heads on runs 1..budget, freeze; mixture/motor calibration ONLY run 4
    and disjoint mixture-rest. No personal refit after gate/audit."""
    t=label_rows([r for r in ts if r["run"]<=budget]);h=train_heads(src,t,np.ones(len(t["y"]),bool),rt)
    qmix=[r for r in ts if r["run"]==4]+mix
    pr=[predict(h,r) for r in qmix]
    yy=[];pp=[];ll=[]
    for r,p in zip(qmix,pr):
        if r["group"]>=3:continue
        y=r["truth"][r["ok"]];m=y>0
        yy.append(y[m]);pp.append(p["p"][m]);ll.append(p["l"][m])
    yy=np.concatenate(yy);pp=np.concatenate(pp);ll=np.concatenate(ll)
    w=[choose_motor_weight(yy,pp[:,i],ll[:,i]) for i in range(3)]
    temp=[motor_temperature(yy,(1-w[i])*pp[:,i]+w[i]*ll[:,i]) for i in range(3)]
    all_a=[];all_q=[];all_s=[];all_y=[];all_g=[]
    for r,p in zip(qmix,pr):
        a,q=score_proba(p,w,temp);y=r["truth"][r["ok"]];m=(y>=0) if r["group"]<3 else np.ones(len(y),bool)
        all_a.append(a[m]);all_q.append(q[m]);all_s.append(r["severity"][m]);all_y.append(y[m]);all_g.append(np.full(m.sum(),r["group"]))
    args=[np.concatenate(v) for v in (all_a,all_q,all_s,all_y,all_g)]
    fs=dict(equal=equal_weights(),fixed=fit_quality_weights(*args,dynamic=False),quality=fit_quality_weights(*args,dynamic=True))
    return dict(heads=h,w=w,temp=temp,fs=fs,n_train=int(len(t["y"])))

def fused_records(model,records):
    out={k:[] for k in model["fs"]}
    for r in records:
        a,q=score_proba(predict(model["heads"],r),model["w"],model["temp"])
        for k,f in model["fs"].items():
            aa,m,_,_=f.fuse(a,q,r["severity"]);av,mv,margin=expert_evidence(a,q,m)
            out[k].append({**{k:r[k] for k in ("ok","truth","trial","group","strata","severity")},"a":aa,"q":m,"active":av,"votes":mv,"margin":margin})
    return out

def calibrate(src,ts,rt,mix,gate,audit):
    models={};policies={}
    for budget in (1,3):
        model=fit_personal_calibration(src,ts,rt,mix,budget);models[budget]=model
        sel=fused_records(model,[r for r in ts if r["run"]==5]+gate)
        aud=fused_records(model,[r for r in ts if r["run"]==6]+audit)
        chosen=choose_risk_policy(sel,limits=(IDLE_LIMIT,) if budget==1 else (IDLE_LIMIT,TIGHT_LIMIT))
        key="one_run_risk" if budget==1 else "three_run_risk"
        policies[key]=audit_policy(chosen[IDLE_LIMIT],aud[chosen[IDLE_LIMIT]["fusion"]])
        if budget==3:
            p=choose_risk_policy({"quality":sel["quality"]},limits=(IDLE_LIMIT,),conflict=False)[IDLE_LIMIT]
            policies["three_run_quality"]=audit_policy(p,aud["quality"])
            policies["three_run_tight"]=audit_policy(chosen[TIGHT_LIMIT],aud[chosen[TIGHT_LIMIT]["fusion"]])
            # Diagnostic only, identical policy ignoring independent veto; not a candidate for deployment.
            policies["three_run_pre_audit"]={**policies["three_run_risk"],"audit_pass":True,"diagnostic_only":True}
    return models,policies

def score(q,models,policies):
    pred={b:score_proba(predict(m["heads"],q),m["w"],m["temp"]) for b,m in models.items()}
    result={}
    for k,pol in policies.items():
        b=MODEL_BUDGET[k];a,m=pred[b];aa,mm,_,_=models[b]["fs"][pol["fusion"]].fuse(a,m,q["severity"])
        av,mv,margin=expert_evidence(a,m,mm)
        d=risk_decisions(aa,mm,q["strata"],q["severity"],av,mv,margin,q["ok"],pol)
        result[k]=dict(f=forced_states(aa,mm),a=aa,motor=mm.argmax(1)+1,d=d)
    return result

def fold(cache,rows,s,rt_raw,rm_raw,rg_raw,ra_raw,re_raw,epochs):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s);others=[r for r in rows if r["subject"]!=s]
    src={k:stack(others,k) for k in ("geometry","cv","y")}
    csp=FilterBankCSP.fit(src["cv"],src["y"]);src["fbcsp"]=csp.transform(src.pop("cv"))
    enc,src["tcn"],sy=fit_tcn([r for p in others for r in p["source"]],seed=20000+s,epochs=epochs)
    if not np.array_equal(sy,src["y"]):raise ValueError("Source row mismatch.")
    print("Source experts trained",s,round(perf_counter()-start,1),flush=True)
    v=lambda r:vector(r,local["ref"],local["guard"],local["rob"])
    rr=rest_features(rt_raw,v,csp,enc);rt={k:np.concatenate([r[k][::4] for r in rr]) for k in EXPERTS}
    ts=target_features(local,csp,enc)
    rm,rg,ra=[rest_features(r,v,csp,enc) for r in (rm_raw,rg_raw,ra_raw)]
    models,policies=calibrate(src,ts,rt,rm,rg,ra)
    print("Audited",s,{k:(p["fusion"],p["votes"],p["audit_pass"],round(p["audit"]["worst_idle"],3),round(p["audit"]["worst_rest"],3)) for k,p in policies.items() if k!="three_run_pre_audit"},round(perf_counter()-start,1),flush=True)
    by={k:dict(y=[],n=0,methods={m:dict(f=[],a=[],motor=[],d=[],idle_trials=0,false_trials=0,active_trials=0,correct_trials=0) for m in METHODS}) for k in CONDITIONS}
    white=np.random.default_rng(161000+s);mixed=np.random.default_rng(19500+s);erng=np.random.default_rng(20300+s)
    path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat";eog=eog_block(path)
    for _,signal,starts,y,bad in runs(path,"a"):
        ends,w0,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=ok&(truth>=0)
        trial=np.searchsorted(starts,ends-1,side="right")-1
        x=signal.copy();x[:,A_IX]+=eog_contamination(eog,len(x),erng);ew=epochs_at(x,ends,A_IX)
        raws=(pack_raw(w0,ok),make_perturbed(signal,ends,10,white),make_perturbed(signal,ends,0,mixed,True),pack_raw(ew,quality(ew)))
        for k,raw in zip(CONDITIONS,raws):
            q=feature(v(raw),csp,enc);z=score(q,models,policies);o=by[k]
            use=original[q["ok"]];valid=original&q["ok"];o["n"]+=int(original.sum());o["y"].append(truth[valid])
            for m,p in z.items():
                dst=o["methods"][m]
                if (p["d"][q["ok"]][q["strata"]==-1]>=0).any():raise ValueError("Gross shift acceptance.")
                for key in ("f","a","motor"):dst[key].append(p[key][use])
                d=p["d"];dst["d"].append(d[valid])
                # Count distinct original labeled trials. Invalid windows never
                # contribute correct active or incorrect idle output.
                idle=original&(truth==0);act=original&(truth>0)
                dst["idle_trials"]+=len(np.unique(trial[idle]));dst["false_trials"]+=len(np.unique(trial[idle&(d>0)]))
                dst["active_trials"]+=len(np.unique(trial[act]));dst["correct_trials"]+=len(np.unique(trial[act&(d==truth)]))
    for o in by.values():
        o["y"]=np.concatenate(o["y"])
        for p in o["methods"].values():
            for k in ("f","a","motor","d"):p[k]=np.concatenate(p[k])
    rest={}
    for r in re_raw:
        q=feature(v(r),csp,enc);z=score(q,models,policies)
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={m:dict(active=0,accepted=0,forced_active=0,active_bouts=0,recordings_with_active=0) for m in METHODS}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for m,p in z.items():
            d=p["d"];t=o["methods"][m];t["active"]+=int((d>0).sum());t["accepted"]+=int((d>=0).sum());t["forced_active"]+=int((p["f"]>0).sum())
            t["active_bouts"]+=int(((d>0)&(d!=np.r_[-1,d[:-1]])).sum());t["recordings_with_active"]+=int((d>0).any())
    print("Scored v2.1",s,round(perf_counter()-start,1),flush=True)
    return by,rest,dict(policies=policies,train_counts={str(b):m["n_train"] for b,m in models.items()},wall_seconds=perf_counter()-start)

def aggregate(folds,control,cb,epochs,start):
    noise={}
    for k in CONDITIONS:
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs)
        g=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rs,1)])
        hist=control["noise"][k]
        if n!=hist["original_windows"] or len(y)!=hist["quality_valid"]:raise ValueError("Historical E counts mismatch.")
        methods=dict(hist["methods"]);stage={}
        for m in METHODS:
            r=[x["methods"][m] for x in rs];a=stack(r,"a");f=stack(r,"f");d=stack(r,"d")
            trial={key:sum(p[key] for p in r) for key in ("idle_trials","false_trials","active_trials","correct_trials")}
            trial.update(idle_trial_any_false=trial["false_trials"]/trial["idle_trials"],active_trial_any_correct=trial["correct_trials"]/trial["active_trials"])
            methods[m]=dict(forced=metrics(y,f,g,5),joint=policy_metrics(y,d,n),trial=trial)
            stage[m]=dict(activity_auc_pooled=float(roc_auc_score(y>0,a)),activity_mean_subject_ba=float(np.mean([balanced_accuracy_score(x["y"]>0,p["a"]>=.5) for x,p in zip(rs,r)])),
                motor_mean_subject_ba=float(np.mean([balanced_accuracy_score(x["y"][x["y"]>0],p["motor"][x["y"]>0]) for x,p in zip(rs,r)])))
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,stages=stage)
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rs=[f[1][k] for f in folds];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs);hist=control["external_rest_test"][eye]
        if n!=hist["model_windows"] or valid!=hist["quality_valid"]:raise ValueError("Historical rest count mismatch.")
        methods=dict(hist["methods"])
        for m in METHODS:
            z={k:sum(r["methods"][m][k] for r in rs) for k in ("active","accepted","forced_active","active_bouts","recordings_with_active")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,forced_active_fraction_all=z["forced_active"]/n);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    policies={}
    for m in METHODS:
        p=[f[2]["policies"][m] for f in folds]
        policies[m]=dict(enabled_folds=sum(q["enabled"] for q in p),audit_pass_folds=sum(q["audit_pass"] for q in p) if m!="three_run_pre_audit" else None,
            diagnostic_only=m=="three_run_pre_audit",fusion_counts=dict(Counter(q["fusion"] for q in p)),
            vote_counts=dict(Counter(str(q["votes"]) for q in p)),margin_counts=dict(Counter(str(q["margin"]) for q in p)),dwell_counts=dict(Counter(str(q["dwell"]) for q in p)),
            idle_limit=p[0]["idle_limit"],max_selection_idle=max(q["selection"]["worst_idle"] for q in p),max_selection_rest=max(q["selection"]["worst_rest"] for q in p),
            max_selection_trial=max(q["selection"]["worst_idle_trial"] for q in p),max_pre_veto_audit_idle=max(q["audit"]["worst_idle"] for q in p),max_pre_veto_audit_rest=max(q["audit"]["worst_rest"] for q in p),
            max_pre_veto_audit_trial=max(q["audit"]["worst_idle_trial"] for q in p),
            mean_selection_correct_active=[float(np.mean([q["selection"]["correct_active"][j] for q in p])) for j in range(3)])
    return dict(version="2.1.0",participants=9,conditions=CONDITIONS,labels=LABELS,experts=EXPERTS,
        protocol="Same BNCI2a held-person source expert training, full independent E sessions, 17 channels, 250 Hz, completed 1.5s windows/0.5s stride, exact v2.0 E noise/EOG injection and rest test. Personal heads trained on target T runs 1 or 1–3; run 4 fits fusion/motor calibration, run 5 selects fusion+gate using empirical worst-condition risk budgets, run 6 independent veto only. Rest training/mixture/gate/audit/test distinct people. No refit or tuning after audit; pre-audit diagnostic ignores veto and is not an eligible control policy. Window and trial risks empirical, not guarantees. Historical models not refit and used less target calibration data. No instructions, hardware or verified intention.",
        control=dict(version="2.0.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=False),
        architecture=dict(context=CONTEXT,tcn_width=WIDTH,source_epochs=epochs),
        rest_split=dict(train=list(TRAIN_REST),mixture=list(MIX_REST),gate=list(GATE_REST),audit=list(AUDIT_REST),test=list(TEST_REST),test_recordings=2*len(TEST_REST)),
        budgets=dict(idle=IDLE_LIMIT,tight_idle=TIGHT_LIMIT,rest=REST_LIMIT,selection_margin=SELECTION_MARGIN,idle_trial_multiplier=2),
        personal_training=dict(mean_labeled_windows={str(b):float(np.mean([f[2]["train_counts"][str(b)] for f in folds])) for b in (1,3)}),
        policies=policies,noise=noise,external_rest_test=rest,
        timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fold_wall_seconds=float(np.mean([f[2]["wall_seconds"] for f in folds]))))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true");ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS);ap.add_argument("--control",default=CONTROL_FILE);ap.add_argument("--output",default="reports/v2.1.0/metrics.json")
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="2.0.0" or control["participants"]!=9 or set(control["noise"])!=set(CONDITIONS):raise ValueError("Expected v2.0 full controls.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:rows=list(p.map(lambda s:prep(a.cache,s),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rm=rest_records(a.cache,MIX_REST);rg=rest_records(a.cache,GATE_REST);ra=rest_records(a.cache,AUDIT_REST);re=rest_records(a.cache,TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:folds=list(p.map(lambda s:fold(a.cache,rows,s,rt,rm,rg,ra,re,a.epochs),range(1,10)))
    d=aggregate(folds,control,cb,a.epochs,start);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,r in d["noise"].items():
        print(k,[(m,round(100*z["forced"]["mean_subject_balanced_accuracy"],2),round(100*z["joint"]["idle_active_fraction_quality_valid"],2),round(100*z["joint"]["correct_active_fraction_quality_valid"],2),round(100*z["trial"]["idle_trial_any_false"],2),round(100*z["trial"]["active_trial_any_correct"],2)) for m,z in r["methods"].items() if m in METHODS],flush=True)
    print("Rest",[(e,[(m,round(100*z["active_fraction_all"],4)) for m,z in r["methods"].items() if m in METHODS]) for e,r in d["external_rest_test"].items()],flush=True)
    print("Policies",d["policies"],flush=True)
if __name__=="__main__":main()
