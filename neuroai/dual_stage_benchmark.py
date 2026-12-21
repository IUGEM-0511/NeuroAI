"""v1.8 independent activity and four-class motor decoder.

Uses v1.7 T preparation and exactly its E noise seed/test split.
Historical v1.6 and v1.7 controls copied and checked, not refit.
"""
import argparse,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from .command_data import download_dataset,runs,stream_truth,LABELS
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .robust_transfer import trial_split
from .temporal_benchmark import prepare,rest_set,rest_vector,transform_windows,noise_stream,stack
from .dual_stage import (EPOCHS,CONTEXT,WIDTH,LAYERS,HEADS,IDLE_BUDGET,REST_BUDGET,
    activity_features,fit_activity,fit_motor_encoder,motor_features,fit_motor_heads,
    choose_motor_weight,motor_temperature,temperature4,forced_states,choose_dual_policy,decode_timeline)

NOISE=(0,10)
CONTROLS=("v16_combined","v17_personal_fixed","v17_personal_adaptive")
NEW_METHODS=("dual_single","dual_matched_dwell","dual_calibrated_dwell")
METHODS=CONTROLS+NEW_METHODS
CONTROL_MAP=dict(v16_combined="v16_combined",v17_personal_fixed="personal_fixed",v17_personal_adaptive="personal_adaptive")
CONTROL_FILE="benchmarks/v1.7.0/metrics.json"
CONTROL_COMMIT="55aa90e7371c6f34cc86a49b4ef6bf3e868173fb"


def prepare_subject(cache,s):
    r=prepare(cache,s)
    rows=[];ys=[]
    for q in r["source"]:
        y=q["truth"][q["ok"]];m=y>=0
        rows.append(activity_features(q["z"],q["ok"])[m]);ys.append(y[m])
    r["activity_x"]=np.concatenate(rows);r["activity_y"]=np.concatenate(ys)
    return r


def encode_stream(encoder,r):
    return {**r,"mx":motor_features(encoder,r["z"],r["ok"]),"ax":activity_features(r["z"],r["ok"])}


def target_streams(encoder,local):
    result=[]
    for r in local["first"]:
        # Only windows contained in calibration trials; gap resets protect
        # trial-disjoint validation. At E inference no cue/trial masking.
        ok=r["ok"]&r["inside"];ix=ok[r["ok"]]
        q=dict(z=r["z"][ix],ok=ok,strata=r["strata"][ix],truth=r["truth"],
               trial=r["trial"],group=r["condition"])
        result.append(encode_stream(encoder,q))
    return result


def target_rows(streams):
    out=[]
    for r in streams:
        y=r["truth"][r["ok"]];m=y>=0
        out.append(dict(ax=r["ax"][m],mx=r["mx"][m],y=y[m],trial=r["trial"][r["ok"]][m]))
    return {k:stack(out,k) for k in out[0]}


def train_heads(sax,say,smx,smy,t,mask,rt):
    a=fit_activity(sax,say,t["ax"][mask],t["y"][mask],rt)
    active=mask&(t["y"]>0)
    pool,local=fit_motor_heads(smx,smy,t["mx"][active],t["y"][active])
    return a,pool,local


def head_predict(heads,r):
    a,p,l=heads
    return dict(a=a.predict(r["ax"])[:,1],p=p.predict(r["mx"]),l=l.predict(r["mx"]))


def rest_encoded(encoder,records,ref,guard):
    out=[]
    for r in records:
        q=rest_vector(r,ref,guard);q["truth"]=np.full(len(q["ok"]),-1,int);q["group"]=r["eye"]+1
        out.append(encode_stream(encoder,q))
    return out


def calibrate(encoder,sax,say,smx,smy,local,rt,rv):
    ts=target_streams(encoder,local);t=target_rows(ts);y=t["y"]
    records=[]
    for mask in trial_split(y,t["trial"]):
        heads=train_heads(sax,say,smx,smy,t,~mask,rt)
        ids=np.unique(t["trial"][mask])
        for r in ts:
            held=r["ok"]&np.isin(r["trial"],ids);ix=held[r["ok"]]
            if not held.any():continue
            sub=dict(ok=held,truth=r["truth"],group=r["group"],strata=r["strata"][ix],
                     ax=r["ax"][ix],mx=r["mx"][ix])
            records.append({**sub,**head_predict(heads,sub)})
        for r in rv:
            records.append({**{k:r[k] for k in ("ok","truth","group","strata")},**head_predict(heads,r)})
    yrs=[];pp=[];ll=[]
    for r in records:
        if r["group"]>=2:continue
        yy=r["truth"][r["ok"]];m=yy>0;yrs.append(yy[m]);pp.append(r["p"][m]);ll.append(r["l"][m])
    yy=np.concatenate(yrs);p=np.concatenate(pp);l=np.concatenate(ll)
    w=choose_motor_weight(yy,p,l);temp=motor_temperature(yy,(1-w)*p+w*l)
    for r in records:r["q"]=temperature4((1-w)*r["p"]+w*r["l"],temp)
    # Independently optimized single and dwell-aware policies; same classifier.
    single=choose_dual_policy(records,dwells=(1,))
    joint=choose_dual_policy(records,dwells=(2,3))
    matched={**single,"dwell":2}
    heads=train_heads(sax,say,smx,smy,t,np.ones(len(y),bool),rt)
    return heads,w,temp,dict(dual_single=single,dual_matched_dwell=matched,dual_calibrated_dwell=joint)


def score(encoder,heads,w,temp,policies,r):
    q=encode_stream(encoder,r);h=head_predict(heads,q)
    a=h["a"];m=temperature4((1-w)*h["p"]+w*h["l"],temp)
    f=forced_states(a,m)
    decisions={k:decode_timeline(a,m,r["strata"],r["ok"],p) for k,p in policies.items()}
    return f,a,m.argmax(1)+1,decisions


def fold(cache,rows,s,rest_train,rest_valid,rest_test,epochs):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s);src=[r for r in rows if r["subject"]!=s]
    encoder,smx,smy=fit_motor_encoder([v for r in src for v in r["source"]],seed=18000+s,epochs=epochs)
    sax=stack(src,"activity_x");say=stack(src,"activity_y")
    print("Trained active-only temporal encoder",s,round(perf_counter()-start,1),flush=True)
    ref,guard=local["ref"],local["guard"]
    # Train rest activity features at the true 0.5 s stride, THEN subsample.
    rt=[]
    for r in rest_train:
        v=rest_vector(r,ref,guard);rt.append(activity_features(v["z"],v["ok"])[::4])
    rt=np.concatenate(rt);rv=rest_encoded(encoder,rest_valid,ref,guard)
    heads,w,temp,policies=calibrate(encoder,sax,say,smx,smy,local,rt,rv)
    fit_time=perf_counter()-start
    print("Calibrated dual-stage",s,"weight",w,"policies",
          [(k,p["activity"],p["class_conf"],p["dwell"],p["shift_enabled"]) for k,p in policies.items()],flush=True)
    by={str(k):dict(y=[],n=0,f=[],a=[],motor=[],d={m:[] for m in NEW_METHODS},strata=[]) for k in NOISE}
    rng={k:np.random.default_rng(160000+100*k+s) for k in NOISE}
    n_scored=0;score_time=0.
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,clean,base_ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=base_ok&(truth>=0)
        for k in NOISE:
            ts=perf_counter()
            r=transform_windows(clean,base_ok,ref,guard) if k==0 else noise_stream(signal,ends,k,rng[k],ref,guard)
            f,a,motor,d=score(encoder,heads,w,temp,policies,r)
            score_time+=perf_counter()-ts;n_scored+=int(r["ok"].sum())
            ok=r["ok"];use=original[ok];q=by[str(k)];q["n"]+=int(original.sum())
            q["y"].append(truth[original&ok]);q["f"].append(f[use]);q["a"].append(a[use]);q["motor"].append(motor[use]);q["strata"].append(r["strata"][use])
            for k2,v in d.items():q["d"][k2].append(v[original&ok])
    for r in by.values():
        for k in ("y","f","a","motor","strata"):r[k]=np.concatenate(r[k])
        r["d"]={k:np.concatenate(v) for k,v in r["d"].items()}
    rest={}
    for r in rest_test:
        q=rest_vector(r,ref,guard);f,a,m,d=score(encoder,heads,w,temp,policies,q)
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={m:dict(active=0,accepted=0,forced_active=0,active_bouts=0) for m in NEW_METHODS}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for k,v in d.items():
            z=o["methods"][k];z["active"]+=int((v>0).sum());z["accepted"]+=int((v>=0).sum());z["forced_active"]+=int((f>0).sum())
            before=np.r_[-1,v[:-1]];z["active_bouts"]+=int(((v>0)&(v!=before)).sum())
    detail=dict(w=w,policies=policies,fit_seconds=fit_time,score_seconds=score_time,n_scored=n_scored,wall_seconds=perf_counter()-start)
    print("Scored dual-stage E and rest",s,round(detail["wall_seconds"],1),flush=True)
    return by,rest,detail


def summarize(d):
    for k,r in d["noise"].items():
        print("E",k,[(m,round(100*x["forced"]["mean_subject_balanced_accuracy"],2),
            round(100*x["joint"]["idle_active_fraction_quality_valid"],2),round(100*x["joint"]["correct_active_fraction_quality_valid"],2)) for m,x in r["methods"].items()],flush=True)
        print("Independent stage metrics",r["stages"],flush=True)
    for k,r in d["external_rest_test"].items():
        print("Rest",k,[(m,round(100*x["active_fraction_all"],4)) for m,x in r["methods"].items()],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true")
    ap.add_argument("--output",default="reports/v1.8.0/metrics.json");ap.add_argument("--control",default=CONTROL_FILE)
    ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS)
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="1.7.0" or control["participants"]!=9 or set(control["noise"])!={"0","10"}:raise ValueError("Expected v1.7 full control.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(lambda s:prepare_subject(a.cache,s),range(1,10)))
    rt=rest_set(a.cache,TRAIN_REST,False);rv=rest_set(a.cache,VALID_REST,False);re=rest_set(a.cache,TEST_REST,False)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:folds=list(pool.map(lambda s:fold(a.cache,rows,s,rt,rv,re,a.epochs),range(1,10)))
    noise={}
    for k in map(str,NOISE):
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs);strata=stack(rs,"strata")
        g=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rs,1)])
        c=control["noise"][k]
        if n!=c["original_windows"] or len(y)!=c["quality_valid"]:raise ValueError("Control window counts differ.")
        methods={m:c["methods"][cm] for m,cm in CONTROL_MAP.items()};f=stack(rs,"f");a_score=stack(rs,"a");mo=stack(rs,"motor")
        forced=metrics(y,f,g,5)
        for m in NEW_METHODS:
            dd=np.concatenate([r["d"][m] for r in rs])
            if (dd[strata==-1]>=0).any():raise ValueError("Gross shift must abstain.")
            methods[m]=dict(forced=forced,joint=policy_metrics(y,dd,n))
        stages=dict(activity_roc_auc_pooled=float(roc_auc_score(y>0,a_score)),
                    activity_mean_subject_ba=float(np.mean([balanced_accuracy_score(r["y"]>0,r["a"]>=.5) for r in rs])),
                    activity_idle_positive=float((a_score[y==0]>=.5).mean()),
                    activity_active_positive=float((a_score[y>0]>=.5).mean()),
                    motor_mean_subject_ba=float(np.mean([balanced_accuracy_score(r["y"][r["y"]>0],r["motor"][r["y"]>0]) for r in rs])))
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,stages=stages,strata_counts={str(v):int((strata==v).sum()) for v in (-1,0,1)})
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rr=[f[1][k] for f in folds];n=sum(r["n"] for r in rr);valid=sum(r["valid"] for r in rr);c=control["external_rest_test"][eye]
        if n!=c["model_windows"] or valid!=c["quality_valid"]:raise ValueError("Control rest counts differ.")
        methods={m:c["methods"][cm] for m,cm in CONTROL_MAP.items()}
        for m in NEW_METHODS:
            z={v:sum(r["methods"][m][v] for r in rr) for v in ("active","accepted","forced_active","active_bouts")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,forced_active_fraction_all=z["forced_active"]/n);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    details=[f[2] for f in folds]
    policy_summary={}
    for m in ("dual_single","dual_calibrated_dwell"):
        p=[r["policies"][m] for r in details]
        policy_summary[m]=dict(enabled_folds=sum(q["enabled"] for q in p),shift_enabled_folds=sum(q["shift_enabled"] for q in p),
          dwell_counts=dict(Counter(str(q["dwell"]) for q in p)),
          mean_activity=float(np.mean([q["activity"] for q in p])),mean_class_conf=float(np.mean([q["class_conf"] for q in p])),
          mean_shift_margin=float(np.mean([q["shift_margin"] for q in p])),
          maximum_calibration_worst_idle=max(q["calibration_worst_idle"] for q in p),
          maximum_calibration_worst_rest=max(q["calibration_worst_rest"] for q in p),
          mean_calibration_correct_active=[float(np.mean([q["calibration_correct_active"][i] for q in p])) for i in (0,1)])
    d=dict(version="1.8.0",participants=9,labels=LABELS,noise_sd_uv=NOISE,
      protocol="Same historical held-person T/E folds, continuous noise seeds, montage, labels, target first T run, rest groups and T augmentation as v1.7. Independent binary activity head + active-only causal Transformer; grouped OOF motor mix/temperature and constrained clean/noisy/rest worst-group threshold search. Full E chronology; no cues used in prediction. Historical v1.6/v1.7 control aggregates copied, not refit. No commands.",
      control=dict(version="1.7.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=False,methods=CONTROL_MAP),
      architecture=dict(context=CONTEXT,width=WIDTH,layers=LAYERS,heads=HEADS,source_epochs=a.epochs),
      rest_split=dict(train=list(TRAIN_REST),validation=list(VALID_REST),test=list(TEST_REST),test_recordings=len(re)),
      budgets=dict(idle=IDLE_BUDGET,rest=REST_BUDGET),personal_weights=dict(Counter(str(r["w"]) for r in details)),policies=policy_summary,
      timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fit_wall_seconds=float(np.mean([r["fit_seconds"] for r in details])),
      scored_stream_windows=sum(r["n_scored"] for r in details),score_ms_per_stream_window=1000*sum(r["score_seconds"] for r in details)/sum(r["n_scored"] for r in details)),
      noise=noise,external_rest_test=rest)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d);summarize(d)

if __name__=="__main__":main()
