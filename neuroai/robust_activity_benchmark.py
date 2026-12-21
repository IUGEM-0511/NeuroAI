"""v1.9 full 2a T/E benchmark: robust activity and dynamic threshold ablations."""
import argparse,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from .command_data import download_dataset,runs,stream_truth,LABELS,WINDOW,A_IX,epochs_at,quality
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .robust_transfer import trial_split
from .temporal_benchmark import describe_valid,stack
from .hybrid_benchmark import rest_raw
from .transfer_model import fit_alignment
from .sample_efficient import aligned_vectors
from .signal_guard import SignalShiftGuard,shift_features
from .temporal_transformer import shift_strata
from .dual_stage import (EPOCHS,CONTEXT,WIDTH,LAYERS,HEADS,activity_features,fit_activity,fit_motor_encoder,
    motor_features,fit_motor_heads,choose_motor_weight,motor_temperature,temperature4,forced_states,IDLE_BUDGET,REST_BUDGET)
from .robust_activity import (floor_spectral,RobustReference,robust_features,mixed_artifact,fit_consistent,
    choose_dynamic,dynamic_decisions,CONSISTENCY)

CONDITIONS=("0","10","mixed")
CONTROL_FILE="benchmarks/v1.8.0/metrics.json"
CONTROL_COMMIT="20bf3961aa612e99764e2f111641a92adede4e79"
CONTROLS=("v16_combined","v17_personal_fixed","v17_personal_adaptive","dual_single","dual_matched_dwell","dual_calibrated_dwell")
NEW=("legacy_static","robust_linear_static","robust_consistent_static","robust_dynamic")
SCORES=("legacy","robust_linear","robust_consistent")
SCORE_MAP=dict(zip(NEW,(*SCORES,"robust_consistent")))

def pack_raw(w,ok):
    v=w[ok]
    if not len(v):raise ValueError("All windows failed quality screen.")
    return dict(raw=describe_valid(v),spectral=floor_spectral(v),diag=shift_features(v),ok=ok)

def vector(r,ref,guard,rob):
    return dict(z=aligned_vectors(r["raw"],ref),spectral=r["spectral"],ok=r["ok"],
                strata=shift_strata(r["diag"],guard.upper),severity=rob.severity(r["diag"]))

def add_activity(q,rob):
    return {**q,"legacy":activity_features(q["z"],q["ok"]),
            "robust":robust_features(q["z"],q["spectral"],q["ok"],rob)}

def make_perturbed(signal,ends,sd,rng,mixed=False):
    x=signal.copy()
    x[:,A_IX]+=mixed_artifact(len(x),rng) if mixed else rng.normal(0,sd,(len(x),len(A_IX)))
    w=epochs_at(x,ends,A_IX)
    return pack_raw(w,quality(w))

def prep(cache,s):
    start=perf_counter();streams=[];first=[];pairs_a=[];pairs_b=[];rows=[];rng=np.random.default_rng(17100+s);mixrng=np.random.default_rng(19100+s)
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,w,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);truth[~ok]=-1
        clean=pack_raw(w,ok)
        if not streams:
            ref=fit_alignment(clean["raw"]);guard=SignalShiftGuard.fit(w[ok])
            rob=RobustReference.fit(clean["spectral"],clean["diag"])
            trial=np.searchsorted(starts,ends-1,side="right")-1;inside=(trial>=0)&(ends-WINDOW>=starts[np.maximum(trial,0)])
        sd=10. if not streams else float(rng.uniform(5,15))
        variants=(clean,make_perturbed(signal,ends,sd,rng),make_perturbed(signal,ends,0,mixrng,True))
        per=[]
        for g,r in enumerate(variants):
            q=vector(r,ref,guard,rob);q["truth"]=truth;q["group"]=g
            q=add_activity(q,rob)
            take=truth[q["ok"]]>=0
            rows.append(dict(legacy=q["legacy"][take],robust=q["robust"][take],y=truth[q["ok"]][take]))
            if not streams:first.append({**{k:q[k] for k in ("z","spectral","ok","strata","severity","truth","group")},"trial":trial,"inside":inside})
            # Retain only motor source clean/white chronology exactly as v1.8.
            per.append(q)
        for q in per[1:]:
            both=per[0]["ok"]&q["ok"];take=np.flatnonzero(both)[::3]
            if len(take):
                ia=np.cumsum(per[0]["ok"])[take]-1;ib=np.cumsum(q["ok"])[take]-1
                pairs_a.append(per[0]["robust"][ia]);pairs_b.append(q["robust"][ib])
        streams.extend({k:q[k] for k in ("z","ok","truth")} for q in per[:2])
    if len(streams)!=12:raise ValueError("Need six complete T runs.")
    print("Prepared v1.9 T",s,round(perf_counter()-start,1),flush=True)
    return dict(subject=s,source=streams,first=first,ref=ref,guard=guard,rob=rob,
                pairs_a=np.concatenate(pairs_a),pairs_b=np.concatenate(pairs_b),**{k:stack(rows,k) for k in rows[0]})

def rest_one(cache,j):
    s,eye=j;w,ok,_=rest_raw(Path(cache)/"rest"/f"S{s:03d}R{eye:02d}.edf")
    return {**pack_raw(w,ok),"eye":eye}
def rest_records(cache,people):
    with ThreadPoolExecutor(max_workers=3) as p:out=list(p.map(lambda j:rest_one(cache,j),[(s,e) for s in people for e in (1,2)]))
    print("Prepared real rest",len(people),flush=True);return out

def encode(q,encoder,rob):
    return {**add_activity(q,rob),"mx":motor_features(encoder,q["z"],q["ok"])}

def target_streams(local,encoder):
    out=[]
    for r in local["first"]:
        ok=r["ok"]&r["inside"];ix=ok[r["ok"]]
        q={k:r[k][ix] for k in ("z","spectral","strata","severity")}
        q.update(ok=ok,truth=r["truth"],trial=r["trial"],group=r["group"])
        out.append(encode(q,encoder,local["rob"]))
    return out

def labeled(t):
    out=[]
    for r in t:
        y=r["truth"][r["ok"]];m=y>=0
        out.append({**{k:r[k][m] for k in ("legacy","robust","mx")},"y":y[m],"trial":r["trial"][r["ok"]][m],"group":np.full(m.sum(),r["group"])})
    return {k:stack(out,k) for k in out[0]}

def train_heads(src,t,mask,rt,smx,smy):
    l=fit_activity(src["legacy"],src["y"],t["legacy"][mask],t["y"][mask],rt["legacy"])
    heads={}
    for k,pen in (("robust_linear",0.),("robust_consistent",CONSISTENCY)):
        heads[k]=fit_consistent(src["robust"],src["y"],t["robust"][mask],t["y"][mask],rt["robust"],src["pairs_a"],src["pairs_b"],penalty=pen)
    # Motor decoder kept matched to v1.8 training (clean/white target only);
    # all new activity variants share these exact motor scores.
    m=mask&(t["y"]>0)&(t["group"]<2)
    p,u=fit_motor_heads(smx,smy,t["mx"][m],t["y"][m])
    return {"legacy":l,**heads},p,u

def predict(heads,q):
    h,p,l=heads
    return dict(scores={k:h[k].predict(q["legacy" if k=="legacy" else "robust"])[:,1] for k in SCORES},
                p=p.predict(q["mx"]),l=l.predict(q["mx"]))

def substream(r,held):
    ix=held[r["ok"]]
    return {**{k:r[k][ix] for k in ("legacy","robust","mx","strata","severity")},"ok":held,"truth":r["truth"],"group":r["group"]}

def calibrate(local,encoder,src,rt,rv,smx,smy):
    ts=target_streams(local,encoder);t=labeled(ts);y=t["y"];rec=[]
    for mask in trial_split(y,t["trial"]):
        heads=train_heads(src,t,~mask,rt,smx,smy);ids=np.unique(t["trial"][mask])
        for r in ts:
            held=r["ok"]&np.isin(r["trial"],ids)
            if held.any():
                sub=substream(r,held);rec.append({**sub,**predict(heads,sub)})
        for r in rv:rec.append({**{k:r[k] for k in ("ok","truth","group","strata","severity")},**predict(heads,r)})
    yy=[];pp=[];ll=[]
    for r in rec:
        if r["group"]>=2:continue
        y0=r["truth"][r["ok"]];m=y0>0;yy.append(y0[m]);pp.append(r["p"][m]);ll.append(r["l"][m])
    yy=np.concatenate(yy);p=np.concatenate(pp);l=np.concatenate(ll)
    w=choose_motor_weight(yy,p,l);temp=motor_temperature(yy,(1-w)*p+w*l)
    for r in rec:r["q"]=temperature4((1-w)*r["p"]+w*r["l"],temp)
    policies={}
    for k in NEW:
        sc=SCORE_MAP[k];rs=[{**r,"a":r["scores"][sc]} for r in rec]
        policies[k]=choose_dynamic(rs,**({"slopes":(0.,)} if k!="robust_dynamic" else {}))
    heads=train_heads(src,t,np.ones(len(y),bool),rt,smx,smy)
    return heads,w,temp,policies

def score(q,encoder,rob,heads,w,temp,policies):
    q=encode(q,encoder,rob);h=predict(heads,q);m=temperature4((1-w)*h["p"]+w*h["l"],temp)
    f={k:forced_states(h["scores"][k],m) for k in SCORES}
    decisions={k:dynamic_decisions(h["scores"][SCORE_MAP[k]],m,q["strata"],q["severity"],q["ok"],p) for k,p in policies.items()}
    return f,h["scores"],m.argmax(1)+1,decisions

def fold(cache,rows,s,rest_train,rest_valid,rest_test,epochs):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s);others=[r for r in rows if r["subject"]!=s]
    src={k:stack(others,k) for k in ("legacy","robust","y","pairs_a","pairs_b")}
    encoder,smx,smy=fit_motor_encoder([r for p in others for r in p["source"]],seed=18000+s,epochs=epochs)
    ref,guard,rob=local["ref"],local["guard"],local["rob"]
    print("Motor encoder ready",s,round(perf_counter()-start,1),flush=True)
    def v(r):return vector(r,ref,guard,rob)
    rt=[add_activity(v(r),rob) for r in rest_train]
    rt={k:np.concatenate([r[k][::4] for r in rt]) for k in ("legacy","robust")}
    rv=[]
    for r in rest_valid:
        q=encode(v(r),encoder,rob);q.update(truth=np.full(len(q["ok"]),-1,int),group=r["eye"]+2);rv.append(q)
    heads,w,temp,policies=calibrate(local,encoder,src,rt,rv,smx,smy)
    print("Calibrated",s,[(k,p["activity"],p["slope"],p["dwell"]) for k,p in policies.items()],round(perf_counter()-start,1),flush=True)
    by={k:dict(y=[],n=0,f={m:[] for m in SCORES},a={m:[] for m in SCORES},motor=[],d={m:[] for m in NEW},strata=[]) for k in CONDITIONS}
    white=np.random.default_rng(161000+s);mixed=np.random.default_rng(19500+s)
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,w0,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=ok&(truth>=0)
        for k,raw in zip(CONDITIONS,(pack_raw(w0,ok),make_perturbed(signal,ends,10,white),make_perturbed(signal,ends,0,mixed,True))):
            q=v(raw);f,a,m,d=score(q,encoder,rob,heads,w,temp,policies)
            o=by[k];use=original[q["ok"]];o["n"]+=int(original.sum());o["y"].append(truth[original&q["ok"]]);o["motor"].append(m[use]);o["strata"].append(q["strata"][use])
            for z in SCORES:o["f"][z].append(f[z][use]);o["a"][z].append(a[z][use])
            for z in NEW:o["d"][z].append(d[z][original&q["ok"]])
    for o in by.values():
        for k in ("y","motor","strata"):o[k]=np.concatenate(o[k])
        for k in ("f","a","d"):o[k]={m:np.concatenate(z) for m,z in o[k].items()}
    rest={}
    for r in rest_test:
        q=v(r);f,a,m,d=score(q,encoder,rob,heads,w,temp,policies)
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={k:dict(active=0,accepted=0,forced_active=0,active_bouts=0) for k in NEW}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for k,p in d.items():
            z=o["methods"][k];z["active"]+=int((p>0).sum());z["accepted"]+=int((p>=0).sum());z["forced_active"]+=int((f[SCORE_MAP[k]]>0).sum())
            z["active_bouts"]+=int(((p>0)&(p!=np.r_[-1,p[:-1]])).sum())
    print("Scored",s,round(perf_counter()-start,1),flush=True)
    return by,rest,dict(policies=policies,weight=w,wall_seconds=perf_counter()-start)

def aggregate(folds,control,cb,epochs,start):
    noise={}
    for k in CONDITIONS:
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs);s=stack(rs,"strata")
        g=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rs,1)])
        hist=control["noise"].get(k);methods={}
        if hist:
            if n!=hist["original_windows"] or len(y)!=hist["quality_valid"]:raise ValueError("Historical E counts mismatch.")
            methods=dict(hist["methods"])
        stage={}
        for m in SCORES:
            a=np.concatenate([r["a"][m] for r in rs])
            stage[m]=dict(activity_auc_pooled=float(roc_auc_score(y>0,a)),activity_mean_subject_ba=float(np.mean([balanced_accuracy_score(r["y"]>0,r["a"][m]>=.5) for r in rs])),
                          mean_subject_auc=float(np.mean([roc_auc_score(r["y"]>0,r["a"][m]) for r in rs])),
                          idle_positive=float((a[y==0]>=.5).mean()),active_positive=float((a[y>0]>=.5).mean()))
        motor=float(np.mean([balanced_accuracy_score(r["y"][r["y"]>0],r["motor"][r["y"]>0]) for r in rs]))
        for m in NEW:
            f=np.concatenate([r["f"][SCORE_MAP[m]] for r in rs]);d=np.concatenate([r["d"][m] for r in rs])
            if (d[s==-1]>=0).any():raise ValueError("Gross shift acceptance.")
            methods[m]=dict(forced=metrics(y,f,g,5),joint=policy_metrics(y,d,n))
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,activity=stage,motor_mean_subject_ba=motor,strata_counts={str(i):int((s==i).sum()) for i in (-1,0,1)})
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rs=[f[1][k] for f in folds];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs);hist=control["external_rest_test"][eye]
        if n!=hist["model_windows"] or valid!=hist["quality_valid"]:raise ValueError("Rest count mismatch.")
        methods=dict(hist["methods"])
        for m in NEW:
            z={k:sum(r["methods"][m][k] for r in rs) for k in ("active","accepted","forced_active","active_bouts")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,forced_active_fraction_all=z["forced_active"]/n);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    policies={}
    for m in NEW:
        p=[f[2]["policies"][m] for f in folds]
        policies[m]=dict(enabled_folds=sum(q["enabled"] for q in p),slope_counts=dict(Counter(str(q["slope"]) for q in p)),dwell_counts=dict(Counter(str(q["dwell"]) for q in p)),
          max_calibration_idle=max(q["calibration_worst_idle"] for q in p),max_calibration_rest=max(q["calibration_worst_rest"] for q in p),
          mean_calibration_correct_active=[float(np.mean([q["calibration_correct_active"][j] for q in p])) for j in range(3)])
    return dict(version="1.9.0",participants=9,labels=LABELS,conditions=CONDITIONS,
        protocol="Same historical BNCI2a T/E folds, 17 channels, 250 Hz, completed 1.5s windows/0.5s stride, target first T run only, historical clean and white-noise seeds. Extra seeded mixed synthetic artifact condition in T/E (independent seeds). Shared freshly trained active-only motor decoder; matched legacy activity, corrected spectral/causal log-covariance features, source paired perturbation penalty, continuous quality-dependent policy. T trial-disjoint OOF and disjoint validation rest only; E full timeline, no cues. Historical controls copied for original conditions; mixed has no historical controls. Classification only.",
        control=dict(version="1.8.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=False),
        architecture=dict(context=CONTEXT,width=WIDTH,layers=LAYERS,heads=HEADS,source_epochs=epochs,consistency_penalty=CONSISTENCY),
        rest_split=dict(train=list(TRAIN_REST),validation=list(VALID_REST),test=list(TEST_REST),test_recordings=2*len(TEST_REST)),
        budgets=dict(idle=IDLE_BUDGET,rest=REST_BUDGET),policies=policies,noise=noise,external_rest_test=rest,
        timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fold_wall_seconds=float(np.mean([f[2]["wall_seconds"] for f in folds]))))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data");p.add_argument("--preloaded",action="store_true");p.add_argument("--workers",type=int,default=3);p.add_argument("--epochs",type=int,default=EPOCHS);p.add_argument("--control",default=CONTROL_FILE);p.add_argument("--output",default="reports/v1.9.0/metrics.json")
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="1.8.0" or control["participants"]!=9 or set(control["noise"])!={"0","10"}:raise ValueError("Expected full v1.8 controls.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(lambda s:prep(a.cache,s),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rv=rest_records(a.cache,VALID_REST);re=rest_records(a.cache,TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:folds=list(pool.map(lambda s:fold(a.cache,rows,s,rt,rv,re,a.epochs),range(1,10)))
    d=aggregate(folds,control,cb,a.epochs,start);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,r in d["noise"].items():
        print(k,"Activity",r["activity"],flush=True)
        print(k,[(m,round(100*z["forced"]["mean_subject_balanced_accuracy"],2),round(100*z["joint"]["idle_active_fraction_quality_valid"],2),round(100*z["joint"]["correct_active_fraction_quality_valid"],2)) for m,z in r["methods"].items()],flush=True)
    print("Rest",[(eye,[(m,round(100*z["active_fraction_all"],4)) for m,z in r["methods"].items()]) for eye,r in d["external_rest_test"].items()],flush=True)
    print("Policy",d["policies"],flush=True)
if __name__=="__main__":main()
