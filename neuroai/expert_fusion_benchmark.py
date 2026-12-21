"""Full v2.0 benchmark: independent spatial/geometry/temporal experts and quality fusion."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from .command_data import download_dataset,runs,stream_truth,LABELS,WINDOW,A_IX,epochs_at,quality
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .robust_transfer import trial_split
from .temporal_benchmark import stack
from .transfer_model import fit_alignment,align
from .sample_efficient import aligned_vectors
from .signal_guard import SignalShiftGuard
from .temporal_transformer import shift_strata
from .dual_stage import (fit_activity,fit_motor_heads,choose_motor_weight,motor_temperature,temperature4,forced_states,IDLE_BUDGET,REST_BUDGET)
from .robust_activity import RobustReference,choose_dynamic,dynamic_decisions
from .robust_activity_benchmark import pack_raw,make_perturbed,rest_records
from .expert_fusion import (EXPERTS,CONTEXT,EPOCHS,WIDTH,WEIGHT_FLOOR,REG,FilterBankCSP,tcn_input,fit_tcn,equal_weights,fit_quality_weights,eog_contamination)

CONDITIONS=("0","10","mixed","eog")
CONTROL_FILE="benchmarks/v1.9.0/metrics.json"
CONTROL_COMMIT="f3c4e979464316d38e862267ae75b2c3141ed947"
FUSIONS=("equal_fusion","fixed_fusion","quality_fusion")
SCORES=EXPERTS+FUSIONS
METHODS=SCORES+("quality_dynamic",)
SCORE_MAP={**{k:k for k in SCORES},"quality_dynamic":"quality_fusion"}

def vector(r,ref,guard,rob):
    cov,p=align(r["raw"],ref)
    z=aligned_vectors(r["raw"],ref)
    return dict(geometry=z,cv=cov,tx=tcn_input(z,r["spectral"],rob),ok=r["ok"],
        strata=shift_strata(r["diag"],guard.upper),severity=rob.severity(r["diag"]))

def prep(cache,s):
    start=perf_counter();first=[];streams=[];labeled=[];rng=np.random.default_rng(17100+s);mixrng=np.random.default_rng(19100+s)
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,w,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);truth[~ok]=-1;clean=pack_raw(w,ok)
        if not streams:
            ref=fit_alignment(clean["raw"]);guard=SignalShiftGuard.fit(w[ok]);rob=RobustReference.fit(clean["spectral"],clean["diag"])
            trial=np.searchsorted(starts,ends-1,side="right")-1;inside=(trial>=0)&(ends-WINDOW>=starts[np.maximum(trial,0)])
        sd=10. if not streams else float(rng.uniform(5,15))
        raw=(clean,make_perturbed(signal,ends,sd,rng),make_perturbed(signal,ends,0,mixrng,True))
        per=[]
        for g,r in enumerate(raw):
            q=vector(r,ref,guard,rob);q.update(truth=truth,group=g)
            m=truth[q["ok"]]>=0
            labeled.append(dict(geometry=q["geometry"][m],cv=q["cv"][m],y=truth[q["ok"]][m]))
            if not streams:first.append({**q,"trial":trial,"inside":inside})
            per.append({k:q[k] for k in ("tx","ok","truth")})
        streams.extend(per)
    if len(streams)!=18 or len(first)!=3:raise ValueError("Need six task runs and three conditions.")
    print("Prepared v2.0 T",s,round(perf_counter()-start,1),flush=True)
    return dict(subject=s,source=streams,first=first,ref=ref,guard=guard,rob=rob,**{k:stack(labeled,k) for k in labeled[0]})

def feature(q,csp,enc):
    return {**q,"fbcsp":csp.transform(q["cv"]),"tcn":enc.transform(q["tx"],q["ok"])}

def target_streams(local,csp,enc):
    out=[]
    for r in local["first"]:
        ok=r["ok"]&r["inside"];ix=ok[r["ok"]]
        q={k:r[k][ix] for k in ("geometry","cv","tx","strata","severity")}
        q.update(ok=ok,truth=r["truth"],trial=r["trial"],group=r["group"])
        out.append(feature(q,csp,enc))
    return out

def label_rows(records):
    out=[]
    for r in records:
        y=r["truth"][r["ok"]];m=y>=0
        out.append({**{k:r[k][m] for k in EXPERTS},"y":y[m],"trial":r["trial"][r["ok"]][m]})
    return {k:stack(out,k) for k in out[0]}

def train_heads(src,t,mask,rt):
    out={}
    y=src["y"];ty=t["y"];sa=y>0;ta=mask&(ty>0)
    for k in EXPERTS:
        a=fit_activity(src[k],y,t[k][mask],ty[mask],rt[k])
        p,l=fit_motor_heads(src[k][sa],y[sa],t[k][ta],ty[ta]);out[k]=(a,p,l)
    return out

def predict(heads,q):
    a=[];p=[];l=[]
    for k in EXPERTS:
        ha,hp,hl=heads[k];a.append(ha.predict(q[k])[:,1]);p.append(hp.predict(q[k]));l.append(hl.predict(q[k]))
    return dict(a=np.stack(a,axis=1),p=np.stack(p,axis=1),l=np.stack(l,axis=1))

def score_proba(h,w,temp):
    q=np.stack([temperature4((1-w[i])*h["p"][:,i]+w[i]*h["l"][:,i],temp[i]) for i in range(3)],axis=1)
    return h["a"],q

def components(a,q,severity,fusions):
    out={k:(a[:,i],q[:,i]) for i,k in enumerate(EXPERTS)}
    weights={}
    for k,f in fusions.items():
        aa,qq,aw,mw=f.fuse(a,q,severity);out[k]=(aa,qq);weights[k]=(aw,mw)
    return out,weights

def calibrate(local,csp,enc,src,rt,rv):
    ts=target_streams(local,csp,enc);t=label_rows(ts);y=t["y"];rec=[]
    for mask in trial_split(y,t["trial"]):
        h=train_heads(src,t,~mask,rt);ids=np.unique(t["trial"][mask])
        for r in ts:
            held=r["ok"]&np.isin(r["trial"],ids);ix=held[r["ok"]]
            if held.any():
                q={k:r[k][ix] for k in (*EXPERTS,"strata","severity")}
                q.update(ok=held,truth=r["truth"],group=r["group"]);rec.append({**{k:q[k] for k in ("ok","truth","group","strata","severity")},**predict(h,q)})
        for r in rv:rec.append({**{k:r[k] for k in ("ok","truth","group","strata","severity")},**predict(h,r)})
    yy=[];pool=[];person=[]
    for r in rec:
        if r["group"]>=3:continue
        y0=r["truth"][r["ok"]];m=y0>0;yy.append(y0[m]);pool.append(r["p"][m]);person.append(r["l"][m])
    yy=np.concatenate(yy);p=np.concatenate(pool);l=np.concatenate(person)
    w=[choose_motor_weight(yy,p[:,i],l[:,i]) for i in range(3)]
    temp=[motor_temperature(yy,(1-w[i])*p[:,i]+w[i]*l[:,i]) for i in range(3)]
    all_a=[];all_q=[];all_s=[];all_y=[];all_g=[]
    for r in rec:
        a,q=score_proba(r,w,temp);r.update(a=a,q=q);y0=r["truth"][r["ok"]]
        m=(y0>=0) if r["group"]<3 else np.ones(len(y0),bool)
        all_a.append(a[m]);all_q.append(q[m]);all_s.append(r["severity"][m]);all_y.append(y0[m]);all_g.append(np.full(m.sum(),r["group"]))
    args=[np.concatenate(v) for v in (all_a,all_q,all_s,all_y,all_g)]
    fs=dict(equal_fusion=equal_weights(),fixed_fusion=fit_quality_weights(*args,dynamic=False),quality_fusion=fit_quality_weights(*args,dynamic=True))
    for r in rec:r["components"],_=components(r["a"],r["q"],r["severity"],fs)
    policies={}
    for k in METHODS:
        sc=SCORE_MAP[k];rs=[{**{v:r[v] for v in ("ok","truth","group","strata","severity")},"a":r["components"][sc][0],"q":r["components"][sc][1]} for r in rec]
        policies[k]=choose_dynamic(rs,**({"slopes":(0.,)} if k!="quality_dynamic" else {}))
    h=train_heads(src,t,np.ones(len(y),bool),rt)
    return h,w,temp,fs,policies

def score(q,csp,enc,heads,w,temp,fs,policies):
    q=feature(q,csp,enc);a,m=score_proba(predict(heads,q),w,temp);cs,weights=components(a,m,q["severity"],fs)
    forced={k:forced_states(a,m) for k,(a,m) in cs.items()}
    decisions={k:dynamic_decisions(*cs[SCORE_MAP[k]],q["strata"],q["severity"],q["ok"],p) for k,p in policies.items()}
    return forced,cs,weights,decisions

def eog_block(path):
    """Third unlabeled baseline block is documented eye-motion recording.
    Eval sessions all must have complete three distinct baseline blocks.
    Use last three channels (22 EEG, 3 EOG); no task EEG/labels in injection source.
    """
    d=np.atleast_1d(loadmat(path,struct_as_record=False,squeeze_me=True)["data"])
    if len(d)!=9 or any(np.atleast_1d(r.y).size for r in d[:3]) or d[2].X.shape[1]!=25 or d[2].fs!=250:
        raise ValueError("Expected complete independent EOG baseline.")
    z=d[2].X[:,22:25];z=z[np.isfinite(z).all(1)]
    if len(z)<2500:raise ValueError("Insufficient finite EOG baseline.")
    return z

def fold(cache,rows,s,rt_raw,rv_raw,re_raw,epochs):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s);others=[r for r in rows if r["subject"]!=s]
    src={k:stack(others,k) for k in ("geometry","cv","y")}
    csp=FilterBankCSP.fit(src["cv"],src["y"]);src["fbcsp"]=csp.transform(src.pop("cv"))
    enc,src["tcn"],sy=fit_tcn([r for p in others for r in p["source"]],seed=20000+s,epochs=epochs)
    if not np.array_equal(sy,src["y"]):raise ValueError("Expert source row mismatch.")
    print("Spatial + TCN experts trained",s,round(perf_counter()-start,1),flush=True)
    v=lambda r:vector(r,local["ref"],local["guard"],local["rob"])
    rr=[feature(v(r),csp,enc) for r in rt_raw]
    rt={k:np.concatenate([r[k][::4] for r in rr]) for k in EXPERTS}
    rv=[]
    for r in rv_raw:
        q=feature(v(r),csp,enc);q.update(truth=np.full(len(q["ok"]),-1,int),group=r["eye"]+2);rv.append(q)
    heads,w,temp,fs,policies=calibrate(local,csp,enc,src,rt,rv)
    print("Calibrated",s,"quality weights",np.round(fs["quality_fusion"].activity,2).tolist(),np.round(fs["quality_fusion"].motor,2).tolist(),round(perf_counter()-start,1),flush=True)
    by={k:dict(y=[],n=0,f={m:[] for m in SCORES},a={m:[] for m in SCORES},motor={m:[] for m in SCORES},d={m:[] for m in METHODS},strata=[],severity=[],aw=[],mw=[]) for k in CONDITIONS}
    white=np.random.default_rng(161000+s);mixed=np.random.default_rng(19500+s);erng=np.random.default_rng(20300+s)
    path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat";eog=eog_block(path)
    for _,signal,starts,y,bad in runs(path,"a"):
        ends,w0,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=ok&(truth>=0)
        x=signal.copy();x[:,A_IX]+=eog_contamination(eog,len(x),erng);ew=epochs_at(x,ends,A_IX)
        raws=(pack_raw(w0,ok),make_perturbed(signal,ends,10,white),make_perturbed(signal,ends,0,mixed,True),pack_raw(ew,quality(ew)))
        for k,raw in zip(CONDITIONS,raws):
            q=v(raw);f,cs,weights,d=score(q,csp,enc,heads,w,temp,fs,policies)
            o=by[k];use=original[q["ok"]];o["n"]+=int(original.sum());o["y"].append(truth[original&q["ok"]]);o["strata"].append(q["strata"][use]);o["severity"].append(q["severity"][use])
            aw,mw=weights["quality_fusion"];o["aw"].append(aw[use]);o["mw"].append(mw[use])
            for z,(a,m) in cs.items():o["f"][z].append(f[z][use]);o["a"][z].append(a[use]);o["motor"][z].append(m.argmax(1)[use]+1)
            for z in METHODS:o["d"][z].append(d[z][original&q["ok"]])
    for o in by.values():
        for k in ("y","strata","severity","aw","mw"):o[k]=np.concatenate(o[k])
        for k in ("f","a","motor","d"):o[k]={m:np.concatenate(z) for m,z in o[k].items()}
    rest={}
    for r in re_raw:
        q=v(r);f,cs,weights,d=score(q,csp,enc,heads,w,temp,fs,policies)
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={k:dict(active=0,accepted=0,forced_active=0,active_bouts=0) for k in METHODS}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for k,p in d.items():
            z=o["methods"][k];z["active"]+=int((p>0).sum());z["accepted"]+=int((p>=0).sum());z["forced_active"]+=int((f[SCORE_MAP[k]]>0).sum())
            z["active_bouts"]+=int(((p>0)&(p!=np.r_[-1,p[:-1]])).sum())
    print("Scored v2.0",s,round(perf_counter()-start,1),flush=True)
    return by,rest,dict(policies=policies,weight=w,wall_seconds=perf_counter()-start,
        fusion={k:dict(activity=z.activity.tolist(),motor=z.motor.tolist(),dynamic=z.dynamic) for k,z in fs.items()})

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
                motor_mean_subject_ba=float(np.mean([balanced_accuracy_score(r["y"][r["y"]>0],r["motor"][m][r["y"]>0]) for r in rs])))
        for m in METHODS:
            f=np.concatenate([r["f"][SCORE_MAP[m]] for r in rs]);d=np.concatenate([r["d"][m] for r in rs])
            if (d[s==-1]>=0).any():raise ValueError("Gross shift acceptance.")
            methods[m]=dict(forced=metrics(y,f,g,5),joint=policy_metrics(y,d,n))
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,stages=stage,strata_counts={str(i):int((s==i).sum()) for i in (-1,0,1)},
            quality=dict(mean_severity=float(stack(rs,"severity").mean()),mean_activity_weights=stack(rs,"aw").mean(0).tolist(),mean_motor_weights=stack(rs,"mw").mean(0).tolist()))
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rs=[f[1][k] for f in folds];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs);hist=control["external_rest_test"][eye]
        if n!=hist["model_windows"] or valid!=hist["quality_valid"]:raise ValueError("Rest count mismatch.")
        methods=dict(hist["methods"])
        for m in METHODS:
            z={k:sum(r["methods"][m][k] for r in rs) for k in ("active","accepted","forced_active","active_bouts")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,forced_active_fraction_all=z["forced_active"]/n);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    policies={}
    for m in METHODS:
        p=[f[2]["policies"][m] for f in folds]
        policies[m]=dict(enabled_folds=sum(q["enabled"] for q in p),slope_counts=dict(Counter(str(q["slope"]) for q in p)),dwell_counts=dict(Counter(str(q["dwell"]) for q in p)),
            max_calibration_idle=max(q["calibration_worst_idle"] for q in p),max_calibration_rest=max(q["calibration_worst_rest"] for q in p),
            mean_calibration_correct_active=[float(np.mean([q["calibration_correct_active"][j] for q in p])) for j in range(3)])
    mixes={}
    for m in FUSIONS:
        z=[f[2]["fusion"][m] for f in folds]
        mixes[m]=dict(mean_activity_endpoints=np.mean([r["activity"] for r in z],axis=0).tolist(),mean_motor_endpoints=np.mean([r["motor"] for r in z],axis=0).tolist(),quality_supported_folds=sum(r["dynamic"] for r in z))
    return dict(version="2.0.0",participants=9,labels=LABELS,conditions=CONDITIONS,experts=EXPERTS,
        protocol="Same historical BNCI2a T/E folds, 17 channels, 250 Hz, completed 1.5s windows/0.5s stride, target first T run only. Exact v1.9 clean/white/mixed perturbations. Additional E-only stress using separate recorded EOG eye-motion baseline mixed into EEG with fixed frontal coefficients; not naturally measured EEG artifacts. Geometry, source-only filter-bank CSP, and source-only causal TCN; separate activity/motor heads, held-trial T OOF mixture & calibration, disjoint validation rest, continuous fixed-reference quality. E full timeline; no cue/condition labels to decoder. Historical controls copied for original conditions, not refit; EOG no historical controls; no commands.",
        control=dict(version="1.9.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=False),
        architecture=dict(context=CONTEXT,tcn_width=WIDTH,source_epochs=epochs,weight_floor=WEIGHT_FLOOR,mixture_regularization=REG),
        rest_split=dict(train=list(TRAIN_REST),validation=list(VALID_REST),test=list(TEST_REST),test_recordings=2*len(TEST_REST)),
        budgets=dict(idle=IDLE_BUDGET,rest=REST_BUDGET),policies=policies,mixtures=mixes,noise=noise,external_rest_test=rest,
        timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fold_wall_seconds=float(np.mean([f[2]["wall_seconds"] for f in folds]))))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true");ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS);ap.add_argument("--control",default=CONTROL_FILE);ap.add_argument("--output",default="reports/v2.0.0/metrics.json")
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="1.9.0" or control["participants"]!=9 or set(control["noise"])!={"0","10","mixed"}:raise ValueError("Expected v1.9 full controls.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:rows=list(p.map(lambda s:prep(a.cache,s),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rv=rest_records(a.cache,VALID_REST);re=rest_records(a.cache,TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:folds=list(p.map(lambda s:fold(a.cache,rows,s,rt,rv,re,a.epochs),range(1,10)))
    d=aggregate(folds,control,cb,a.epochs,start);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,r in d["noise"].items():
        print(k,"stage",r["stages"],"quality",r["quality"],flush=True)
        print(k,[(m,round(100*z["forced"]["mean_subject_balanced_accuracy"],2),round(100*z["joint"]["idle_active_fraction_quality_valid"],2),round(100*z["joint"]["correct_active_fraction_quality_valid"],2)) for m,z in r["methods"].items()],flush=True)
    print("Rest",[(e,[(m,round(100*z["active_fraction_all"],4)) for m,z in r["methods"].items()]) for e,r in d["external_rest_test"].items()],flush=True)
    print("Mixtures",d["mixtures"],"policies",d["policies"],flush=True)
if __name__=="__main__":main()
