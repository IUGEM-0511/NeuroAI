"""v1.7 matched historical control and causal Transformer experiment.

v1.6 combined control is the immutable saved result, NOT a fresh refit.
New candidates share each held-person split, E timeline and noise realization.
"""
import argparse,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,quality,LABELS,A_IX,WINDOW,epochs_at
from .command_model import concat
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .hybrid_benchmark import rest_raw
from .adaptive_benchmark import fetch_rest_set
from .transfer_model import fit_alignment
from .sample_efficient import aligned_vectors
from .noise_aware import fit_background
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .robust_transfer import trial_split,fit_temperature,temperature_scale
from .signal_guard import SignalShiftGuard,shift_features
from .algorithm_lab import choose_policy,joint_decisions
from .temporal_transformer import (CONTEXT,WIDTH,LAYERS,HEADS,EPOCHS,fit_source_transformer,
                                   encoder_features,fit_personal_heads,choose_personal_weight,
                                   shift_strata,choose_adaptive_policy,adaptive_decisions)

NOISE=(0,10)
NEW_METHODS=("source_transformer","pooled_temporal","personal_fixed","personal_adaptive")
FORCED=("source_transformer","pooled_temporal","personal")
CONTROL="v16_combined"
METHODS=(CONTROL,)+NEW_METHODS
BASE_REF="benchmarks/v1.6.0/metrics.json"
BASE_COMMIT="b5638a45252159ab1e4514731f645280343ed9a4"


def describe_valid(x):
    return descriptors(x,np.ones(len(x),bool))


def transform_windows(w,ok,ref,guard):
    v=w[ok];f=describe_valid(v)
    return dict(z=aligned_vectors(f,ref),ok=ok,strata=shift_strata(shift_features(v),guard.upper))


def noise_stream(signal,ends,sd,rng,ref,guard):
    # Exactly the v1.6 E noise generation protocol when sd=10 and seed matches.
    if sd:
        x=signal.copy();x[:,A_IX]+=rng.normal(0,sd,(len(x),len(A_IX)))
    else:x=signal
    w=epochs_at(x,ends,A_IX);ok=quality(w)
    return transform_windows(w,ok,ref,guard)


def prepare(cache,s):
    source=[];first=[];rng=np.random.default_rng(17100+s);start=perf_counter()
    for i,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,w,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);truth[~ok]=-1
        if not source:
            ff=describe_valid(w[ok]);ref=fit_alignment(ff);guard=SignalShiftGuard.fit(w[ok])
            clean=dict(z=aligned_vectors(ff,ref),ok=ok,strata=shift_strata(shift_features(w[ok]),guard.upper))
            nref=int(ok.sum())
            trial=np.searchsorted(starts,ends-1,side="right")-1
            inside=(trial>=0)&(ends-WINDOW>=starts[np.maximum(trial,0)])
        else:clean=transform_windows(w,ok,ref,guard)
        # The first run has fixed 10 uV augmentation for personal calibration;
        # later source runs use a fixed seeded random continuous 5–15 uV SD.
        sd=10. if not source else float(rng.uniform(5,15))
        noisy=noise_stream(signal,ends,sd,rng,ref,guard)
        for level,r in enumerate((clean,noisy)):
            r["truth"]=truth
            if not source:first.append({**r,"trial":trial,"inside":inside,"condition":level})
        source.extend((clean,noisy))
    if len(source)!=12 or len(first)!=2:raise ValueError("Six paired T runs required.")
    print("Prepared chronological T",s,round(perf_counter()-start,1),flush=True)
    return dict(subject=s,source=source,first=first,ref=ref,guard=guard,nref=nref)


def rest_record(cache,job):
    s,r,sub=job;x,ok,_=rest_raw(Path(cache)/"rest"/f"S{s:03d}R{r:02d}.edf")
    if sub:x=x[::4];ok=ok[::4]
    w=x[ok]
    return dict(eye=r,ok=ok,raw=describe_valid(w),diag=shift_features(w))


def rest_set(cache,people,sub):
    with ThreadPoolExecutor(max_workers=3) as pool:
        out=list(pool.map(lambda j:rest_record(cache,j),[(s,r,sub) for s in people for r in (1,2)]))
    print("Prepared rest",len(people),"people",flush=True)
    return out


def rest_vector(r,ref,guard):
    return dict(z=aligned_vectors(r["raw"],ref),ok=r["ok"],strata=shift_strata(r["diag"],guard.upper),eye=r["eye"])


def target_records(encoder,local):
    out=[]
    for r in local["first"]:
        # Entire window contained in a trial; gaps reset history. E inference
        # does NOT receive trial boundaries. Source encoder already frozen.
        held=r["ok"]&r["inside"];ix=held[r["ok"]];y=r["truth"][held]
        z=r["z"][ix];p,f=encoder_features(encoder,z,held);m=y>=0
        out.append(dict(z=z[m],f=f[m],p=p[m],y=y[m],trial=r["trial"][held][m],
                        strata=r["strata"][ix][m],condition=np.full(m.sum(),r["condition"],int)))
    return {k:np.concatenate([r[k] for r in out]) for k in out[0]}


def encoded_rest(encoder,records,ref,guard):
    out=[]
    for r in records:
        q=rest_vector(r,ref,guard);q["p"],q["f"]=encoder_features(encoder,q["z"],q["ok"]);out.append(q)
    return out


def stack(records,key):return np.concatenate([r[key] for r in records])


def train_person(sx,sy,sz,target,mask,rest):
    heads=fit_personal_heads(sx,sy,target["f"][mask],target["y"][mask])
    bg=fit_background(sz,sy,target["z"][mask],target["y"][mask],rest)
    return heads,bg


def calibrate(encoder,sx,sy,sz,local,rt,rv):
    target=target_records(encoder,local)
    y=target["y"];condition=target["condition"];ss=target["strata"]
    oof_pool=np.empty((len(y),5));oof_local=np.empty_like(oof_pool);oof_bg=np.empty(len(y))
    rest_folds=[]
    for v in trial_split(y,target["trial"]):
        heads,bg=train_person(sx,sy,sz,target,~v,rt)
        oof_pool[v],oof_local[v]=heads.components(target["f"][v]);oof_bg[v]=bg.predict(target["z"][v])[:,1]
        for r in rv:
            p,l=heads.components(r["f"])
            rest_folds.append(dict(source=r["p"],pooled=p,local=l,a=bg.predict(r["z"])[:,1],s=r["strata"]))
    weight=choose_personal_weight(y,oof_pool,oof_local)
    raw={"source_transformer":target["p"],"pooled_temporal":oof_pool,"personal":(1-weight)*oof_pool+weight*oof_local}
    rest_raw={"source_transformer":stack(rest_folds,"source"),"pooled_temporal":stack(rest_folds,"pooled"),
              "personal":(1-weight)*stack(rest_folds,"pooled")+weight*stack(rest_folds,"local")}
    a=stack(rest_folds,"a");rs=stack(rest_folds,"s")
    clean=condition==0;temps={};fixed={}
    for k,p in raw.items():
        t=fit_temperature(y,p);temps[k]=t
        p=temperature_scale(p,t);rp=temperature_scale(rest_raw[k],t)
        fixed[k]=choose_policy(y[clean],p[clean],oof_bg[clean],ss[clean]==0,rp,a,rs==0)
    p=temperature_scale(raw["personal"],temps["personal"]);rp=temperature_scale(rest_raw["personal"],temps["personal"])
    adaptive=choose_adaptive_policy(y,p,oof_bg,ss,rp,a,rs)
    heads,bg=train_person(sx,sy,sz,target,np.ones(len(y),bool),rt)
    return heads,bg,weight,temps,fixed,adaptive,dict(calibration_clean=int(clean.sum()),calibration_noisy=int((~clean).sum()),
                                                     adaptive=adaptive,weight=weight)


def predict(encoder,heads,bg,weight,temps,fixed,adaptive,stream):
    p,f=encoder_features(encoder,stream["z"],stream["ok"]);pool,local=heads.components(f)
    raw={"source_transformer":p,"pooled_temporal":pool,"personal":(1-weight)*pool+weight*local}
    a=bg.predict(stream["z"])[:,1];s=stream["strata"]
    f_out={};d_out={}
    for k,q in raw.items():
        scores=temperature_scale(q,temps[k]);pol=fixed[k]
        name="personal_fixed" if k=="personal" else k
        f_out[name]=scores.argmax(1)
        d_out[name]=joint_decisions(scores,pol["confidence"],a,pol["activity"],s==0)
        if k=="personal":
            f_out["personal_adaptive"]=f_out[name]
            d_out["personal_adaptive"]=adaptive_decisions(scores,a,s,adaptive)
    return f_out,d_out


def fold(cache,rows,s,rest_train,rest_valid,rest_test,epochs):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s)
    source=[v for r in rows if r["subject"]!=s for v in r["source"]]
    encoder,sx,sy,sz=fit_source_transformer(source,seed=17000+s,epochs=epochs)
    print("Trained source causal Transformer",s,round(perf_counter()-start,1),flush=True)
    ref,guard=local["ref"],local["guard"]
    rt=aligned_vectors(concat([r["raw"] for r in rest_train]),ref)
    rv=encoded_rest(encoder,rest_valid,ref,guard)
    heads,bg,w,temps,pol,ad,detail=calibrate(encoder,sx,sy,sz,local,rt,rv)
    detail["fit_wall_seconds"]=perf_counter()-start
    print("Calibrated target",s,"personal weight",w,"shift enabled",ad["1"]["enabled"],flush=True)
    by={str(k):dict(y=[],n=0,forced={m:[] for m in NEW_METHODS},dec={m:[] for m in NEW_METHODS},strata=[]) for k in NOISE}
    rng={k:np.random.default_rng(160000+100*k+s) for k in NOISE}
    score_time=0.;scored=0
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,clean,base_ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=base_ok&(truth>=0)
        for k in NOISE:
            ts=perf_counter()
            stream=transform_windows(clean,base_ok,ref,guard) if k==0 else noise_stream(signal,ends,k,rng[k],ref,guard)
            f,d=predict(encoder,heads,bg,w,temps,pol,ad,stream)
            score_time+=perf_counter()-ts;scored+=int(stream["ok"].sum())
            ok=stream["ok"];use=original[ok];r=by[str(k)]
            r["n"]+=int(original.sum());r["y"].append(truth[original&ok]);r["strata"].append(stream["strata"][use])
            for m in NEW_METHODS:r["forced"][m].append(f[m][use]);r["dec"][m].append(d[m][use])
    for r in by.values():
        for k in ("y","strata"):r[k]=np.concatenate(r[k])
        for k in ("forced","dec"):r[k]={m:np.concatenate(v) for m,v in r[k].items()}
    rest={}
    for r in rest_test:
        stream=rest_vector(r,ref,guard);f,d=predict(encoder,heads,bg,w,temps,pol,ad,stream)
        out=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={m:dict(active=0,accepted=0,forced_active=0) for m in NEW_METHODS}))
        out["n"]+=len(stream["ok"]);out["valid"]+=int(stream["ok"].sum())
        for m in NEW_METHODS:
            z=out["methods"][m];z["active"]+=int((d[m]>0).sum());z["accepted"]+=int((d[m]>=0).sum());z["forced_active"]+=int((f[m]>0).sum())
    detail.update(score_seconds=score_time,scored_stream_windows=scored,total_fold_wall_seconds=perf_counter()-start)
    print("Scored E + rest",s,round(detail["total_fold_wall_seconds"],1),flush=True)
    return by,rest,detail


def summarize(d):
    for k,r in d["noise"].items():
        print("E",k,[(m,round(100*x["forced"]["mean_subject_balanced_accuracy"],2),
                       round(100*x["joint"]["correct_active_fraction_quality_valid"],2)) for m,x in r["methods"].items()],flush=True)
    for k,r in d["external_rest_test"].items():
        print("Rest",k,[(m,round(100*x["active_fraction_all"],4)) for m,x in r["methods"].items()],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true")
    ap.add_argument("--output",default="reports/v1.7.0/metrics.json");ap.add_argument("--control",default=BASE_REF)
    ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS)
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="1.6.0" or control["participants"]!=9 or set(control["noise"])!={"0","10"}:raise ValueError("Expected v1.6 full control.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    rt=rest_set(a.cache,TRAIN_REST,True);rv=rest_set(a.cache,VALID_REST,False);re=rest_set(a.cache,TEST_REST,False)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        folds=list(pool.map(lambda s:fold(a.cache,rows,s,rt,rv,re,a.epochs),range(1,10)))
    noise={}
    for k in map(str,NOISE):
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs);strata=stack(rs,"strata")
        group=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rs,1)])
        c=control["noise"][k]
        if n!=c["original_windows"] or len(y)!=c["quality_valid"]:raise ValueError("Control window counts differ.")
        methods={CONTROL:c["methods"]["combined"]}
        for m in NEW_METHODS:
            f=np.concatenate([r["forced"][m] for r in rs]);d=np.concatenate([r["dec"][m] for r in rs])
            methods[m]=dict(forced=metrics(y,f,group,5),joint=policy_metrics(y,d,n))
            if m=="personal_adaptive" and (d[strata==-1]>=0).any():raise ValueError("Gross shift must abstain.")
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,strata_counts={str(v):int((strata==v).sum()) for v in (-1,0,1)})
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rr=[f[1][k] for f in folds];n=sum(r["n"] for r in rr);valid=sum(r["valid"] for r in rr);c=control["external_rest_test"][eye]
        if n!=c["model_windows"] or valid!=c["quality_valid"]:raise ValueError("Control rest window counts differ.")
        methods={CONTROL:c["methods"]["combined"]}
        for m in NEW_METHODS:
            q={v:sum(r["methods"][m][v] for r in rr) for v in ("active","accepted","forced_active")}
            q.update(active_fraction_all=q["active"]/n,coverage_all=q["accepted"]/n,forced_active_fraction_all=q["forced_active"]/n);methods[m]=q
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    details=[f[2] for f in folds]
    d=dict(version="1.7.0",participants=9,labels=LABELS,noise_sd_uv=NOISE,
           protocol="Historical nine held-person-out BNCI 2a T/E folds, target first T run only. Causal four-window attention, frozen backbone, pooled and personalized heads; T-only grouped OOF adaptive strata policy. Same E grid, original quality-valid labels, continuous noise seeds and held-out rest groups as v1.6. Frozen historical combined metrics copied, not retrained. All new candidates evaluated on identical E windows. No commands.",
           control=dict(version="1.6.0",method="combined",source_commit=BASE_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=False),
           architecture=dict(context=CONTEXT,width=WIDTH,layers=LAYERS,heads=HEADS,source_epochs=a.epochs),
           rest_split=dict(train=list(TRAIN_REST),validation=list(VALID_REST),test=list(TEST_REST),test_recordings=len(re)),
           personal_weights=dict(Counter(str(r["weight"]) for r in details)),
           adaptive_enabled_folds={str(k):sum(r["adaptive"][str(k)]["enabled"] for r in details) for k in (0,1)},
           mean_calibration_windows={k:float(np.mean([r[k] for r in details])) for k in ("calibration_clean","calibration_noisy")},
           timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fit_wall_seconds=float(np.mean([r["fit_wall_seconds"] for r in details])),
                        scored_stream_windows=sum(r["scored_stream_windows"] for r in details),
                        score_ms_per_stream_window=1000*sum(r["score_seconds"] for r in details)/sum(r["scored_stream_windows"] for r in details)),
           noise=noise,external_rest_test=rest)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d);summarize(d)

if __name__=="__main__":main()
