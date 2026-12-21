"""v1.6 matched algorithm ablations on historical BNCI 2a + PhysioNet rest.

Full chronological E streams, same clean/noise realization for all candidates.
No cue/label accesses in scoring; T-only model and policy selection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from collections import Counter
import numpy as np
from .command_data import download_dataset,runs,stream_truth,quality,LABELS,A_IX,WINDOW,STEP,epochs_at
from .command_model import concat
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid,descriptors
from .hybrid_benchmark import rest_raw
from .adaptive_benchmark import fetch_rest_set
from .transfer_model import fit_alignment
from .sample_efficient import aligned_vectors
from .noise_aware import augment,fit_background
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .robust_transfer import trial_split,fit_temperature,temperature_scale
from .signal_guard import SignalShiftGuard,shift_features
from .algorithm_lab import (CANDIDATES,METHODS,adaptive_filter,fit_paired_denoiser,fit_linear_transfer,
                            fit_riemannian,choose_personal_weight,choose_policy,joint_decisions,
                            compose_scores,ba)

# Two preregistered E conditions, continuous raw-recording noise rather than
# independently perturbing overlapping windows. All methods share each stream.
NOISE=(0,10)
COMPONENTS=("baseline","self_supervised","riemannian","personal","adaptive_filter")


def describe_valid(x):
    return descriptors(x,np.ones(len(x),bool))


def raw_descriptors(w):
    return describe_valid(w),describe_valid(adaptive_filter(w))


def vectors(f,refs):
    return tuple(aligned_vectors(x,r) for x,r in zip(f,refs))


def prepare(cache,s):
    rng=np.random.default_rng(15000+s)
    raw=[];filt=[];aug=[];af=[];ys=[];ays=[];pairs=[]
    n=0
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}T.mat","a"):
        ends,x,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);mask=ok&(truth>=0)
        if not raw:
            all_f=raw_descriptors(x[ok]);refs=tuple(fit_alignment(f) for f in all_f)
            full_z,full_f=vectors(all_f,refs);guard=SignalShiftGuard.fit(x[ok])
            retain=truth[ok]>=0;z=full_z[retain];fz=full_f[retain]
            trial=np.searchsorted(starts,ends-1,side="right")-1
            inside=(trial>=0)&(ends-WINDOW>=starts[np.maximum(trial,0)])
            first=dict(z=full_z,f=full_f,ok=ok,truth=truth,trial=trial,inside=inside,
                       guard=guard.accept(x[ok]))
            first_label_trials=trial[mask];nref=int(ok.sum())
        else:z,fz=vectors(raw_descriptors(x[mask]),refs)
        noisy=augment(x[mask],rng);aok=quality(noisy)
        az,azf=vectors(raw_descriptors(noisy[aok]),refs)
        y=truth[mask]
        raw.append(z);filt.append(fz);aug.append(az);af.append(azf);ys.append(y);ays.append(y[aok])
        pairs.append(np.flatnonzero(aok)+n);n+=len(y)
    if len(raw)!=6:raise ValueError("Six T task runs required.")
    print("Prepared paired T features",s,flush=True)
    return dict(subject=s,z=np.concatenate(raw),f=np.concatenate(filt),a=np.concatenate(aug),af=np.concatenate(af),
                y=np.concatenate(ys),ay=np.concatenate(ays),pair=np.concatenate(pairs),
                tz=raw[0],tf=filt[0],ta=aug[0],taf=af[0],ty=ys[0],tay=ays[0],
                tp=pairs[0],trials=first_label_trials,first=first,refs=refs,guard=guard,nref=nref)


def rest_record(cache,job):
    s,r,sub=job
    x,ok,_=rest_raw(Path(cache)/"rest"/f"S{s:03d}R{r:02d}.edf")
    if sub:x=x[::4];ok=ok[::4]
    w=x[ok];raw,filtered=raw_descriptors(w)
    return dict(eye=r,ok=ok,raw=raw,filtered=filtered,shift=shift_features(w))


def rest_set(cache,subjects,sub):
    with ThreadPoolExecutor(max_workers=2) as p:
        out=list(p.map(lambda j:rest_record(cache,j),[(s,r,sub) for s in subjects for r in (1,2)]))
    print("Prepared rest",len(subjects),"people; subsampled",sub,flush=True)
    return out


def rest_vectors(records,refs,guard):
    result=[]
    for r in records:
        z,f=vectors((r["raw"],r["filtered"]),refs)
        result.append(dict(z=z,f=f,ok=r["ok"],guard=guard.accept_features(r["shift"]),eye=r["eye"]))
    return result


def stack(records,k):
    return np.concatenate([r[k] for r in records])


def setup_sources(src):
    sx=stack(src,"z");sa=stack(src,"a");sf=stack(src,"f");saf=stack(src,"af");sy=stack(src,"y");say=stack(src,"ay")
    # Pair across source participants without ever including target data.
    clean_pairs=np.concatenate([r["z"][r["pair"]] for r in src])
    assert len(clean_pairs)==len(sa)
    start=perf_counter();enc=fit_paired_denoiser(clean_pairs,sa)
    sx=np.concatenate([sx,sa]);sf=np.concatenate([sf,saf]);sy=np.concatenate([sy,say])
    ssl=enc.features(sx)
    return dict(z=sx,f=sf,y=sy,ssl=ssl,enc=enc,ssl_pretrain_seconds=perf_counter()-start)


def fit_models(src,local,mask,rest):
    aug=mask[local["tp"]]
    z=np.concatenate([local["tz"][mask],local["ta"][aug]])
    f=np.concatenate([local["tf"][mask],local["taf"][aug]])
    y=np.concatenate([local["ty"][mask],local["tay"][aug]])
    times={};models={}
    jobs={
        "baseline":lambda:fit_linear_transfer(src["z"],src["y"],z,y),
        "personal":lambda:fit_linear_transfer(src["z"],src["y"],z,y,personal=True),
        "self_supervised":lambda:fit_linear_transfer(src["ssl"],src["y"],src["enc"].features(z),y),
        "riemannian":lambda:fit_riemannian(src["z"],src["y"],z,y),
        "adaptive_filter":lambda:fit_linear_transfer(src["f"],src["y"],f,y),
        "background":lambda:fit_background(src["z"],src["y"],z,y,rest)
    }
    for k,fn in jobs.items():
        start=perf_counter();models[k]=fn();times[k]=perf_counter()-start
    models["encoder"]=src["enc"];return models,times


def components(models,z,f,times=None):
    data={}
    for name in COMPONENTS:
        start=perf_counter()
        a=models["encoder"].features(z) if name=="self_supervised" else f if name=="adaptive_filter" else z
        data[name]=models[name].predict(a)
        if times is not None:times[name]+=perf_counter()-start
    return data,models["background"].predict(z)[:,1]


def compose(comp,valid,w):
    return compose_scores(comp["baseline"],comp["self_supervised"],comp["riemannian"],comp["personal"],comp["adaptive_filter"],valid,w)


def collect_calibration(src,local,rt,rv):
    y=local["ty"];first=local["first"];raw_oof={k:np.empty((len(y),5)) for k in COMPONENTS}
    folds=[];rest_folds=[]
    for val in trial_split(y,local["trials"]):
        model,_=fit_models(src,local,~val,rt)
        held=first["ok"]&first["inside"]&np.isin(first["trial"],np.unique(local["trials"][val]))
        mask=held[first["ok"]];labeled=first["truth"][held]>=0
        c,a=components(model,first["z"][mask],first["f"][mask])
        if not np.array_equal(first["truth"][held][labeled],y[val]):raise ValueError("OOF chronology mismatch.")
        for k in COMPONENTS:raw_oof[k][val]=c[k][labeled]
        folds.append((val,held,labeled,c,a,first["guard"][mask]))
        rr=[]
        for r in rv:
            c,a=components(model,r["z"],r["f"])
            rr.append((r["ok"],c,a,r["guard"]))
        rest_folds.extend(rr)
    w=choose_personal_weight(y,raw_oof["baseline"],raw_oof["personal"])
    oof={k:np.empty((len(y),5)) for k in CANDIDATES};oa=np.empty(len(y));og=np.zeros(len(y),bool)
    for val,held,labeled,c,a,g in folds:
        for k,p in compose(c,held,w).items():oof[k][val]=p[labeled]
        oa[val]=a[labeled];og[val]=g[labeled]
    vr={k:[] for k in CANDIDATES};va=[];vg=[]
    for ok,c,a,g in rest_folds:
        for k,p in compose(c,ok,w).items():vr[k].append(p)
        va.append(a);vg.append(g)
    va=np.concatenate(va);vg=np.concatenate(vg)
    temperatures={};policies={};validation={}
    for k in CANDIDATES:
        t=fit_temperature(y,oof[k]);temperatures[k]=t
        p=temperature_scale(oof[k],t);rp=temperature_scale(np.concatenate(vr[k]),t)
        policies[k]=choose_policy(y,p,oa,og,rp,va,vg)
        validation[k]=ba(y,p)
    # Frozen automatic choice by T calibration balanced accuracy only.
    chosen=max(CANDIDATES,key=lambda k:validation[k])
    return w,temperatures,policies,validation,chosen


def predictions(models,stream,w,temperatures,policies,chosen,times=None):
    c,a=components(models,stream["z"],stream["f"],times)
    scores=compose(c,stream["ok"],w)
    forced={};dec={}
    for k,p in scores.items():
        p=temperature_scale(p,temperatures[k]);q=policies[k]
        forced[k]=p.argmax(1)
        dec[k]=joint_decisions(p,q["confidence"],a,q["activity"],stream["guard"])
    forced["calibration_selected"]=forced[chosen];dec["calibration_selected"]=dec[chosen]
    return forced,dec


def e_stream(signal,ends,level,rng,refs,guard,times):
    if level:
        # Noise drawn once per original sample/channel, so overlapping windows
        # share the same perturbation; do not use evaluation labels to inject.
        x=signal.copy()
        x[:,A_IX]+=rng.normal(0,level,(len(x),len(A_IX)))
    else:x=signal
    w=epochs_at(x,ends,A_IX);ok=quality(w);valid=w[ok]
    start=perf_counter();z=aligned_vectors(describe_valid(valid),refs[0]);times["raw_features"]+=perf_counter()-start
    start=perf_counter();f=aligned_vectors(describe_valid(adaptive_filter(valid)),refs[1]);times["filtered_features"]+=perf_counter()-start
    return dict(z=z,f=f,ok=ok,guard=guard.accept(valid))


def fold(cache,rows,s,rest_train,rest_val,rest_test):
    t0=perf_counter();local=next(r for r in rows if r["subject"]==s);src=setup_sources([r for r in rows if r["subject"]!=s])
    refs=local["refs"];guard=local["guard"]
    rt=aligned_vectors(concat([r["raw"] for r in rest_train]),refs[0])
    rv=rest_vectors(rest_val,refs,guard)
    w,temp,policy,validation,chosen=collect_calibration(src,local,rt,rv)
    model,fit_times=fit_models(src,local,np.ones(len(local["ty"]),bool),rt)
    fit_times["ssl_pretrain"]=src["ssl_pretrain_seconds"]
    fit_times["total_calibration_and_final_wall_seconds"]=perf_counter()-t0
    print("Fitted all methods",s,"personal weight",w,"calibration selection",chosen,flush=True)
    times={k:0. for k in COMPONENTS+("raw_features","filtered_features")};n_scored=0
    by={str(k):dict(y=[],n_all=0,forced={m:[] for m in METHODS},dec={m:[] for m in METHODS}) for k in NOISE}
    rng={k:np.random.default_rng(160000+100*k+s) for k in NOISE}
    for _,signal,starts,y,bad in runs(Path(cache)/"bnci2a"/f"A{s:02d}E.mat","a"):
        ends,clean,base_ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=base_ok&(truth>=0)
        for k in NOISE:
            stream=e_stream(signal,ends,k,rng[k],refs,guard,times)
            forced,dec=predictions(model,stream,w,temp,policy,chosen,times)
            valid=stream["ok"];use=original[valid];r=by[str(k)]
            r["n_all"]+=int(original.sum());r["y"].append(truth[original&valid]);n_scored+=int(valid.sum())
            for m in METHODS:r["forced"][m].append(forced[m][use]);r["dec"][m].append(dec[m][use])
    for r in by.values():
        r["y"]=np.concatenate(r["y"])
        for p in ("forced","dec"):r[p]={k:np.concatenate(v) for k,v in r[p].items()}
    rest={}
    for r in rest_vectors(rest_test,refs,guard):
        f,d=predictions(model,r,w,temp,policy,chosen)
        out=rest.setdefault(str(r["eye"]),dict(windows=0,valid=0,methods={m:dict(active=0,accepted=0,forced_active=0) for m in METHODS}))
        out["windows"]+=len(r["ok"]);out["valid"]+=int(r["ok"].sum())
        for m in METHODS:
            q=out["methods"][m];q["active"]+=int((d[m]>0).sum());q["accepted"]+=int((d[m]>=0).sum());q["forced_active"]+=int((f[m]>0).sum())
    print("Scored E and rest",s,"elapsed",round(perf_counter()-t0,1),flush=True)
    return by,rest,dict(weight=w,chosen=chosen,calibration=validation,calibration_policy=policy,fit_times=fit_times,
                        score_seconds=times,scored_stream_windows=n_scored)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",default="data")
    p.add_argument("--output",default="reports/v1.6.0/metrics.json");p.add_argument("--preloaded",action="store_true");p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if not a.preloaded:
        download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(lambda s:prepare(a.cache,s),range(1,10)))
    rt=rest_set(a.cache,TRAIN_REST,True);rv=rest_set(a.cache,VALID_REST,False);re=rest_set(a.cache,TEST_REST,False)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        folds=list(pool.map(lambda s:fold(a.cache,rows,s,rt,rv,re),range(1,10)))
    noise={}
    for l in map(str,NOISE):
        rr=[f[0][l] for f in folds];y=stack(rr,"y");n=sum(r["n_all"] for r in rr)
        group=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rr,1)])
        noise[l]=dict(original_windows=n,quality_valid=len(y),methods={
            m:dict(forced=metrics(y,np.concatenate([r["forced"][m] for r in rr]),group,5),
                   joint=policy_metrics(y,np.concatenate([r["dec"][m] for r in rr]),n)) for m in METHODS})
    rest={}
    for eye in ("1","2"):
        rr=[f[1][eye] for f in folds];n=sum(r["windows"] for r in rr);valid=sum(r["valid"] for r in rr)
        out={}
        for m in METHODS:
            q={k:sum(r["methods"][m][k] for r in rr) for k in ("active","accepted","forced_active")}
            q.update(active_fraction_all=q["active"]/n,coverage_all=q["accepted"]/n,forced_active_fraction_all=q["forced_active"]/n);out[m]=q
        rest["eyes_open" if eye=="1" else "eyes_closed"]=dict(model_windows=n,quality_valid=valid,methods=out)
    details=[f[2] for f in folds];n=sum(d["scored_stream_windows"] for d in details)
    d=dict(version="1.6.0",participants=9,labels=LABELS,noise_sd_uv=NOISE,
           protocol="Nine historical held-person T/E folds. Eight source T subjects and target first T run only. Two trial-grouped OOF target folds, disjoint external resting train/validation/test people. Full E stream with continuous added white noise; all candidates same windows; no labels/cues used by scoring. Classification/rejection only.",
           source_label_windows_total=sum(len(r["y"]) for r in rows),target_label_windows_total=sum(len(r["ty"]) for r in rows),
           reference_windows_total=sum(r["nref"] for r in rows),rest_split=dict(train=list(TRAIN_REST),validation=list(VALID_REST),test=list(TEST_REST),
           train_recordings=len(rt),validation_recordings=len(rv),test_recordings=len(re)),
           personal_weights=dict(Counter(str(r["weight"]) for r in details)),calibration_choices=dict(Counter(r["chosen"] for r in details)),
           mean_calibration_ba={k:float(np.mean([r["calibration"][k] for r in details])) for k in CANDIDATES},
           mean_policy={k:{q:float(np.mean([r["calibration_policy"][k][q] for r in details])) for q in next(iter(details))["calibration_policy"][k]} for k in CANDIDATES},
           timings=dict(total_benchmark_wall_seconds=perf_counter()-start,scored_stream_windows=n,
                        mean_fit_seconds={k:float(np.mean([r["fit_times"][k] for r in details])) for k in details[0]["fit_times"]},
                        score_ms_per_stream_window={k:1000*sum(r["score_seconds"][k] for r in details)/n for k in details[0]["score_seconds"]}),
           noise=noise,external_rest_test=rest)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    print_summary(d)

def print_summary(d):
    for level,r in d["noise"].items():
        print("E",level,[(k,round(100*v["forced"]["mean_subject_balanced_accuracy"],2),round(100*v["joint"]["correct_active_fraction_quality_valid"],2)) for k,v in r["methods"].items()],flush=True)
    print("Rest",[(k,[(m,round(100*x["active_fraction_all"],4)) for m,x in v["methods"].items()]) for k,v in d["external_rest_test"].items()],flush=True)

if __name__=="__main__":main()
