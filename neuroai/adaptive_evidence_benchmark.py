"""Matched nine-person v2.3 benchmark: adaptive risk allocations and causal evidence."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,LABELS,A_IX,epochs_at,quality
from .command_benchmark import metrics,write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .temporal_benchmark import stack
from .dual_stage import forced_states
from .robust_activity_benchmark import pack_raw,make_perturbed,rest_records
from .expert_fusion import EXPERTS,CONTEXT,EPOCHS,WIDTH,FilterBankCSP,fit_tcn,eog_contamination
from .expert_fusion_benchmark import CONDITIONS,vector,feature,predict,score_proba,eog_block
from .risk_fusion import (IDLE_LIMIT,TIGHT_LIMIT,expert_evidence,choose_risk_policy,audit_policy,risk_decisions,SELECTION_MARGIN)
from .risk_fusion_benchmark import (prep,target_features,rest_features,fit_personal_calibration,fused_records,MIX_REST,GATE_REST,AUDIT_REST)
from .tiered_risk import CLASSES,LIMITS,TIERS,direction_metrics
from .adaptive_evidence import METHODS,HISTORY,UNITS,select_policies,audit_policies,decisions
CONTROL_FILE="benchmarks/v2.2.0/metrics.json"
CONTROL_COMMIT="b4feb8de7bb692528f663a88f58c687ad2a607dd"
BASE=()
TRIAL_KEYS=("idle_trials","false_trials","active_trials","correct_trials","wrong_trials","clean_correct_trials","miss_trials")

def calibrate(src,ts,rt,mix,gate,audit):
    model=fit_personal_calibration(src,ts,rt,mix,3)
    sel=fused_records(model,[r for r in ts if r["run"]==5]+gate)
    aud=fused_records(model,[r for r in ts if r["run"]==6]+audit)
    policies=select_policies(sel)
    checked=audit_policies(policies,aud)
    return model,checked

def score(q,model,policies):
    a,m=score_proba(predict(model["heads"],q),model["w"],model["temp"])
    records={}
    for k,f in model["fs"].items():
        aa,mm,_,_=f.fuse(a,m,q["severity"]);av,mv,margin=expert_evidence(a,m,mm)
        records[k]=dict(a=aa,q=mm,strata=q["strata"],severity=q["severity"],active=av,votes=mv,margin=margin,ok=q["ok"])
    return {k:dict(d=d,conflicts=c) for k,(d,c) in decisions(records,policies).items()}

def trial_counts(y,d,trial,original):
    idle=original&(y==0);act=original&(y>0)
    a=np.unique(trial[act]);good=np.unique(trial[act&(d==y)]);wrong=np.unique(trial[act&(d>0)&(d!=y)])
    return dict(idle_trials=len(np.unique(trial[idle])),false_trials=len(np.unique(trial[idle&(d>0)])),
                active_trials=len(a),correct_trials=len(good),wrong_trials=len(wrong),clean_correct_trials=len(np.setdiff1d(good,wrong)),miss_trials=len(np.setdiff1d(a,np.union1d(good,wrong))))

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
    model,policies=calibrate(src,ts,rt,rm,rg,ra)
    print("Audited",s,{k:sum(r["selected"] is not None for r in p.values()) for k,p in policies.items()},round(perf_counter()-start,1),flush=True)
    by={k:dict(y=[],n=0,methods={m:dict(f=[],d=[],conflicts=0,**{t:0 for t in TRIAL_KEYS}) for m in METHODS}) for k in CONDITIONS}
    white=np.random.default_rng(161000+s);mixed=np.random.default_rng(19500+s);erng=np.random.default_rng(20300+s)
    path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat";eog=eog_block(path)
    for _,signal,starts,y,bad in runs(path,"a"):
        ends,w0,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=ok&(truth>=0)
        trial=np.searchsorted(starts,ends-1,side="right")-1
        x=signal.copy();x[:,A_IX]+=eog_contamination(eog,len(x),erng);ew=epochs_at(x,ends,A_IX)
        raws=(pack_raw(w0,ok),make_perturbed(signal,ends,10,white),make_perturbed(signal,ends,0,mixed,True),pack_raw(ew,quality(ew)))
        for k,raw in zip(CONDITIONS,raws):
            q=feature(v(raw),csp,enc);z=score(q,model,policies);o=by[k]
            use=original[q["ok"]];valid=original&q["ok"];o["n"]+=int(original.sum());o["y"].append(truth[valid])
            for m,p in z.items():
                d=p["d"];dst=o["methods"][m]
                if (d[q["ok"]][q["strata"]==-1]>=0).any():raise ValueError("Gross shift acceptance.")
                if m in BASE:dst["f"].append(p["f"][use])
                dst["d"].append(d[valid]);dst["conflicts"]+=p["conflicts"]
                for key,val in trial_counts(truth,d,trial,original).items():dst[key]+=val
    for o in by.values():
        o["y"]=np.concatenate(o["y"])
        for m,p in o["methods"].items():
            p["d"]=np.concatenate(p["d"])
            if m in BASE:p["f"]=np.concatenate(p["f"])
    rest={}
    for r in re_raw:
        q=feature(v(r),csp,enc);z=score(q,model,policies)
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={m:dict(active=0,accepted=0,active_bouts=0,recordings_with_active=0,by_class=[0]*4,conflicts=0) for m in METHODS}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for m,p in z.items():
            d=p["d"];t=o["methods"][m];t["active"]+=int((d>0).sum());t["accepted"]+=int((d>=0).sum());t["active_bouts"]+=int(((d>0)&(d!=np.r_[-1,d[:-1]])).sum());t["recordings_with_active"]+=int((d>0).any());t["conflicts"]+=p["conflicts"]
            t["by_class"]=[a+int((d==c).sum()) for a,c in zip(t["by_class"],CLASSES)]
    print("Scored v2.3",s,round(perf_counter()-start,1),flush=True)
    # Only aggregate policy tiers/risk statistics are written, not individual EEG or parameters.
    return by,rest,dict(policies=policies,n_train=model["n_train"],wall_seconds=perf_counter()-start)

def aggregate(folds,control,cb,epochs,start):
    noise={}
    for k in CONDITIONS:
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs);g=np.concatenate([np.full(len(r["y"]),i) for i,r in enumerate(rs,1)])
        hist=control["noise"][k]
        if n!=hist["original_windows"] or len(y)!=hist["quality_valid"]:raise ValueError("Historical E counts mismatch.")
        methods={}
        for m in METHODS:
            r=[x["methods"][m] for x in rs];d=stack(r,"d");t={key:sum(p[key] for p in r) for key in TRIAL_KEYS}
            t.update(idle_trial_any_false=t["false_trials"]/t["idle_trials"],active_trial_any_correct=t["correct_trials"]/t["active_trials"],active_trial_any_wrong=t["wrong_trials"]/t["active_trials"],active_trial_clean_correct=t["clean_correct_trials"]/t["active_trials"],active_trial_no_positive=t["miss_trials"]/t["active_trials"])
            methods[m]=dict(joint=policy_metrics(y,d,n),direction=direction_metrics(y,d),trial=t,conflicts_all_timeline=sum(p["conflicts"] for p in r),forced=metrics(y,stack(r,"f"),g,5) if m in BASE else None)
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,historical=hist["methods"]["class_fallback"])
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rs=[f[1][k] for f in folds];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs);hist=control["external_rest_test"][eye]
        if n!=hist["model_windows"] or valid!=hist["quality_valid"]:raise ValueError("Historical rest count mismatch.")
        methods={}
        for m in METHODS:
            z={key:sum(r["methods"][m][key] for r in rs) for key in ("active","accepted","active_bouts","recordings_with_active","conflicts")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,by_class=[sum(r["methods"][m]["by_class"][i] for r in rs) for i in range(4)]);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    policies={};finfo=[f[2] for f in folds]
    for m in METHODS:
        by_class={}
        for c in map(str,CLASSES):
            r=[x["policies"][m][c] for x in finfo]
            by_class[c]=dict(selected_counts=dict(Counter("off" if x["selected"] is None else TIERS[x["selected"]] for x in r)),
                allocations=dict(Counter(str(x["tiers"][0]["units"]) for x in r)),
                history_counts=dict(Counter(str(x["tiers"][0]["history"]) for x in r)),
                primary_pass=sum(x["tiers"][0]["audit_pass"] for x in r),any_pass=sum(x["selected"] is not None for x in r),
                max_selection_budget_fraction={k:max(x["tiers"][0]["selection"][k]/(LIMITS[k]*x["tiers"][0]["units"]/UNITS) for x in r) for k in LIMITS},
                max_selected_audit_budget_fraction={k:max([x["tiers"][x["selected"]]["audit"][k]/(LIMITS[k]*x["tiers"][0]["units"]/UNITS) for x in r if x["selected"] is not None] or [0.]) for k in LIMITS})
        policies[m]=dict(by_class=by_class,allocated_units_per_fold=[sum(x["policies"][m][c]["tiers"][0]["units"] for c in map(str,CLASSES)) for x in finfo],
             mean_history=float(np.mean([x["policies"][m][c]["tiers"][0]["history"] for x in finfo for c in map(str,CLASSES)])))
    return dict(version="2.3.0",participants=9,conditions=CONDITIONS,labels=LABELS,experts=EXPERTS,
        protocol="Matched v2.2 BNCI2a chronological T/E and external-rest replay. Source trained on 8 other people, target T1–3 heads, T4 mixture, T5 gate-only allocation and evidence selection, T6 audit of frozen fallback tiers. E never used for budget or threshold selection. Same noise seeds, measured EOG artificially coupled, rest groups disjoint. Shared empirical risk caps divided adaptively in discrete shares, or uniformly; half-budget ablation; causal trailing quality-weighted evidence over one to three completed windows, no gaps/gross/stratum transitions, no future samples. Temporal history choices frozen on T5. Same audit records check alternatives, first passing tier or off, no reallocation. Conflicts abstain; all methods emit positive labels or abstain. No verified intent, hardware or safety guarantee. Correlated windows/trials.",
        control=dict(version="2.2.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=True),
        architecture=dict(context=CONTEXT,tcn_width=WIDTH,source_epochs=epochs),budgets=dict(joint=LIMITS,units=UNITS,selection_margin=SELECTION_MARGIN,half_scale=.5),
        rest_split=dict(train=list(TRAIN_REST),mixture=list(MIX_REST),gate=list(GATE_REST),audit=list(AUDIT_REST),test=list(TEST_REST),test_recordings=2*len(TEST_REST)),
        personal_training=dict(mean_labeled_windows=float(np.mean([x["n_train"] for x in finfo]))),
        policies=policies,noise=noise,external_rest_test=rest,timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fold_wall_seconds=float(np.mean([x["wall_seconds"] for x in finfo]))))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true");ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS);ap.add_argument("--control",default=CONTROL_FILE);ap.add_argument("--output",default="reports/v2.3.0/metrics.json")
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="2.2.0" or control["participants"]!=9 or set(control["noise"])!=set(CONDITIONS):raise ValueError("Expected v2.2 full controls.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:rows=list(p.map(lambda s:prep(a.cache,s),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rm=rest_records(a.cache,MIX_REST);rg=rest_records(a.cache,GATE_REST);ra=rest_records(a.cache,AUDIT_REST);re=rest_records(a.cache,TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:folds=list(p.map(lambda s:fold(a.cache,rows,s,rt,rm,rg,ra,re,a.epochs),range(1,10)))
    d=aggregate(folds,control,cb,a.epochs,start);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,r in d["noise"].items():
        print(k,[(m,round(100*z["joint"]["idle_active_fraction_quality_valid"],2),round(100*z["direction"]["wrong_active_fraction"],2),round(100*z["direction"]["correct_active_fraction"],2),round(100*z["trial"]["active_trial_clean_correct"],2)) for m,z in r["methods"].items()],flush=True)
    print("Rest",[(e,[(m,z["active"]) for m,z in r["methods"].items()]) for e,r in d["external_rest_test"].items()],flush=True)
    print("Policies",[(m,r["mean_history"],sum(t["any_pass"] for t in r["by_class"].values())) for m,r in d["policies"].items()],flush=True)
if __name__=="__main__":main()
