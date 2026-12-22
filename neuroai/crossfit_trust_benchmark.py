"""v2.6 grouped cross-fitted correctness and empirical risk/coverage stability."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import torch
from .command_data import download_dataset,runs,stream_truth,LABELS,A_IX,epochs_at,quality
from .command_benchmark import write
from .reliable_benchmark import full_grid
from .adaptive_benchmark import fetch_rest_set
from .noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST,policy_metrics
from .temporal_benchmark import stack
from .robust_activity_benchmark import pack_raw,make_perturbed,rest_records
from .expert_fusion import EXPERTS,CONTEXT,EPOCHS,WIDTH,FilterBankCSP,fit_tcn,eog_contamination
from .expert_fusion_benchmark import CONDITIONS,vector,feature,predict,score_proba,eog_block,label_rows,train_heads
from .risk_fusion import expert_evidence
from .risk_fusion_benchmark import (prep,target_features,rest_features,fit_personal_calibration,MIX_REST,GATE_REST,AUDIT_REST)
from .tiered_risk import CLASSES,TIERS,direction_metrics
from .adaptive_evidence import select_policies,audit_policies
from .protected_evidence import METHODS as OLD_METHODS,RECOVERY,FUSIONS,select_recovery,audit_recovery,decisions,packed_records
from .protected_evidence_benchmark import evidence_records,batch_records,trial_counts
from .trust_gain import (VARIANTS as V25_VARIANTS,REFERENCE,fit_detector,trust_scores,reference,
    select_policies as select_gain,audit_policies as audit_gain,decisions as gain_decisions)
from sklearn.metrics import roc_auc_score,average_precision_score
from .crossfit_trust import (GROUPS,EXTRA_REST,VARIANTS as CROSS_VARIANTS,donor_pairs,training_rows,join_rows,
    fit_crossfit,trust_views,select_policies as select_cross,audit_policies as audit_cross,decisions as cross_decisions,coverage_curve)
VARIANTS=(*V25_VARIANTS,*CROSS_VARIANTS)
METHODS=(*OLD_METHODS,*VARIANTS)
DIAGNOSTICS=("local","crossfit","right_guard")
CONTROL_FILE="benchmarks/v2.5.0/metrics.json"
CONTROL_COMMIT="eaf624fa73deb98285924a2ae13a10f4e06418d6"
TRIAL_KEYS=("idle_trials","false_trials","active_trials","correct_trials","wrong_trials","clean_correct_trials","miss_trials")

def batch_trust(detector,model,records):
    scores=[];support=[]
    for r in records:
        v,s=trust_scores(detector,predict(model["heads"],r),r)
        scores.append(np.vstack((v,np.zeros((1,4)))))
        support.append(np.vstack((s,np.zeros((1,4),int))))
    return np.concatenate(scores),np.concatenate(support)

def grouped_donors(rows,train_group,rt_raw,epochs):
    """Train source encoders on one group only; each other donor's own
    personal heads use T1–3. Score donor T4–6 without fitted mixtures.
    Cache reciprocal group predictions for all targets in third group.
    """
    start=perf_counter();train=[r for r in rows if r["subject"] in GROUPS[train_group]]
    src={k:stack(train,k) for k in ("geometry","cv","y")}
    csp=FilterBankCSP.fit(src["cv"],src["y"]);src["fbcsp"]=csp.transform(src.pop("cv"))
    enc,src["tcn"],sy=fit_tcn([r for p in train for r in p["source"]],seed=26000+train_group,epochs=epochs)
    if not np.array_equal(src["y"],sy):raise ValueError("Inner source row mismatch.")
    out={}
    for g in range(len(GROUPS)):
        if g==train_group:continue
        donor=[]
        for s in GROUPS[g]:
            local=next(r for r in rows if r["subject"]==s)
            v=lambda r:vector(r,local["ref"],local["guard"],local["rob"])
            # Inner heads use only 5 of the existing 20 training-rest people.
            rr=rest_features(rt_raw[:10],v,csp,enc);rt={k:np.concatenate([r[k][::4] for r in rr]) for k in EXPERTS}
            ts=target_features(local,csp,enc);t=label_rows([r for r in ts if r["run"]<=3])
            h=train_heads(src,t,np.ones(len(t["y"]),bool),rt)
            donor.append(training_rows([(predict(h,r),r) for r in ts if r["run"]>=4]))
        out[(train_group,g)]=join_rows(donor)
    print("Crossfit source group",train_group,"donors",[(a,len(b[1])) for a,b in out.items()],round(perf_counter()-start,1),flush=True)
    return out

def batch_cross(detector,model,records):
    out={m:[[],[],[]] for m in CROSS_VARIANTS}
    for r in records:
        for m,(sc,su,al) in trust_views(detector,predict(model["heads"],r),r).items():
            for i,x in enumerate((sc,su,al)):out[m][i].append(np.vstack((x,np.zeros((1,4),dtype=x.dtype))))
    return {m:tuple(np.concatenate(x) for x in a) for m,a in out.items()}

def calibrate(src,ts,rt,mix,gate,audit,extra,donor):
    model=fit_personal_calibration(src,ts,rt,mix,3)
    local_rows=[(predict(model["heads"],r),r) for r in [x for x in ts if x["run"]==4]+mix]
    model["detector"]=fit_detector(local_rows)
    model["cross"]=fit_crossfit(*donor,training_rows(local_rows),training_rows([(predict(model["heads"],r),r) for r in extra]))
    gate_rows=[r for r in ts if r["run"]==5]+gate
    sel=batch_records(model,gate_rows)
    all_base=select_policies({k:sel[k] for k in FUSIONS})
    base={k:all_base[k] for k in ("matched_v22","temporal_only")}
    rescue=select_recovery(sel,base["matched_v22"])
    p=packed_records(sel,labeled=True);b,occupied,_=reference(p,base["matched_v22"],rescue[REFERENCE],False)
    score,support=batch_trust(model["detector"],model,gate_rows)
    frozen=select_gain(p["equal"],b,occupied,score,support)
    cross_frozen=select_cross(p["equal"],b,occupied,batch_cross(model["cross"],model,gate_rows))
    audit_rows=[r for r in ts if r["run"]==6]+audit
    aud=batch_records(model,audit_rows)
    checked=audit_policies(base,{k:aud[k] for k in FUSIONS})
    verified=audit_recovery(rescue,aud)
    p=packed_records(aud,labeled=True);b,occupied,_=reference(p,checked["matched_v22"],verified[REFERENCE],True)
    score,support=batch_trust(model["detector"],model,audit_rows)
    gain=audit_gain(p["equal"],b,occupied,score,support,frozen)
    cross=audit_cross(p["equal"],b,occupied,batch_cross(model["cross"],model,audit_rows),cross_frozen)
    return model,dict(baseline=checked,recovery=verified,gain=gain,cross=cross)

def score(q,model,policies):
    records=evidence_records(q,model)
    z=decisions(records,policies["baseline"],policies["recovery"])
    p=packed_records(records);base,occupied,c=reference(p,policies["baseline"]["matched_v22"],policies["recovery"][REFERENCE],True)
    if not np.array_equal(base,z[REFERENCE][0]) or c!=z[REFERENCE][1]:raise ValueError("Reference drift.")
    raw=predict(model["heads"],q);trust,support=trust_scores(model["detector"],raw,q)
    new=gain_decisions(p["equal"],base,occupied,trust,support,policies["gain"])
    views=trust_views(model["cross"],raw,q)
    new.update(cross_decisions(p["equal"],base,occupied,views,policies["cross"]))
    z.update({k:(d,c) for k,d in new.items()})
    ts={};take=base>0
    for k,sc in {"local":trust,**{m:views[m][0] for m in DIAGNOSTICS if m!="local"}}.items():
        v=np.zeros(len(base));v[take]=sc[take,base[take]-1];ts[k]=v
    return {k:dict(d=d,conflicts=c) for k,(d,c) in z.items()},ts

def pair_trials(y,d,t,valid):
    return np.asarray([[len(np.unique(t[valid&(y==a)&(d==b)])) if a!=b else 0 for b in CLASSES] for a in range(5)],int)

def changes(y,b,d,valid):
    removed=valid&(b>0)&(d<0);added=valid&(b<0)&(d>0)
    return np.array([np.count_nonzero(removed&(b==y)),np.count_nonzero(removed&(b!=y)),
        np.count_nonzero(added&(d==y)),np.count_nonzero(added&(d!=y))],int)

def fold(cache,rows,s,rt_raw,rm_raw,rg_raw,ra_raw,re_raw,extra_raw,donors,epochs,extension=None):
    start=perf_counter();local=next(r for r in rows if r["subject"]==s);others=[r for r in rows if r["subject"]!=s]
    src={k:stack(others,k) for k in ("geometry","cv","y")}
    csp=FilterBankCSP.fit(src["cv"],src["y"]);src["fbcsp"]=csp.transform(src.pop("cv"))
    enc,src["tcn"],sy=fit_tcn([r for p in others for r in p["source"]],seed=20000+s,epochs=epochs)
    if not np.array_equal(sy,src["y"]):raise ValueError("Source row mismatch.")
    print("Source experts trained",s,round(perf_counter()-start,1),flush=True)
    def v(r):
        q=vector(r,local["ref"],local["guard"],local["rob"])
        if extension is not None:q["hand"]=r["spectral"]
        return q
    rr=rest_features(rt_raw,v,csp,enc);rt={k:np.concatenate([r[k][::4] for r in rr]) for k in EXPERTS}
    ts=target_features(local,csp,enc)
    rm,rg,ra=[rest_features(r,v,csp,enc) for r in (rm_raw,rg_raw,ra_raw)]
    extra=rest_features(extra_raw,v,csp,enc)
    pairs=donor_pairs(s);model,policies=calibrate(src,ts,rt,rm,rg,ra,extra,[donors[p] for p in pairs])
    ext=extension.calibrate(s,local,others,ts,rg,ra,model,policies) if extension is not None else None
    methods=(*METHODS,*extension.METHODS) if extension is not None else METHODS
    print("Audited",s,{k:sum(r["selected"] is not None for r in p.values()) for k,p in {**policies["baseline"],**policies["recovery"],**policies["gain"],**policies["cross"]}.items()},round(perf_counter()-start,1),flush=True)
    by={k:dict(y=[],trust={m:[] for m in DIAGNOSTICS},n=0,methods={m:dict(d=[],conflicts=0,pair_trials=np.zeros((5,4),int),changes=np.zeros(4,int),**{t:0 for t in TRIAL_KEYS}) for m in methods}) for k in CONDITIONS}
    white=np.random.default_rng(161000+s);mixed=np.random.default_rng(19500+s);erng=np.random.default_rng(20300+s)
    path=Path(cache)/"bnci2a"/f"A{s:02d}E.mat";eog=eog_block(path)
    for _,signal,starts,y,bad in runs(path,"a"):
        ends,w0,ok=full_grid(signal);truth=stream_truth(ends,starts,y,bad);original=ok&(truth>=0)
        trial=np.searchsorted(starts,ends-1,side="right")-1
        x=signal.copy();x[:,A_IX]+=eog_contamination(eog,len(x),erng);ew=epochs_at(x,ends,A_IX)
        raws=(pack_raw(w0,ok),make_perturbed(signal,ends,10,white),make_perturbed(signal,ends,0,mixed,True),pack_raw(ew,quality(ew)))
        for k,raw in zip(CONDITIONS,raws):
            q=feature(v(raw),csp,enc);z,trust=score(q,model,policies);o=by[k]
            if extension is not None:z.update(extension.decisions(q,model,policies,z,ext))
            valid=original&q["ok"];o["n"]+=int(original.sum());o["y"].append(truth[valid]);
            for m in DIAGNOSTICS:o["trust"][m].append(trust[m][valid])
            for m,p in z.items():
                d=p["d"];dst=o["methods"][m]
                if (d[q["ok"]][q["strata"]==-1]>=0).any():raise ValueError("Gross shift acceptance.")
                dst["d"].append(d[valid]);dst["conflicts"]+=p["conflicts"];dst["pair_trials"]+=pair_trials(truth,d,trial,original)
                if m in VARIANTS:dst["changes"]+=changes(truth,z[REFERENCE]["d"],d,valid)
                elif extension is not None and m in extension.METHODS:dst["changes"]+=changes(truth,z["stable"]["d"],d,valid)
                for key,val in trial_counts(truth,d,trial,original).items():dst[key]+=val
    for o in by.values():
        o["y"]=np.concatenate(o["y"]);o["trust"]={m:np.concatenate(a) for m,a in o["trust"].items()}
        for m,p in o["methods"].items():
            p["d"]=np.concatenate(p["d"])
    rest={}
    for r in re_raw:
        q=feature(v(r),csp,enc);z,_=score(q,model,policies)
        if extension is not None:z.update(extension.decisions(q,model,policies,z,ext))
        o=rest.setdefault(str(r["eye"]),dict(n=0,valid=0,methods={m:dict(active=0,accepted=0,active_bouts=0,recordings_with_active=0,by_class=[0]*4,conflicts=0) for m in methods}))
        o["n"]+=len(q["ok"]);o["valid"]+=int(q["ok"].sum())
        for m,p in z.items():
            d=p["d"];t=o["methods"][m];t["active"]+=int((d>0).sum());t["accepted"]+=int((d>=0).sum());t["active_bouts"]+=int(((d>0)&(d!=np.r_[-1,d[:-1]])).sum());t["recordings_with_active"]+=int((d>0).any());t["conflicts"]+=p["conflicts"]
            t["by_class"]=[a+int((d==c).sum()) for a,c in zip(t["by_class"],CLASSES)]
    print("Scored v2.6",s,round(perf_counter()-start,1),flush=True)
    # Only aggregate policy tiers/risk statistics are written, not individual EEG or parameters.
    return by,rest,dict(policies=policies,n_train=model["n_train"],detector_n=model["detector"]["n"],detector_counts=model["detector"]["counts"],cross_counts=model["cross"]["block_counts"],hard_negatives=model["cross"]["right_hard_negatives"],wall_seconds=perf_counter()-start,extension=extension.summary(ext) if extension is not None else None)

def approved_summary(rows):
    def negatives(c):
        return c["idle"]+c["rest"]+sum(c["wrong_by_true"].values())
    return dict(max_gate_negative=max((negatives(t["selection"]) for t in rows),default=0),
        max_audit_negative=max((negatives(t["audit"]) for t in rows),default=0),
        sum_gate_correct=sum(sum(t["selection"]["correct_by_condition"]) for t in rows),
        sum_audit_correct=sum(sum(t["audit"]["correct_by_condition"]) for t in rows))

def aggregate(folds,control,cb,epochs,start):
    noise={}
    for k in CONDITIONS:
        rs=[f[0][k] for f in folds];y=stack(rs,"y");n=sum(r["n"] for r in rs)
        hist=control["noise"][k]
        if n!=hist["original_windows"] or len(y)!=hist["quality_valid"]:raise ValueError("Historical E counts mismatch.")
        methods={}
        for m in METHODS:
            r=[x["methods"][m] for x in rs];d=stack(r,"d");t={key:sum(p[key] for p in r) for key in TRIAL_KEYS}
            t.update(idle_trial_any_false=t["false_trials"]/t["idle_trials"],active_trial_any_correct=t["correct_trials"]/t["active_trials"],active_trial_any_wrong=t["wrong_trials"]/t["active_trials"],active_trial_clean_correct=t["clean_correct_trials"]/t["active_trials"],active_trial_no_positive=t["miss_trials"]/t["active_trials"])
            methods[m]=dict(joint=policy_metrics(y,d,n),direction=direction_metrics(y,d),trial=t,pair_trials=np.sum([p["pair_trials"] for p in r],axis=0).tolist(),changes=np.sum([p["changes"] for p in r],axis=0).tolist() if m in VARIANTS else None,conflicts_all_timeline=sum(p["conflicts"] for p in r),forced=None)
        ref=stack([x["methods"][REFERENCE] for x in rs],"d");fold_ids=np.concatenate([np.full(len(x["y"]),i) for i,x in enumerate(rs)])
        diagnostic={}
        for m in DIAGNOSTICS:
            trust=np.concatenate([x["trust"][m] for x in rs]);diagnostic[m]={}
            for label,pos in (("all",ref>0),("right",ref==2)):
                right=ref[pos]==y[pos];sc=trust[pos];fi=fold_ids[pos]
                au=[float(roc_auc_score(right[fi==i],sc[fi==i])) for i in np.unique(fi) if len(np.unique(right[fi==i]))==2]
                diagnostic[m][label]=dict(n=int(pos.sum()),correct=int(right.sum()),auroc=float(roc_auc_score(right,sc)) if len(np.unique(right))==2 else None,
                  average_precision=float(average_precision_score(right,sc)) if right.any() else None,
                  fold_auc_count=len(au),mean_fold_auc=float(np.mean(au)) if au else None,min_fold_auc=min(au) if au else None,coverage_curve=coverage_curve(sc,right,fi))
        noise[k]=dict(original_windows=n,quality_valid=len(y),methods=methods,historical={m:hist["methods"][m] for m in (*OLD_METHODS,*V25_VARIANTS)},detector=diagnostic)
    rest={}
    for k,eye in (("1","eyes_open"),("2","eyes_closed")):
        rs=[f[1][k] for f in folds];n=sum(r["n"] for r in rs);valid=sum(r["valid"] for r in rs);hist=control["external_rest_test"][eye]
        if n!=hist["model_windows"] or valid!=hist["quality_valid"]:raise ValueError("Historical rest count mismatch.")
        methods={}
        for m in METHODS:
            z={key:sum(r["methods"][m][key] for r in rs) for key in ("active","accepted","active_bouts","recordings_with_active","conflicts")}
            z.update(active_fraction_all=z["active"]/n,coverage_all=z["accepted"]/n,by_class=[sum(r["methods"][m]["by_class"][i] for r in rs) for i in range(4)]);methods[m]=z
        rest[eye]=dict(model_windows=n,quality_valid=valid,methods=methods)
    finfo=[f[2] for f in folds];policies={}
    for m in METHODS:
        subset="cross" if m in CROSS_VARIANTS else "gain" if m in V25_VARIANTS else "recovery" if m in RECOVERY else "baseline"
        by={}
        for c in map(str,CLASSES):
            rows=[f["policies"][subset][m][c] for f in finfo]
            by[c]=dict(gate_candidates=sum(bool(r["tiers"]) for r in rows),any_pass=sum(r["selected"] is not None for r in rows),
                selected_counts=dict(Counter("off" if r["selected"] is None else str(r["selected"]) for r in rows)))
            if m in VARIANTS:
                picked=[r["tiers"][r["selected"]] for r in rows if r["selected"] is not None]
                for stage in ("selection","audit"):
                    by[c][stage]=dict(correct_gain_by_condition=np.sum([t[stage]["correct_gain"] for t in picked],axis=0).astype(int).tolist() if picked else [0]*3,
                      error_reduction=sum(t[stage]["error_reduction"] for t in picked),
                      new_correct_trials_by_condition=np.sum([t[stage].get("new_correct_trials_by_condition",[0]*3) for t in picked],axis=0).astype(int).tolist() if picked else [0]*3,
                      **{k:sum(t[stage][k] for t in picked) for k in ("removed_correct","added_correct","removed_negative","added_negative")})
        policies[m]=dict(by_class=by)
    for k,r in noise.items():
        b=r["methods"][REFERENCE];bc=np.asarray(b["direction"]["confusion"]);bt=np.asarray(b["pair_trials"])
        for m,z in r["methods"].items():
            cm=np.asarray(z["direction"]["confusion"]);false=cm[:,2:].sum(0)-np.diag(cm[1:,2:]);basefalse=bc[:,2:].sum(0)-np.diag(bc[1:,2:])
            pair=cm[:,2:]-bc[:,2:];pair[range(1,5),range(4)]=0
            z["emitted_false_by_class"]=false.tolist()
            z["protection_vs_reference"]=dict(extra_correct=int(z["direction"]["correct"]-b["direction"]["correct"]),
                extra_idle=int(cm[0,2:].sum()-bc[0,2:].sum()),
                extra_wrong_by_true=[z["direction"]["by_class"][str(c)]["wrong"]-b["direction"]["by_class"][str(c)]["wrong"] for c in CLASSES],
                extra_false_by_emitted=(false-basefalse).tolist(),wrong_pair_delta=pair.tolist(),wrong_pair_trial_delta=(np.asarray(z["pair_trials"])-bt).tolist(),
                extra_false_trials=z["trial"]["false_trials"]-b["trial"]["false_trials"],extra_wrong_trials=z["trial"]["wrong_trials"]-b["trial"]["wrong_trials"])
            if m in VARIANTS:
                count=0
                for f in folds:
                    y=f[0][k]["y"];z1=f[0][k]["methods"][m];z0=f[0][k]["methods"][REFERENCE]
                    d0=z0["d"];d1=z1["d"];c0=np.asarray(direction_metrics(y,d0)["confusion"]);c1=np.asarray(direction_metrics(y,d1)["confusion"])
                    delta=c1[:,2:]-c0[:,2:];delta[range(1,5),range(4)]=0
                    if (d1[y==d1]>0).sum()>(d0[y==d0]>0).sum() and delta.max()<=0 and (z1["pair_trials"]-z0["pair_trials"]).max()<=0 and z1["false_trials"]<=z0["false_trials"] and z1["wrong_trials"]<=z0["wrong_trials"]:count+=1
                z["strict_improvement_folds"]=count
    return dict(version="2.6.0",participants=9,conditions=CONDITIONS,labels=LABELS,experts=EXPERTS,
        protocol="Matched chronological BNCI2a T/E and external rest. Existing five v2.4 and three v2.5 controls freshly refit. Group-exclusive crossfit: three predeclared groups of 3 task participants, reciprocal source-group encoders and held donor personal heads T1–3, score donor T4–6, entirely exclude target group. Six donor participants per target; separate source group models, weighted pooled correctness detector, local target T4/mixture-rest and 20 new disjoint real rest recordings S050–059. Right-class hard-negative balanced specialist and group/causal agreement, stability guard requires nonnegative correct gain/risk per true-output pair, condition, stratum, trial identity, rest recording, plus gain in two conditions and correct additions in at least two distinct trials within one condition for stability arms. Gate grid plus T5 quantiles, precommitted class families T6 independent audit, E never used for fitting or selection. Fixed-cutoff descriptive correctness risk/coverage, per-fold support and worst risk. Same task cohort and correlated windows, no physical commands, no formal safety guarantee.",
        control=dict(version="2.5.0",source_commit=CONTROL_COMMIT,sha256=hashlib.sha256(cb).hexdigest(),fresh_refit=True),
        architecture=dict(context=CONTEXT,tcn_width=WIDTH,source_epochs=epochs,detector="group-balanced crossfit logistic plus right-hand hard-negative specialist",groups=GROUPS,donor_people_per_target=6),
        rest_split=dict(extra_detector_train=list(EXTRA_REST),train=list(TRAIN_REST),mixture=list(MIX_REST),gate=list(GATE_REST),audit=list(AUDIT_REST),test=list(TEST_REST),extra_recordings=2*len(EXTRA_REST),test_recordings=2*len(TEST_REST)),
        personal_training=dict(mean_labeled_windows=float(np.mean([x["n_train"] for x in finfo])),detector_mean_windows=float(np.mean([x["detector_n"] for x in finfo])),crossfit_mean_blocks=np.mean([x["cross_counts"] for x in finfo],axis=0).tolist(),crossfit_mean_windows=float(np.mean([sum(x["cross_counts"]) for x in finfo])),right_hard_negatives_mean_blocks=np.mean([x["hard_negatives"] for x in finfo],axis=0).tolist()),
        policies=policies,noise=noise,external_rest_test=rest,timings=dict(benchmark_wall_seconds=perf_counter()-start,mean_fold_wall_seconds=float(np.mean([x["wall_seconds"] for x in finfo]))))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",default="data");ap.add_argument("--preloaded",action="store_true");ap.add_argument("--workers",type=int,default=3);ap.add_argument("--epochs",type=int,default=EPOCHS);ap.add_argument("--control",default=CONTROL_FILE);ap.add_argument("--output",default="reports/v2.6.0/metrics.json")
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);start=perf_counter()
    cb=Path(a.control).read_bytes();control=json.loads(cb)
    if control["version"]!="2.5.0" or control["participants"]!=9 or set(control["noise"])!=set(CONDITIONS):raise ValueError("Expected v2.5 full controls.")
    if not a.preloaded:download_dataset(a.cache,"a");fetch_rest_set(a.cache,EXTRA_REST+TRAIN_REST+VALID_REST+TEST_REST)
    with ThreadPoolExecutor(max_workers=a.workers) as p:rows=list(p.map(lambda s:prep(a.cache,s),range(1,10)))
    rt=rest_records(a.cache,TRAIN_REST);rm=rest_records(a.cache,MIX_REST);rg=rest_records(a.cache,GATE_REST);ra=rest_records(a.cache,AUDIT_REST);re=rest_records(a.cache,TEST_REST);extra=rest_records(a.cache,EXTRA_REST)
    with ThreadPoolExecutor(max_workers=min(a.workers,3)) as p:group_results=list(p.map(lambda g:grouped_donors(rows,g,rt,a.epochs),range(3)))
    donors={k:v for g in group_results for k,v in g.items()}
    with ThreadPoolExecutor(max_workers=a.workers) as p:folds=list(p.map(lambda s:fold(a.cache,rows,s,rt,rm,rg,ra,re,extra,donors,a.epochs),range(1,10)))
    d=aggregate(folds,control,cb,a.epochs,start);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);write(out,d)
    for k,r in d["noise"].items():
        print(k,[(m,round(100*z["joint"]["idle_active_fraction_quality_valid"],2),round(100*z["direction"]["wrong_active_fraction"],2),round(100*z["direction"]["correct_active_fraction"],2),round(100*z["trial"]["active_trial_clean_correct"],2)) for m,z in r["methods"].items()],flush=True)
    print("Rest",[(e,[(m,z["active"]) for m,z in r["methods"].items()]) for e,r in d["external_rest_test"].items()],flush=True)
    print("Policies",[(m,sum(t["gate_candidates"] for t in r["by_class"].values()),sum(t["any_pass"] for t in r["by_class"].values())) for m,r in d["policies"].items()],flush=True)
if __name__=="__main__":main()
