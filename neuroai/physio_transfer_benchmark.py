"""v3.7 retrospective leave-one-dataset-out, source-frozen calibration."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from . import physio_transfer as m
from . import domain_open as prior
from . import domain_open_benchmark as v36
from . import openbmi_calibration_benchmark as met
from . import openbmi_scale_data as ob
from . import cho_temporal_data as cho
from . import wbcic_domain_data as wbcic

REPORT=Path("reports/v3.7.0")
DOMAINS=("OpenBMI","Cho2017","Weibo2014","WBCIC-SHU")
GRID=tuple(itertools.product((.6,.7,.8),(.6,.7),(.5,.65),(.5,.65),(.5,.65)))
FIXED=(.7,.7,.5,.65,.5)
def datasets():
    (train,cal,dev,audit),_=v36.data_sets()
    rows=wbcic.manifest(wbcic.CACHE)
    w=[v36.tag(wbcic.load(wbcic.CACHE,p,rows),"WBCIC-SHU") for p in wbcic.PEOPLE]
    train+=w[:6];cal+=w[6:8];dev+=w[8:]
    # All source roles are dataset-local, disjoint. WBCIC all 11 become target only
    # in its own fold. Use second day for all 50 eligible non-donor OpenBMI IDs.
    target={k:[z for z in train+cal+dev+audit if z["domain"]==k] for k in DOMAINS}
    digest=ob.digest_rows(ob.NEW_MANIFEST)
    target["OpenBMI"]=[v36.tag(ob.load_cache(ob.CACHE,p,2,digest)[0],"OpenBMI") for p in range(5,55)]
    return train,cal,dev,target

def make_record(z,f,score,u,v=None):
    # Preserve all later segments in denominators (including quality failures).
    ix=f["later"];return dict(domain=z["domain"],person=z["p"],y=z["y"][ix],ok=f["ok"][ix],
                             s=score[ix],u=u[ix],v=None if v is None else v[ix],adapted=f["adapted"],early_valid=f["early_valid"])
def predict(decoder,records,verifier=None):
    out=[]
    for z,f in records:
        s,u=decoder.score(f);v=verifier.score(s,u,f["ok"]) if verifier else None
        out.append(make_record(z,f,s,u,v))
    return out
def p(r,params=None):
    return m.commands(r["s"],r["u"],r["ok"],params,r["v"])
def strict_changes(records,base,params):
    out={f"{j}->{k}":{"added":0,"removed":0} for j in m.CLASSES for k in (1,2)}
    for r,b in zip(records,base):
        a=m.recover(b,r["s"],r["u"],r["ok"],r["v"],params)
        for j in m.CLASSES:
            for k in (1,2):
                q=r["y"]==j;d=out[f"{j}->{k}"]
                d["added"]+=int((q&(a==k)&(b!=k)).sum());d["removed"]+=int((q&(b==k)&(a!=k)).sum())
    return out
def eligible(d):
    good=[d["1->1"]["added"]-d["1->1"]["removed"],d["2->2"]["added"]-d["2->2"]["removed"]]
    return min(good)>=0 and sum(good)>0 and all(v["added"]==0 for k,v in d.items() if k not in ("1->1","2->2"))
def select(records,base):
    choices=[]
    for params in GRID:
        d=strict_changes(records,base,params)
        if eligible(d):
            choices.append((d["1->1"]["added"]+d["2->2"]["added"],params))
    if not choices:return dict(params=None,eligible=0)
    return dict(params=list(max(choices)[1]),eligible=len(choices))

def counts(records,ps):
    out={}
    for j,name in m.CLASSES.items():
        total=left=right=0
        for r,a in zip(records,ps):
            q=r["y"]==j;total+=int(q.sum());left+=int((q&(a==1)).sum());right+=int((q&(a==2)).sum())
        out[name]=dict(total=total,left=left,right=right,rejected=total-left-right)
    return out
def summary(records,subtypes):
    au={x:[] for x in ("motion","hand","target_other","multi_unknown","verifier_error")}
    per={str(k):[] for k in subtypes}
    hc=dict(correct=0,wrong=0,veto_correct=0,veto_wrong=0,wrong_by_class={str(k):0 for k in m.CLASSES})
    subtype_confusion={str(k):{str(j):0 for j in subtypes} for k in (3,4,5,6)}
    for r in records:
        y=r["y"];ok=r["ok"];s=r["s"];u=r["u"];v=r["v"];hand=ok&np.isin(y,(1,2));mov=ok&(y>0)
        au["motion"].append(met.binary_auc(y[ok]>0,s[ok,0]))
        au["hand"].append(met.binary_auc(y[hand]==2,s[hand,1]))
        au["target_other"].append(met.binary_auc(y[mov]<=2,s[mov,2]))
        au["multi_unknown"].append(met.binary_auc(y[mov]>2,u[mov].max(1)))
        for k in subtypes:per[str(k)].append(met.binary_auc(y[mov]==k,u[mov,k-3]))
        if subtypes:
            pred=np.array(subtypes)[np.argmax(u[:,np.array(subtypes)-3],axis=1)]
            for k in (3,4,5,6):
                for j in subtypes:subtype_confusion[str(k)][str(j)]+=int((ok&(y==k)&(pred==j)).sum())
        # Measure diagnostic separability of actual high-confidence proposals.
        provisional=prior.direct(s,ok,.70,.70);hit=provisional>0;correct=hit&(provisional==y);wrong=hit&(provisional!=y)
        retained=p(r,FIXED)
        hc["correct"]+=int(correct.sum());hc["wrong"]+=int(wrong.sum())
        hc["veto_correct"]+=int((correct&(retained==-1)).sum());hc["veto_wrong"]+=int((wrong&(retained==-1)).sum())
        for k in m.CLASSES:hc["wrong_by_class"][str(k)]+=int((wrong&(y==k)).sum())
        if v is not None:
            sel=np.maximum(provisional[hit]-1,0);au["verifier_error"].append(met.binary_auc(correct[hit],v[hit,sel]))
    return dict(auc={k:met.aggregate(a) for k,a in au.items()},subtype_auc={k:met.aggregate(a) for k,a in per.items()},
                subtype_confusion=subtype_confusion,high_confidence=hc,direct=counts(records,[p(r) for r in records]),
                guarded=counts(records,[p(r,FIXED) for r in records]))
def run(report=REPORT,folds=DOMAINS):
    start=time.monotonic();report.mkdir(parents=True,exist_ok=True)
    train,cal,dev,target=datasets()
    cache={}
    def prep(z):
        key=(z["domain"],z["p"],z.get("day",1))
        if key not in cache:cache[key]=m.features(z)
        return z,cache[key]
    train=[prep(z) for z in train];cal=[prep(z) for z in cal];dev=[prep(z) for z in dev]
    result=dict(version="3.7.0",protocol=dict(domains=list(DOMAINS),trial_budget=m.N_ADAPT,min_valid=m.MIN_SEGMENTS,
                geodesic_shrink=m.SHRINK,grid=len(GRID),fixed=list(FIXED),retrospective=True,
                cho_relative_only=True,explicit_other={"Weibo2014":[3,4,5,6],"WBCIC-SHU":[3]},
                no_target_labels=True,source_exclusive=True),folds={},release=False)
    for held in folds:
        tr=[(z,f) for z,f in train if z["domain"]!=held];ca=[(z,f) for z,f in cal if z["domain"]!=held];de=[(z,f) for z,f in dev if z["domain"]!=held]
        assert all(z["domain"]!=held for z,_ in tr+ca+de)
        decoders={};verifiers={};development={};selection={}
        for mode in m.MODES:
            decoder=m.Decoder(tr,mode);verifier=m.Verifier(predict(decoder,ca));dr=predict(decoder,de,verifier)
            decoders[mode]=decoder;verifiers[mode]=verifier;development[mode]=dr
            print("FIT",held,mode,decoder.train_counts,decoder.train_segments,flush=True)
        base=[p(r) for r in development["prefix_control"]]
        for mode in m.MODES:selection[mode]=select(development[mode],base)
        # All fit and gates complete before computing held-domain adaptation and scores.
        lock=dict(held=held,source_train=decoders["prefix_control"].train_counts,source_train_segments=decoders["prefix_control"].train_segments,
                 calibration_records=len(ca),development_records=len(de),selection=selection,
                 available_subtypes=list(decoders["prefix_control"].subtypes))
        path=report/(held+"_lock.json")
        if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Fold lock changed")
        path.write_text(json.dumps(lock,indent=2)+"\n")
        tt=[prep(z) for z in target[held]]
        pred={mode:predict(decoders[mode],tt,verifiers[mode]) for mode in m.MODES}
        ref=pred["prefix_control"];base=[p(r) for r in ref]
        fold=dict(lock=lock,people=len(ref),segments=sum(len(r["y"]) for r in ref),quality_rejected=sum(int((~r["ok"]).sum()) for r in ref),
                  adaptation_segments=sum(r["early_valid"] for r in ref),adapted_people=sum(r["adapted"] for r in ref),
                  omitted_segments=sum(int((~f["later"]).sum()) for z,f in tt),modes={})
        for mode,r in pred.items():
            a=summary(r,list(decoders[mode].subtypes));params=selection[mode]["params"]
            dd=strict_changes(r,base,params);a["recovery"]=dict(changes=dd,passed=bool(params is not None and eligible(dd)),promoted=False)
            fold["modes"][mode]=a
        if held=="Cho2017":
            rows=cho.manifest(cho.CACHE);strict=[cho.load(cho.CACHE,z["p"],rows) for z,f in tt]
            fold["strict_physical"]=dict(segments=sum(int(m.split_trials(z["trial"])[1].sum()) for z in strict),
                 accepted=sum(int((m.split_trials(z["trial"])[1]&z["ok"]&bool(z["ref_ok"])).sum()) for z in strict))
        result["folds"][held]=fold
        print("EVALUATED",held,fold["people"],fold["segments"],{k:{j:v["auc"][j]["median"] for j in ("motion","hand","target_other")} for k,v in fold["modes"].items()},flush=True)
        result["seconds"]=round(time.monotonic()-start,2)
        (report/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--report",type=Path,default=REPORT);p.add_argument("--fold",choices=DOMAINS);a=p.parse_args()
    run(a.report,(a.fold,) if a.fold else DOMAINS)
if __name__=="__main__":main()
