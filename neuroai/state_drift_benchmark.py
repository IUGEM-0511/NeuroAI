"""Frozen two-date BNCI replay; calibration and risk selection by historical date only."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import state_drift as d, cognitive_safety as s, cognitive_safety_data as data
from . import cognitive_safety_benchmark as v53, state_trajectory_benchmark as v52
from . import state_trajectory as t, paired_onset as o, delayed_intent as old
from . import paired_onset_data as pd, effector_rhythm as m
from .delayed_intent_benchmark import lock

ROOT=Path("data/drift_v54")
FRESH=(5,6,7,8,9)
COHORT=data.BNCI+FRESH
POLICY=dict(version="5.4.0",release=False,compensation=False,cohort=COHORT,
    replay=data.BNCI,fresh=FRESH,excluded={"4":"Published A04T missing EO/EC calibration; excluded before signal analysis"},
    source=v53.POLICY["sources"],protocol=v53.POLICY["bnci"],
    fit="Date1 [1,21) EO/EC/ocular; motor profile also first 3 MI runs' idle. Fit first 3 MI runs and these rest windows. State and binary known/ocular heads use only reduced posterior. Hard-negative arm additionally trains independent motor witness with historical ocular windows; pooled witness unchanged.",
    calibration="Date1 [21,41) disjoint 1s EO/EC/ocular samples; separate binary temperature grids, historical 95% per-state snapshot novelty radius and 90% rolling median distance limits. Missing class or insufficient quality -> unknown. Past 3 contiguous nonoverlapping windows agree, each calibrated known and conditional EO/EC probability >=.80; novelty and drift checks.",
    selection="Date1 run block6 and [41,61) three negative blocks choose max correct recovery then highest threshold from fixed grid. Must strictly gain with no observed class risk increase, no loss of either hand. Once chosen, independent date1 blocks7/8 plus [61,end) negative blocks must also strictly gain and not increase risk. Otherwise threshold remains None. No retry.",
    test="Date2 all 9 original blocks, no tuning. Compare exact full-history v5.3 replay (different historical budget), and budget-matched v5.3 prefix vs new candidate; original personal-state episode parent and exact pooled fallback unchanged; no rest joins, no temporal compensation. Ocular proxy does not cover arbitrary novel cognition. Relative and absolute offline risk metrics; no deployment.",
    recovery_grid=d.GRID)

def load(p,day,prepare=False):
    if p in data.BNCI:return data.bnci(p,day,data.bnci_manifest(),prepare)
    return data.bnci(p,day,data.bnci_manifest(ROOT),prepare,root=ROOT,cohort=FRESH)

def refs(rr,a,b):
    return {k:[o.interval(r,a,b)] for k,r in zip(d.STATES,rr[:3],strict=True)}
def end(r):return (r["tick"][-1]+4)*.25
def sections(rr,a,b=None):return [o.interval(r,a,end(r) if b is None else b) for r in rr[:3]]
def donor_models():
    man=pd.manifest();people={};donors=[]
    for p in pd.DEV:
        rr={k:data.paired(p,k,man) for k in data.RUNS};name=rr[1]["person"]
        ref=dict(eo=[o.interval(rr[1],0,20)],ec=[o.interval(rr[2],0,20)],idle=[m.subset(rr[k],rr[k]["y"]==0) for k in (4,6)])
        train=[rr[k] for k in (4,6)]+[v53.v51.rest_trials(o.interval(rr[k],20,30)) for k in (1,2)]
        people[name]=v53.setup(ref,train,[]);donors.append(name)
    return v53.fit(people,donors)[0]

def score(rows,name,people,shared,local,router,heads):
    z,routes=v53.score(rows,people,shared,local)
    z["drift_route"]=[];z["ocular_route"]=[];new=[]
    for i,r in enumerate(rows):
        pr=people[name]["profile"]
        for key,h in zip(("drift_route","ocular_route"),heads,strict=True):
            a,state=s.combine(shared["independent"],h,r,pr,router)
            q=state==s.UNKNOWN;a[q]=z["personal_pooled"][i][q]
            z[key].append(a)
        new.append(state)
    parent=[t.commands(r,a) for r,a in zip(rows,z["personal_state"],strict=True)]
    base=[s.veto_only(r,b,p,a,c) for r,b,p,a,c in zip(rows,parent,z["personal_pooled"],z["personal_independent"],routes,strict=True)]
    def candidate(th):
        return [d.recover(r,b,c,p,a,v,th) for r,b,c,p,a,v in zip(rows,parent,base,z["personal_pooled"],z["ocular_route"],new,strict=True)]
    return z,new,base,candidate

def gate(rows,base,candidate,thresholds):
    audit=old.RiskAudit(rows);bm=audit.metric(base);result=[]
    for h in thresholds:
        cm=audit.metric(candidate(h))
        result.append(dict(threshold=h,gain=d.net_gain(bm,cm),counts=old.totals(cm),relative=old.compare(bm,cm)))
    good=[v for v in result if v["gain"]]
    best=max(good,key=lambda v:(v["counts"]["correct"],v["threshold"]))["threshold"] if good else None
    return best,dict(base=old.totals(bm),candidates=result,selected=best)

def contexts(rows,router):
    rec=[];raw=[];cal=[];labels=[]
    for k,r in zip(d.STATES,rows[:3],strict=True):
        ix=r["tick"]%4==0;p=router.probabilities(r,False);q=router.probabilities(r)
        state,drift,ready=router.inspect(r);truth=d.STATES.index(k)
        v,ok=s.inputs(r);valid=ix&ok;eligible=ix&np.isfinite(q).all(1)
        acc=(state!=s.UNKNOWN)&ix
        raw.extend(p[ix]);cal.extend(q[ix]);labels.extend([truth]*int(ix.sum()))
        shift=None
        if k in router.stats and valid.any():
            med,scale,radius,limit=router.stats[k]
            shift=float(d.distance(np.median(v[valid],axis=0),med,scale))
        rec.append(dict(state=k,frames=len(ix),samples=int(ix.sum()),eligible=int(eligible.sum()),routed=int(acc.sum()),
            routed_correct=int((acc&(state==k)).sum()),drift=int((ix&drift).sum()),drift_eligible=int((ix&ready).sum()),median_reference_distance=shift,
            raw=d.probability_metrics(p[ix],np.full(int(ix.sum()),truth)),calibrated=d.probability_metrics(q[ix],np.full(int(ix.sum()),truth))))
    return dict(classes=rec,raw=d.probability_metrics(raw,labels),calibrated=d.probability_metrics(cal,labels))

def negative(rows,codes):
    out={}
    for name,seq in codes.items():
        by={}
        for k,r,a in zip(d.STATES,rows[:3],seq[:3],strict=True):
            ep=(a>0)&np.r_[True,(np.diff(r["tick"])!=1)|(a[1:]!=a[:-1])]
            by[k]=dict(frames=len(a),episodes=int(ep.sum()),active=int((a>0).sum()))
        out[name]=by
    return out

def run(out,prepare=False):
    out.mkdir(parents=True,exist_ok=True);lock(out/"frozen_protocol.json",POLICY)
    shared=donor_models();history={};results={};models={}
    # All date1 thresholds frozen and recorded before any date2 scoring.
    for p in COHORT:
        day=load(p,1,prepare);name=day[0]["person"]
        reference=refs(day,1,21);cal=refs(day,21,41)
        router=d.DriftRouter(reference,cal)
        ref={k:reference[k] for k in ("eo","ec")}
        ref["idle"]=[m.subset(r,r["y"]==0) for r in day[3:6]]
        train=day[3:6]+reference["eo"]+reference["ec"]
        people={name:v53.setup(ref,train,[])};local=v53.personal_models(people)
        # Hard negative added to new motor branch only; matched pooled intact.
        profile={name:people[name]["profile"]};routers={name:router}
        heads=[s.RoutedWitness(train,profile,routers),s.RoutedWitness(train+reference[s.UNKNOWN],profile,routers)]
        sel=day[6:7]+sections(day,41,61);risk=day[7:9]+sections(day,61)
        _,_,b,c=score(sel,name,people,shared,local,router,heads);th,a=gate(sel,b,c,d.GRID)
        _,_,b,c=score(risk,name,people,shared,local,router,heads);th2,b=gate(risk,b,c,[] if th is None else [th])
        fullref=dict(eo=[o.interval(day[0],1,31)],ec=[o.interval(day[1],1,31)],idle=[m.subset(r,r["y"]==0) for r in day[3:]])
        fulltrain=[o.interval(r,31,end(r)) for r in day[:2]]+day[3:]
        full={name:v53.setup(fullref,fulltrain,[])};flocal=v53.personal_models(full)
        history[name]=dict(available=router.available,samples=router.counts,temperatures=router.temps,
            limits={k:[v[2],v[3]] for k,v in router.stats.items()},selection=a,risk_hold=b,threshold=th2,
            historical_state=contexts(sections(day,41),router))
        models[p]=(name,people,local,router,heads,full,flocal,th2)
        print("HISTORY",name,router.available,router.counts,router.temps,"threshold",th2,flush=True)
    lock(out/"historical_calibration.json",history)
    for p in COHORT:
        day=load(p,2,prepare);name,people,local,router,heads,full,flocal,th=models[p]
        z,route,b,c=score(day,name,people,shared,local,router,heads)
        new=c(th);audit=old.RiskAudit(day);bm=audit.metric(b);nm=audit.metric(new)
        fullz,fr=v53.score(day,full,shared,flocal)
        parent=[t.commands(r,a) for r,a in zip(day,fullz["personal_state"],strict=True)]
        fullbase=[s.veto_only(r,b0,p0,a0,c0) for r,b0,p0,a0,c0 in zip(day,parent,fullz["personal_pooled"],fullz["personal_independent"],fr,strict=True)]
        # Exploratory uncensored fixed threshold is diagnostic only, never a fallback.
        exploratory=c(.60);em=audit.metric(exploratory)
        mask=[np.logical_and.reduce([np.isfinite(z[k][i]).all(1) for k in z]) for i in range(len(day))]
        auc={k:{h:v52.auc(day,[a.max(1) if side==0 else a[:,side-1] for a in z[k]],mask,side) for h,side in (("motion",0),("left",1),("right",2))} for k in z}
        codes={"matched_v53":b,"v54":new,"full_v53":fullbase,"diagnostic_unprotected":exploratory}
        results[name]=dict(fresh=p in FRESH,threshold=th,windows=sum(len(r["tick"]) for r in day),
            trials=288,hand_trials=144,state=contexts(day,router),auc=auc,
            counts={k:old.totals(audit.metric(seq)) for k,seq in codes.items()},
            relative=old.compare(bm,nm),absolute=old.passes(nm),
            diagnostic_relative=old.compare(bm,em),state_fallback_exact=all(np.array_equal(a[v==s.UNKNOWN],b0[v==s.UNKNOWN],equal_nan=True) for a,b0,v in zip(z["ocular_route"],z["personal_pooled"],route,strict=True)),
            negative=negative(day,codes),risk={k:audit.metric(seq) for k,seq in codes.items()})
        print("HELD",name,results[name]["counts"],results[name]["state"]["calibrated"],flush=True)
    lock(out/"held_date_metrics.json",results)
    print("DONE",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v5.4.0"));p.add_argument("--prepare",action="store_true");a=p.parse_args();run(a.report,a.prepare)
