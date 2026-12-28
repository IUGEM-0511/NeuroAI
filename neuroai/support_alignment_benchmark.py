"""Participant-disjoint relative support study, offline only.

Do not claim source/device causality. Forenzo blocked conditions,
Triana mixed runs with different cues, Brandl positive-only. No risk admission.
"""
import argparse
from pathlib import Path
import numpy as np
from . import support_alignment as sa,support_alignment_data as sd,coexistence as co,coexistence_data as cd,coexistence_benchmark as cb,independent_intent as ii,independent_intent_data as dd,independent_intent_benchmark as old,orthogonal_intent as oi,physio_trajectory_data as td

POLICY=dict(version="7.7.0",fit_forenzo=cd.FIT,cal_forenzo=cd.CAL,prior_replay=cd.HELD,held_forenzo=sd.NEW_FORENZO,
    fit_historical=dd.FIT,cal_historical=dd.TUNE,held_sit=sd.NEW_SIT,held_brandl=sd.NEW_BRANDL,
    relative_modes=sa.MODES,strengths=(0.,1.,4.),budgets=sa.BUDGETS,primary_budget=10,
    selection="Forenzo cal people only: max worse matched MI/MIOSA AUC. Relative state: max macro correct rate minus OSA false motor route. All held data loaded after freeze.",
    alignment="same-person first-date/early-run whole-trial labels; require all classes and common-shift agreement; Brandl known-positive earlier run distance probe only",
    risk="no commands, no net-gain evaluation; Forenzo run identity=1, Triana rendered cues differ, Brandl lacks cognitive-only comparators")

def summarize(r,y,route):
    y=np.asarray(y);route=np.asarray(route)
    if y.shape!=route.shape:raise ValueError("labels")
    out={}
    for k in np.unique(y):
        a=y==k;out[str(k)]=dict(total=int(a.sum()),unknown=int((a&(route==-1)).sum()),correct=int((a&(route==k)).sum()),
            motor=int((a&(route>0)).sum()))
    return out

def transitions(y,old_route,new_route):
    """Offline label-route transitions, NOT commands or a safety estimate."""
    y=np.asarray(y);a=np.asarray(old_route)>0;b=np.asarray(new_route)>0
    if y.shape!=a.shape or a.shape!=b.shape or not np.isin(y,[0,1]).all():raise ValueError("shape/labels")
    return dict(positive=int((y==1).sum()),negative=int((y==0).sum()),old_motor_pos=int((a&(y==1)).sum()),new_motor_pos=int((b&(y==1)).sum()),
        recovered_pos=int((~a&b&(y==1)).sum()),lost_pos=int((a&~b&(y==1)).sum()),
        old_motor_neg=int((a&(y==0)).sum()),new_motor_neg=int((b&(y==0)).sum()),
        newly_motor_neg=int((~a&b&(y==0)).sum()),removed_motor_neg=int((a&~b&(y==0)).sum()))

def counts(a):return {str(k):int((a==k).sum()) for k in np.unique(a)}

def state_merit(r,g):
    route,_,_=g.route(r);m=summarize(r,co.labels(r),route)
    return float(np.mean([v["correct"]/v["total"] for v in m.values()])-m["0"]["motor"]/m["0"]["total"])

def auc_choice(cal,arms,base):
    scores={"original":base.score(cal),**{k:h.raw(cal)[0][:,1] for k,h in arms.items()}}
    m=cb.metrics(cal,scores)
    def merit(k):
        a=[m[t]["auc"][k] for t in ("MI","MIOSA")]
        return min(a) if all(v is not None for v in a) else -1.
    key=max(arms,key=merit)
    eligible=all(m[t]["auc"][key] is not None and m[t]["auc"]["original"] is not None and m[t]["auc"][key]>=m[t]["auc"]["original"]+.025 and m[t]["coverage"]>=.75 for t in ("MI","MIOSA"))
    return key,bool(eligible),m

def state_eval(r,g,legacy):
    route,p,d=g.route(r);old_route,_,ad=legacy.route(r)
    dis=sa.discordance(ad,legacy.cut[:,0],d,g.cut)
    # Source absolute-support mismatch is not proven device misalignment.
    return dict(new=summarize(r,co.labels(r),route),legacy=summarize(r,co.labels(r),old_route),
        transitions=transitions(r["y"],old_route,route),discordance=counts(dis))

def personal_state(r,g,legacy):
    early=ii.subset(r,r["session"]==1);later=ii.subset(r,r["session"]==2)
    old_route=legacy.route(later)[0];shared=g.route(later)[0];result={}
    for budget in sa.BUDGETS:
        new=shared.copy();infos={}
        for p in np.unique(later["person"]):
            c=ii.subset(early,early["person"]==p);q=later["person"]==p;t=ii.subset(later,q)
            profile,info=g.profile(c,co.labels(c),budget);new[q]=g.route(t,profile)[0];infos[str(p)]=info
        result[str(budget)]=dict(summary=summarize(later,co.labels(later),new),vs_shared=transitions(later["y"],shared,new),vs_legacy=transitions(later["y"],old_route,new),profiles=infos)
    return dict(windows=len(later["y"]),legacy=summarize(later,co.labels(later),old_route),shared=summarize(later,co.labels(later),shared),budgets=result)

def forenzo_motor(r,base,prior,arms,choice,nuisance,controls,shuffles,transfer):
    scores={"original":base.score(r),"v76":prior.score(r),"forenzo_only":transfer.raw(r)[0][:,1],**{k:h.raw(r)[0][:,1] for k,h in arms.items()},"nuisance":nuisance.raw(r)[0][:,1],
            **{k:h.score(r) for k,h in controls.items()},**{k:h.raw(r)[0][:,1] for k,h in shuffles.items()}}
    m=cb.metrics(r,scores)
    early=ii.subset(r,r["session"]==1);later=ii.subset(r,r["session"]==2)
    motor=arms[choice];s={"original":base.score(later),"shared":motor.raw(later)[0][:,1]};route_shared=motor.route(later)[0];results={}
    for budget in sa.BUDGETS:
        sc=np.full(len(later["y"]),np.nan);route=route_shared.copy();infos={}
        prior_personal=np.full(len(later["y"]),np.nan)
        for p in np.unique(later["person"]):
            c=ii.subset(early,early["person"]==p);q=later["person"]==p;t=ii.subset(later,q)
            prof,info=motor.profile(c,c["y"],budget,local_motor=True);v,prob,_=motor.route(t,prof);route[q]=v;sc[q]=prob[:,1]
            bp,bc=base.adapt(c,budget);prior_personal[q]=base.score(t,bp)
            infos[str(p)]=dict(new=info,original_counts=bc)
        results[str(budget)]=dict(metrics=cb.metrics(later,dict(s,personal=sc,original_personal=prior_personal)),profiles=infos,
            transition=transitions(later["y"],route_shared,route))
    x=sa.features(r,motor.mode,"motor");p=motor.raw(r)[0][:,1];q=np.isfinite(x).all(1)&np.isfinite(p)
    cos=[];both=0;cells=0
    for a in co.cells(r,q):
        def mean(k,v):return v[a&(r["task"]==k)].mean(0)
        u=mean("MI",x)-mean("OSA",x);v=mean("MIOSA",x)-mean("OSA",x);n=np.linalg.norm(u)*np.linalg.norm(v)
        if n>1e-12:cos.append(float(u@v/n))
        both+=int(mean("MI",p)>mean("OSA",p) and mean("MIOSA",p)>mean("OSA",p));cells+=1
    return dict(metrics=m,paired_effect=cb.paired_person_effect(m,choice,"original"),personal=results,
        spatial_contrast=dict(cells=cells,median_cosine=float(np.median(cos)) if cos else None,positive_both=both))

def binary_eval(r,early,later,base,legacy,absolute,motor,transfer,nuisance,controls,shuffles):
    # All routes are descriptive; old three-state/cross-task vs new binary
    # semantics differ, so only motor/nonmotor annotation transitions matter.
    old_route=legacy.route(later)[0];ar,ap,ad=absolute.route(later);mr,mp,md=motor.route(later);tr,tp,tdist=transfer.route(later)
    scores=dict(original=base.score(later),absolute=ap[:,1],relative=mp[:,1],forenzo_only=tp[:,1],nuisance=nuisance.raw(later)[0][:,1],
        **{k:h.score(later) for k,h in controls.items()},**{k:h.raw(later)[0][:,1] for k,h in shuffles.items()})
    metrics=ii.comparable(later,scores)
    a=metrics["relative"]["person_auc"];b=metrics["original"]["person_auc"];delta=np.array([a[p]-b[p] for p in a if p in b])
    rng=np.random.default_rng(7704);effect=dict(people=len(delta),mean=float(delta.mean()) if len(delta) else None,
        ci95=np.quantile(rng.choice(delta,(4000,len(delta)),replace=True).mean(1),[.025,.975]).tolist() if len(delta) else None)
    result=dict(total=len(later["y"]),early=len(early["y"]),metrics=metrics,paired_effect=effect,legacy_vs_relative=transitions(later["y"],old_route,mr),
        absolute_vs_relative=transitions(later["y"],ar,mr),legacy_vs_forenzo_only=transitions(later["y"],old_route,tr),relative=summarize(later,later["y"],mr),
        discordance=counts(sa.discordance(ad,absolute.cut,md,motor.cut)),budgets={})
    for budget in sa.BUDGETS:
        s=np.full(len(later["y"]),np.nan);o=s.copy();route=mr.copy();info={}
        for p in np.unique(later["person"]):
            c=ii.subset(early,early["person"]==p);q=later["person"]==p;t=ii.subset(later,q)
            profile,meta=motor.profile(c,c["y"],budget,local_motor=True);v,prob,_=motor.route(t,profile)
            route[q]=v;s[q]=prob[:,1]
            bp,bc=base.adapt(c,budget);o[q]=base.score(t,bp);info[str(p)]=dict(new=meta,original_counts=bc)
        result["budgets"][str(budget)]=dict(metrics=ii.comparable(later,dict(original=base.score(later),shared=mp[:,1],personal=s,original_personal=o)),
            profiles=info,vs_relative=transitions(later["y"],mr,route),vs_legacy=transitions(later["y"],old_route,route),summary=summarize(later,later["y"],route))
    return result

def brandl_eval(root,legacy,absolute,motor,transfer):
    result={};records=[]
    for p in sd.NEW_BRANDL:
        earlier,meta=sd.load_b(p,"calibration",root);records.append(meta)
        for k in ("clean","news","numbers"):
            r,m=sd.load_b(p,k,root);records.append(m)
            a=legacy.route(r)[0];ar,_,ad=absolute.route(r);v,prob,d=motor.route(r);tr,_,_=transfer.route(r)
            row=dict(total=len(v),legacy_unknown=int((a==-1).sum()),legacy_motor=int((a>0).sum()),relative_unknown=int((v==-1).sum()),relative_motor=int((v==1).sum()),
               absolute_motor=int((ar==1).sum()),forenzo_only_motor=int((tr==1).sum()),discordance=counts(sa.discordance(ad,absolute.cut,d,motor.cut)),
               unaligned_distance_supported=int((np.isfinite(d[:,1])&(d[:,1]<=motor.cut[1])).sum()),probes={})
            for budget in sa.BUDGETS:
                probe,c=motor.positive_probe(earlier,r,budget)
                row["probes"][str(budget)]=dict(counts=c,distance_supported=None if probe is None else int(probe.sum()))
            result[f"{p}:{k}"]=row
    return dict(positive_only=True,records=records,results=result,qualified=False,
        reason="Positive-only conditions; single MI anchor evaluates distance only; no new calibrated motor route, specificity, AUC or commands.")

def offset_probe(r,absolute,motor):
    """Constructed log-power offsets on measured features, not extra EEG or real device proof."""
    p=r["power"];original={"power":p};result={}
    for name,change in (("channel_gain",np.arange(7)[None,:,None]*.8),
                        ("common_band_gain",np.arange(5)[None,None,:]*.8)):
        altered={"power":p+change};row={}
        for key,h in (("absolute",absolute),("relative",motor)):
            a=h.raw(original)[0][:,1];b=h.raw(altered)[0][:,1];q=np.isfinite(a)&np.isfinite(b)
            row[key]=dict(paired=int(q.sum()),mean_abs_score_change=float(np.mean(np.abs(a[q]-b[q]))) if q.any() else None)
        result[name]=row
    return result

def run(out,root):
    f,fit_meta=cd.load(cd.FIT);cal,cal_meta=cd.load(cd.CAL)
    hist=[old.load(k,v,dd.CACHE) for k,v in dd.FIT.items()];hcal=[old.load(k,v,dd.CACHE) for k,v in dd.TUNE.items()]
    hist_all=td.concat(hist)
    base=oi.Detector("specific").fit(hist_all);prior=co.Motor("mu_beta",4.).fit(f)
    legacy=co.StateSupport().fit(f)
    if not legacy.calibrate(cal):raise ValueError("legacy cal")
    states={k:sa.RelativeSupport(k,"state").fit(f) for k in sa.MODES}
    for h in states.values():
        if not h.calibrate([(cal,co.labels(cal))]):raise ValueError("relative state cal")
    state_key=max(states,key=lambda k:state_merit(cal,states[k]));state=states[state_key]
    arms={f"{k}-{s:g}":sa.RelativeSupport(k,"motor",s).fit(f,hist) for k in sa.MODES for s in (0.,1.,4.)}
    choice,eligible,selection=auc_choice(cal,arms,base);motor=arms[choice]
    absolute=sa.RelativeSupport("absolute","motor",motor.strength).fit(f,hist);transfer=sa.RelativeSupport(motor.mode,"motor",motor.strength).fit(f)
    calibration=[(cal,cal["y"]),*[(r,r["y"]) for r in hcal]]
    for h in (absolute,motor):
        if not h.calibrate(calibration):raise ValueError("binary cal")
    if not transfer.calibrate([(cal,cal["y"])]):raise ValueError("transfer cal")
    nuisance=sa.RelativeSupport(motor.mode,"nuisance").fit(f,hist)
    # Forenzo controls trained only on same blocked source; metadata and
    # pre-reference control not used for decisions.
    fcontrols={k:cb.Control(k).fit(f) for k in ("metadata","pre","nuisance_shape")}
    # For matched mixed runs use controls fit on historical mixed runs.
    hcontrols={k:oi.Detector(k).fit(hist_all) for k in ("metadata","pre","nuisance_shape")}
    # Block-preserving Forenzo and whole-trial mixed-run permutation controls.
    # Not a randomization p-value: both cue/timing protocols are confounded.
    shuffles={}
    for seed in (77001,77002,77003):
        shuffled=[dict(r,y=ii.permute_trials(r,seed)) for r in hist]
        shuffles[f"shuffle_{seed}"]=sa.RelativeSupport(motor.mode,"motor",motor.strength).fit(cb.permute_runs(f,seed),shuffled)
    # Only calibration scores and frozen parameters written prior to held loading.
    old.write(out/"freeze.json",dict(policy=POLICY,states={k:h.dump() for k,h in states.items()},state_choice=state_key,
        state_calibration={k:state_merit(cal,h) for k,h in states.items()},legacy=legacy.dump(),
        arms={k:h.dump() for k,h in arms.items()},motor=choice,calibration_eligible=eligible,absolute=absolute.dump(),transfer=transfer.dump(),
        original=base.dump(),prior=prior.dump(),nuisance=nuisance.dump(),controls={k:h.dump() for k,h in fcontrols.items()},shuffles={k:h.dump() for k,h in shuffles.items()}))
    # f and cal are not held; previously studied 6-8 not used for final inference.
    held,held_meta=sd.load_f(root);sit,sit_meta=sd.load_s(root);early,later=old.split(sit)
    fresult=forenzo_motor(held,base,prior,arms,choice,nuisance,fcontrols,shuffles,transfer)
    sitresult=binary_eval(sit,early,later,base,legacy,absolute,motor,transfer,nuisance,hcontrols,shuffles)
    historical={}
    for domain,people in (("scherer",dd.HOLD["scherer"]),("lowcost",old.POLICY["lowcost"])):
        r=old.load(domain,people,dd.CACHE);c,t=old.split(r)
        # Known annotation semantics differ from OSA/MIOSA. Assess motor
        # route on annotated nonmotor only, not true unknown-state accuracy.
        neg=ii.subset(t,t["y"]==0);historical[domain]=dict(windows=len(neg["y"]),legacy=summarize(neg,neg["y"],legacy.route(neg)[0]),
            relative=summarize(neg,neg["y"],motor.route(neg)[0]),forenzo_only=summarize(neg,neg["y"],transfer.route(neg)[0]),
            transition=transitions(neg["y"],legacy.route(neg)[0],motor.route(neg)[0]))
    report=dict(policy=POLICY,fit_windows=len(f["y"]),cal_windows=len(cal["y"]),held_windows=len(held["y"]),records=fit_meta+cal_meta+held_meta+sit_meta,
        choice=choice,state_choice=state_key,calibration_eligible=eligible,selection=selection,forenzo_motor=fresult,
        forenzo_state=state_eval(held,state,legacy),forenzo_personal_state=personal_state(held,state,legacy),sit=sitresult,
        historical_nonmotor=historical,constructed_offset_probe=offset_probe(held,absolute,motor),brandl=brandl_eval(root,legacy,absolute,motor,transfer),
        gate=dict(qualified=False,reason="no randomized identical-stimulus independent paired motor/cognition condition; Brandl positive only"),
        risk=dict(evaluated=False,new_commands=0))
    old.write(out/"report.json",report)
    print("CHOICES",state_key,choice,eligible,"HELD",len(held["y"]),flush=True)
    print("FORENZO",{k:v["auc"] for k,v in fresult["metrics"].items()},flush=True)
    print("STATE",report["forenzo_state"],flush=True)
    print("SIT",sitresult["legacy_vs_relative"],sitresult["absolute_vs_relative"],{k:v["auc"] for k,v in sitresult["metrics"].items()},flush=True)
    print("BRANDL",report["brandl"]["results"],flush=True)
    print("HISTORICAL",historical,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("reports/v7.7.0"));p.add_argument("--root",type=Path,default=sd.ROOT);a=p.parse_args();run(a.out,a.root)
