"""v5.0 locked, disjoint historical selection/calibration/risk and fresh audit."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import beta
from . import effector_rhythm_benchmark as v49,effector_rhythm as m,effector_rhythm_data as d
from . import wrcc_rhythm_data as w,synchrony_rest_data as rest,module_synchrony as s
from . import topology_benchmark as b,delayed_intent as old
from .delayed_intent_benchmark import lock
from .effector_benchmark import summarize

FRESH=(6,7,8,9)
BASE=v49.BASE
TOPO=v49.TOPOLOGY
FIXED=(.60,.60)
GRID=tuple((a,z,h) for a,z in b.GRID for h in (0,1,2))
POLICY=dict(version="5.0.0",release=False,zhou="v4.9 same donors 1–4, development 5–7, replay 8–20",
    wang="v4.9 repeat 15 previously assessed participants, first 160 train, 80 risk hold, second day first 40 excluded, remaining 200 test",
    wrcc="New participants 6–9, first 45 fit, next 15 risk hold, last 30 test; numbered trial files not chronological days",
    fresh=FRESH,rest="NEMAR on004584/v1.0.0, first ten controls 101–110, eyes open; first 120 s only per protocol, 0–30 s reference, 30–120 s evaluation. No target label calibration; donor-only matched montage.",
    model="Same regularized 50/50 shared/personal broad topology and adaptive fine band heads. Personal adaptive retained only if held trial Brier improves >=.003 in all eligible person/date strata and at least two dates. External single-date subjects use broad, no claim of individual longitudinal frequency stability.",
    split="Zhou first date early runs + session3 run0 fit. Session3 run1 and session4 run0/1 whole source trial groups (trial//3)%3 partition into band selection 0, module recalibration 1, risk selection 2. Two dates required for local maps. Global development distinct persons. Final date run0 excluded and following runs independent replay. No final day labels in fitting.",
    calibration="Regularized monotone class/person/date-balanced Platt maps for fused motion and side output, on trial means; per-person prior global, unavailable falls back to global. Not calibrated real-world probabilities.",
    synchrony="Both modules need 2 consecutive confirmations. h=0 exact synchronous; h=1/2 previous 0.25/0.5 s confirmation permitted, current one must confirm and all intervening quality, ticks, motion and side floors must pass. No labels, phases or future windows in predictor.",
    risk="Freeze configurations using only risk partition; absolute and paired class, person and date risk against both prior power and topology controls; require clean correct counts greater than both and neither direction count reduced. No positive eligible config -> abstain. Fixed .60/.60 diagnostics are not risk-cleared. Distinct shared-only rest policy calibrated on development before rest.",
    grid=GRID,fixed=FIXED,baseline=BASE,topology=TOPO,risks=old.RISK)

def parts(scores):
    return [{k:[s.history_partition(r,i) for r in rows] for k,rows in scores.items()} for i in range(3)]

def models():
    fc=v49.group("fit",True);fl=v49.group("fit",False)
    donors=[r for r in fc if r["date"]==d.first(int(r["person"].split("-")[1]))]
    refs={p:m.ref(m.split([r for r in donors if r["person"]==p],"zhou")[0]) for p in sorted({r["person"] for r in donors})}
    a={mode:m.HeadModel(donors+fl,refs,mode) for mode in ("power","topology","adaptive")}
    donor14=w.donor_rows()
    refs14={p:m.ref(m.split([r for r in donor14 if r["person"]==p],"zhou")[0]) for p in sorted(refs)}
    aa={mode:m.HeadModel(donor14,refs14,mode) for mode in ("power","topology","adaptive")}
    return a,aa

def raw_scores(rows,shared,setup):
    return b.pri(m.score(rows,shared,setup)[0])

def shared_only(rows,shared,refs):
    out={k:[] for k in ("power","topology","adaptive")}
    for r in rows:
        q=r["ok"]&(r["phase"]!=v49.dd.EARLY);a=refs.get(r["person"])
        for mode in out:
            z={h:np.full(len(q),np.nan) for h in s.HEADS}
            if a is not None and q.any():
                for h,vals in shared[mode].score(r["power"][q],a).items():z[h][q]=vals
            out[mode].append(dict({k:r[k] for k in ("person","domain","date","run","ok","y","phase","trial","tick")},**z))
    return b.pri(out)

def derived(scores,keep,maps,multi=True):
    broad=scores["topology_multi" if multi else "topology"];ad=scores["adaptive_multi" if multi else "adaptive_single"]
    gate=[];cal=[]
    for a,z in zip(broad,ad,strict=True):
        p=a["person"];r=b.decision(s.gate(a,z,keep.get(p,{})));gate.append(r);cal.append(s.apply(r,maps[p]))
    return dict(power=broad_decision(scores["power"]),topology=broad_decision(broad),
                adaptive=broad_decision(ad),gated=gate,calibrated=cal)
def broad_decision(rows):return [b.decision(r) for r in rows]

def joint_for_setup(setup,shared,global_prior=None):
    holds=[r for z in setup.values() for r in z["multi_hold"]];raw=raw_scores(holds,shared,setup);a,c,r=parts(raw)
    keep={};detail={}
    for p in sorted(setup):
        aa=[x for x in a["topology_multi"] if x["person"]==p]
        bb=[x for x in a["adaptive_multi"] if x["person"]==p]
        keep[p],detail[p]=s.select_heads(aa,bb)
    chosen=[b.decision(s.gate(x,y,keep[x["person"]])) for x,y in zip(c["topology_multi"],c["adaptive_multi"],strict=True)]
    if global_prior is None:global_prior,global_flags=s.calibrate(chosen)
    else:global_flags=None
    maps={};fit={}
    for p in sorted(setup):
        maps[p],fit[p]=s.calibrate([x for x in chosen if x["person"]==p],global_prior)
    return dict(keep=keep,band_detail=detail,maps=maps,map_fit=fit,global_prior=global_prior,global_fit=global_flags),derived(r,keep,maps)

def refs_for(rows):
    return sorted({r["person"] for r in rows})

def controls(scores):
    return s.commands(scores["power"],(*BASE,0)),s.commands(scores["topology"],(*TOPO,0))

class Risk:
    def __init__(self,scores):
        self.rows=scores["power"];self.audit=v49.Audit(self.rows);self.base,self.top=controls(scores)
        self.ref=[]
        for z in (self.base,self.top):
            a=self.audit.metric(z);self.ref.append((a,self.audit.risks(z),self.audit.dayrisk(z),old.totals(a)))
    def acceptable(self,z):
        q=self.audit.metric(z);t=old.totals(q)
        for mm,pp,dd,bt in self.ref:
            if t["correct"]<=bt["correct"] or t["left_correct"]<bt["left_correct"] or t["right_correct"]<bt["right_correct"]:return False
            if not self.audit.strict(z,mm,pp,dd):return False
        return True
    def select(self,rows,horizons=(0,1,2)):
        best=None
        for cfg in GRID:
            if cfg[2] not in horizons:continue
            z=s.commands(rows,cfg)
            if not self.acceptable(z):continue
            t=old.totals(self.audit.metric(z));key=(t["correct"],t["left_correct"],t["right_correct"],-t["wrong"],-t["false_trials"],-cfg[2],cfg[0],cfg[1])
            if best is None or key>best[0]:best=(key,cfg,t)
        return None if best is None else dict(config=best[1],risk_hold_counts=best[2])

def select(scores):
    risk=Risk(scores);return {k:risk.select(scores["calibrated"],h) for k,h in (("same_time",(0,)),("synchrony",(0,1,2)))}
def subset_person(scores,p):return {k:[r for r in v if r["person"]==p] for k,v in scores.items()}
def personals(scores):return {p:select(subset_person(scores,p)) for p in refs_for(scores["power"])}
def config(p):return None if p is None else p["config"]
def person_commands(rows,policy,key="synchrony"):
    return [s.commands([r],config(policy.get(r["person"],{}).get(key)))[0] for r in rows]

def timing_pair(rows,base,new):
    """Post-hoc paired audit; time relative to first scored late window,
    not physiological onset. A clean correct trial has no wrong output.
    All outcomes, including unavailable trials, stay in the denominator.
    """
    out={}
    for c in (1,2):
        count=dict(trials=0,base_clean=0,new_clean=0,restored_from_silence=0,lost_clean=0,
                   new_wrong=0,paired_clean=0)
        delays=[]
        for r,a,z in zip(rows,base,new,strict=True):
            for t in np.unique(r["trial"][r["y"]==c]):
                q=(r["y"]==c)&(r["trial"]==t);x=a[q];y=z[q];ticks=r["tick"][q]
                oc=(x==c).any() and not (x==3-c).any()
                nc=(y==c).any() and not (y==3-c).any()
                count["trials"]+=1;count["base_clean"]+=int(oc);count["new_clean"]+=int(nc)
                count["restored_from_silence"]+=int(not (x>0).any() and nc)
                count["lost_clean"]+=int(oc and not nc)
                count["new_wrong"]+=int(not (x==3-c).any() and (y==3-c).any())
                if oc and nc:
                    delays.append(float((ticks[np.flatnonzero(y==c)[0]]-ticks[np.flatnonzero(x==c)[0]])*.25))
        count["paired_clean"]=len(delays)
        count["median_paired_first_output_delta_seconds"]=float(np.median(delays)) if delays else None
        count["earlier_paired"]=sum(v<0 for v in delays);count["later_paired"]=sum(v>0 for v in delays)
        out[str(c)]=count
    return out

def clean_report(scores,global_policy,local_policy,timing=None):
    rows=scores["power"];power,top=controls(scores)
    out={"matched_power":power,"prior_topology":top}
    for k in ("topology","adaptive","gated","calibrated"):
        out["fixed_"+k]=s.commands(scores[k],(*FIXED,0))
    out["fixed_raw_sync"]=s.commands(scores["gated"],(*FIXED,2))
    out["fixed_calibrated_sync"]=s.commands(scores["calibrated"],(*FIXED,2))
    for k in ("same_time","synchrony"):
        out["global_"+k]=s.commands(scores["calibrated"],config(global_policy[k]))
        out["personal_"+k]=person_commands(scores["calibrated"],local_policy,k)
    if timing is not None:
        timing.update(raw=timing_pair(rows,out["fixed_gated"],out["fixed_raw_sync"]),calibrated=timing_pair(rows,out["fixed_calibrated"],out["fixed_calibrated_sync"]),personal=timing_pair(rows,out["personal_same_time"],out["personal_synchrony"]))
    a=v49.Audit(rows);bt=a.metric(top);bp=a.risks(top);bd=a.dayrisk(top)
    p0=a.metric(power);pd=a.dayrisk(power)
    result={}
    for k,z in out.items():
        q=summarize(rows,z,power);mm=a.metric(z);qq=a.dayrisk(z)
        q["topology_paired"]=old.compare(bt,mm)["no_increase"]
        q["topology_hierarchical_pass"]=a.strict(z,bt,bp,bd)
        q["date_pass_power"]=all(old.passes(v) and old.compare(pd[j],v)["no_increase"] for j,v in qq.items())
        q["safe_gain_both"]=bool(q["observed_safe_gain"] and q["date_pass_power"] and q["topology_hierarchical_pass"] and q["totals"]["correct"]>old.totals(bt)["correct"] and q["totals"]["left_correct"]>=old.totals(bt)["left_correct"] and q["totals"]["right_correct"]>=old.totals(bt)["right_correct"])
        result[k]=q
    coverage=dict(people=len(refs_for(rows)),runs=len(rows),windows=sum(len(r["ok"]) for r in rows),rejected=sum(int((~r["ok"]).sum()) for r in rows),
      trials={str(c):sum(len(np.unique(r["trial"][r["y"]==c])) for r in rows) for c in sorted({int(c) for r in rows for c in np.unique(r["y"])})})
    confidence={k:v49.quality(v) for k,v in scores.items()}
    return dict(coverage=coverage,methods=result,confidence=confidence)

def show(name,result):
    print(name,"COVERAGE",result["coverage"],flush=True)
    for k,x in result["methods"].items():print(name,k,x["totals"],"pass",x["budget"],x["paired"]["no_increase"],x["all_people_pass"],x["topology_hierarchical_pass"],"gain",x["safe_gain_both"],flush=True)
    for k,pp in result["confidence"].items():
        z={h:{f:round(float(np.mean([v[h][f] for v in pp.values() if h in v])),4) for f in ("auc","brier","ece")} for h in ("left_right","hand_nonhand") if any(h in v for v in pp.values())}
        print(name,k,"CONFIDENCE",z,flush=True)

def external_setup(cal,shared,prior):
    setup=m.setups(cal,shared);holds=[r for z in setup.values() for r in z["first_hold"]]
    maps={p:prior for p in setup};keep={p:{} for p in setup}
    risk=derived(raw_scores(holds,shared,setup),keep,maps,False)
    return setup,keep,maps,personals(risk)

def shared_setup(dev,shared):
    holds=[r for z in dev.values() for r in z["multi_hold"]];refs={p:z["multi_ref"] for p,z in dev.items()}
    raw=shared_only(holds,shared,refs)
    a,c,r=parts(raw)
    # Shared-only no individualized rhythm retention; independent shared map.
    prior,flags=s.calibrate(broad_decision(c["topology"]))
    def derived_shared(raw):
        t=broad_decision(raw["topology"]);return dict(power=broad_decision(raw["power"]),topology=t,
            adaptive=broad_decision(raw["adaptive"]),gated=t,calibrated=[s.apply(x,prior) for x in t])
    risk=derived_shared(r)
    return prior,flags,select(risk)

def rest_report(shared,prior,policy):
    mfest=rest.manifest();raw=[rest.load(p,mfest) for p in rest.PEOPLE]
    refs={};evals=[];physical=[]
    for r in raw:
        # The source README documents only a 120 s protocol; source files
        # are longer, so conservatively restrict to first documented 120 s.
        prefix=m.subset(r,r["tick"]<=116);refs[r["person"]]=m.ref([prefix])
        test=m.subset(r,(r["tick"]>=120)&(r["tick"]<=476))
        evals.append(test)
        physical.append(dict(person=r["person"],source_seconds=(len(r["ok"])-1)*.25+1,reference_ok=refs[r["person"]] is not None,reference_good=int(prefix["ok"].sum())))
    x=shared_only(evals,shared,refs);t=broad_decision(x["topology"]);c=[s.apply(r,prior) for r in t]
    methods={"matched_power":s.commands(broad_decision(x["power"]),(*BASE,0)),"prior_topology":s.commands(t,(*TOPO,0)),
        "fixed_topology":s.commands(t,(*FIXED,0)),"fixed_raw_sync":s.commands(t,(*FIXED,2)),
        "fixed_calibrated":s.commands(c,(*FIXED,0)),"fixed_calibrated_sync":s.commands(c,(*FIXED,2)),
        "global_same_time":s.commands(c,config(policy["same_time"])),"global_synchrony":s.commands(c,config(policy["synchrony"]))}
    out={}
    for k,z in methods.items():
        pp=[]
        for r,cmd in zip(t,z):
            priorcmd=np.r_[0,cmd[:-1]];starts=(cmd>0)&((priorcmd!=cmd)|np.r_[True,np.diff(r["tick"])!=1])
            n=len(cmd);eligible=r["ok"]&np.isfinite(r["motion"])&np.isfinite(r["direction"])
            pp.append(dict(person=r["person"],frames=n,eligible=int(eligible.sum()),episodes=int(starts.sum()),left_episodes=int((starts&(cmd==1)).sum()),right_episodes=int((starts&(cmd==2)).sum()),active=int((cmd>0).sum())))
        frames=sum(p["frames"] for p in pp);eligible=sum(p["eligible"] for p in pp);ep=sum(p["episodes"] for p in pp)
        n=len(pp);hits=sum(p["episodes"]>0 for p in pp)
        out[k]=dict(frames=frames,eligible=eligible,episodes=ep,active=sum(p["active"] for p in pp),
            exposure_hours=frames*.25/3600,episodes_per_hour=ep/(frames*.25/3600),
            eligible_episodes_per_hour=ep/(eligible*.25/3600) if eligible else None,
            people_with_false=hits,upper95_people_any_false=float(beta.ppf(.95,hits+1,n-hits)) if hits<n else 1.,people=pp)
    return dict(people=len(raw),physical=physical,methods=out)

def run(path):
    path.mkdir(parents=True,exist_ok=True);lock(path/"frozen_protocol.json",POLICY)
    shared,shared14=models()
    dev=m.setups(v49.group("validation",True),shared);dp,ds=joint_for_setup(dev,shared);gp=select(ds)
    sharedprior,sharedflags,sharedpolicy=shared_setup(dev,shared)
    print("DEVELOPMENT",gp,"SHARED-only",sharedpolicy,flush=True)
    replay=m.setups(v49.group("replay",True),shared);rp,rs=joint_for_setup(replay,shared,dp["global_prior"]);rpol=personals(rs)
    wang,wkeep,wmaps,wpol=external_setup(v49.group("external",True),shared,dp["global_prior"])
    wf=w.manifest()
    # Load only training and risk-hold slices into estimators. Test labels
    # are never passed to any fitted component, band gate or policy search.
    wr=[w.load(p,wf) for p in FRESH]
    wrsetup,wrkeep,wrmaps,wrpol=external_setup([m.subset(r,r["trial"]<60) for r in wr],shared14,dp["global_prior"])
    frozen=dict(dev=dp,global_policy=gp,shared_only_prior=sharedprior,shared_only_fit=sharedflags,shared_only_policy=sharedpolicy,
                replay=rp,replay_policy=rpol,wang_policy=wpol,wrcc_policy=wrpol)
    lock(path/"frozen_parameters.json",frozen)
    print("FROZEN",flush=True)
    timing={k:{} for k in ("zhou","wang","wrcc")}
    _,later=v49.final_blocks(v49.group("replay",False));res=clean_report(derived(raw_scores(later,shared,replay),rp["keep"],rp["maps"]),gp,rpol,timing["zhou"]);show("zhou_replay",res)
    _,later=v49.final_blocks(v49.group("external",False));wa=clean_report(derived(raw_scores(later,shared,wang),wkeep,wmaps,False),gp,wpol,timing["wang"]);show("wang_replay",wa)
    _,later=v49.final_blocks(wr);wx=clean_report(derived(raw_scores(later,shared14,wrsetup),wrkeep,wrmaps,False),gp,wrpol,timing["wrcc"]);show("wrcc_fresh",wx)
    rr=rest_report(shared,sharedprior,sharedpolicy)
    for k,x in rr["methods"].items():print("CONTINUOUS_REST",k,{a:x[a] for a in ("frames","eligible","episodes","active","episodes_per_hour","people_with_false")},flush=True)
    lock(path/"temporal_diagnostics.json",timing)
    lock(path/"metrics.json",dict(policy=POLICY,frozen=frozen,zhou=res,wang=wa,wrcc=wx,rest=rr,release=False))
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--report",type=Path,default=Path("reports/v5.0.0"));run(a.parse_args().report)
