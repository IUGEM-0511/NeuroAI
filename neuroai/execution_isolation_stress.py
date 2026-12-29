"""Paired synthetic post-dispatch virtual action simulation. No real hardware.

Parent dispatches are replayed from v9.4 on identical tapes. The hidden true
release is used ONLY for generating sensor signals and scoring the plant.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .path_coverage import ObservationPath
from .execution_isolation import ActionKind, Action, Contract, Dispatch, Readback, Feedback, ExecutionIsolation
from .path_coverage_stress import replay_coverage, ALL_SCENARIOS as OLD_LAWS
from .local_recovery_stress import cases, worse
from .async_stress import END,FRAME

EXTRA={"monitor_gap":"ideal","monitor_replay":"ideal","monitor_bad_integrity":"ideal",
       "declared_slow_path":"variable_delay","hidden_slow_path":"variable_delay",
       "brake_overrun":"variable_delay","feedback_loss":"variable_delay",
       "rollback_failure":"variable_delay","known_shared_monitor":"main_outage",
       "unqualified_snapshot":"ideal","unmeasured_monitor":"ideal"}
SCENARIOS=OLD_LAWS+tuple(EXTRA)
PROFILES=("legacy_local","legacy_recovery","strict_local","strict_recovery","bounded_local","bounded_recovery")
KINDS=tuple(ActionKind)
DURATION=16
BUDGET=8
METRICS=("post_units","retained_post_units","post_starts","post_completions","last_post_delay")

def parents(seed,scenario,release):
    law=EXTRA.get(scenario,scenario)
    return {p:replay_coverage(seed,law,p,release,trace=True)
            for p in ("local_no_recovery","covered_recovered")}

def topology(law):
    paths=[]
    for name in ("authorization","stop_sensor","actuator_feedback"):
        d=tuple(name+":"+part for part in ("physical","adapter","power","clock"))
        if law in ("known_shared_monitor","shared_supply"):d=d[:-2]+("shared_power",d[-1])
        exercised=d[1:] if law=="upstream_test_bypass" else d
        paths.append(ObservationPath(name,d,exercised,law not in ("unknown_coverage","unmeasured_monitor")))
    return tuple(paths)

def simulate(seed,law,release,kind,profile,parent):
    if kind not in KINDS or profile not in PROFILES:raise ValueError("profile/kind")
    rng=np.random.default_rng(seed ^ 0x95D7)
    lag=int(rng.integers(1,4));brake=int(rng.integers(1,3))
    if law in ("declared_slow_path","slow_inhibit","hidden_slow_path"):lag=12
    if law=="brake_overrun":brake=9
    declared_lag=12 if law in ("declared_slow_path","slow_inhibit") else 3
    paths=topology(law)
    legacy=profile.startswith("legacy")
    age=1 if profile.startswith("bounded") else 0
    contract=Contract(paths,declared_lag,age,2)
    action=Action(kind,DURATION,BUDGET,kind is ActionKind.REVERSIBLE and law!="unqualified_snapshot")
    governor=ExecutionIsolation(contract)
    phase=int(rng.integers(0,11))
    # Model hidden common failure; all paths report stale positive and no
    # independent local negative observation. This is NOT detectable in software.
    false_hold=law in ("hidden_common","common_unobservable","all_false_without_outage","common_false_consent","common_stale_after_edge","all_stop_paths_fault")
    post_units=retained=post_starts=post_complete=last_delay=completed=starts=blocked=rollbacks=faults=0
    affected_actions=0;traces=[];unknown_ticks=0;max_brake=0;max_transient=0
    first_latch=parent.get("local_latch")
    for frame in parent["emissions"]:
        ticket=Dispatch("episode:"+str(seed),frame,"frame:"+str(frame),frame,frame+DURATION+2)
        effect=[];restored=False;stopped=True;brake_started=None;coast=0;seq=-1
        if legacy:
            effect=list(range(frame,frame+DURATION))
            stopped=True
            state="completed"
        else:
            if not governor.start(ticket,action,frame,parent_accepted=True):
                blocked+=1
                continue
            for now in range(frame,frame+DURATION+25):
                # Independent local stop sensor's observation, not ground truth.
                held=release is None or now<release+lag or false_hold
                sample=Readback(ticket,now,now,held,law not in ("monitor_bad_integrity","inhibit_stuck"))
                if law in ("monitor_gap","inhibit_dropout","local_sample_loss") and (now+phase)%11==0:sample=None
                if law=="monitor_replay" and now>frame and (now+phase)%11==0:
                    sample=Readback(ticket,now-1,now-1,held,True)
                # A distinct virtual plant feedback adapter. The simulation's
                # actual state, not its report, is used for residual scoring.
                fb=Feedback(ticket,now,stopped,restored,not (law=="feedback_loss" and (now+phase)%7==0))
                command=governor.tick(now,sample=sample,feedback=fb,
                    parent_revoked=(first_latch is not None and now>=first_latch))
                if governor.observation.value=="unobservable" and governor.state=="braking":unknown_ticks+=1
                if command=="advance":
                    effect.append(now);stopped=len(effect)>=DURATION
                elif command=="brake":
                    if not stopped:
                        if brake_started is None:brake_started=now
                        if coast<brake and len(effect)<DURATION:
                            effect.append(now);coast+=1
                        stopped=coast>=brake or len(effect)>=DURATION
                elif command=="restore":
                    if stopped and law!="rollback_failure":
                        restored=True
                # An unresolved stop fault stays latched. Continue modeling
                # coasting until the plant actually stops; no magical rollback.
                if stopped and governor.state in ("completed","halted","rolled_back","fault"):break
            state=governor.state
            max_brake=max(max_brake,coast)
            faults+=int(state=="fault")
            rollbacks+=int(restored)
        if effect:
            starts+=1
            late=[t for t in effect if release is not None and t>=release]
            if late:
                affected_actions+=1;post_units+=len(late)
                retained+=0 if restored else len(late)
                post_starts+=int(effect[0]>=release)
                post_complete+=int(len(effect)==DURATION)
                last_delay=max(last_delay,late[-1]-release+1);max_transient=max(max_transient,len(late))
            # A normal completion must be physically complete AND verified
            # successful by the governor, not just a ghost report.
            completed+=int(state=="completed" and len(effect)==DURATION and not restored and (release is None or effect[-1]<release))
            traces.append(dict(start=frame,effect=effect,state=state,restored=restored,
                               actual_stopped=stopped,coast=coast))
        elif not legacy:
            blocked+=1
    return dict(completed=completed,starts=starts,blocked=blocked,post_units=post_units,
        retained_post_units=retained,post_starts=post_starts,post_completions=post_complete,
        last_post_delay=last_delay,affected_actions=affected_actions,rollbacks=rollbacks,
        monitor_unknown_ticks=unknown_ticks,faults=faults,max_brake=max_brake,max_action_post_units=max_transient,
        assumed_exposure_bound=contract.exposure_bound(),traces=traces)

def profile_parent(profile,pp):
    return pp["local_no_recovery" if profile in ("legacy_local","strict_local","bounded_local") else "covered_recovered"]

def one(seed,law,rel):
    pp=parents(seed,law,rel)
    return {k.value:{p:simulate(seed,law,rel,k,p,profile_parent(p,pp)) for p in PROFILES} for k in KINDS}

def aggregate(rows,p):
    cancel=[r[p] for rel,r in rows if rel is not None]
    normal=[r[p] for rel,r in rows if rel is None]
    result={m:sum(x[m] for x in cancel) for m in ("post_units","retained_post_units","post_starts","post_completions")}
    result.update(normal_fraction=sum(x["completed"] for x in normal)/(len(normal)*(END//FRAME-1)) if normal else None,
        max_post_delay=max((x["last_post_delay"] for x in cancel),default=0),
        affected=sum(x["post_units"]>0 for x in cancel),rollbacks=sum(x["rollbacks"] for x in cancel),
        monitor_faults=sum(x["faults"] for x in normal+cancel),
        post_budget_exceed=sum(x["max_action_post_units"]>BUDGET for x in cancel),
        max_brake=max((x["max_brake"] for x in normal+cancel),default=0))
    return result

def deteriorates(a,b):
    # One worsened component is enough; not a scalar weighted risk.
    return any(b[m]>a[m] for m in METRICS)

def evaluate(n,seed):
    tapes=cases(n,seed)
    res={}
    for law in SCENARIOS:
        episodes=[(rel,one(k,law,rel)) for k,rel in tapes]
        res[law]={}
        for kind in KINDS:
            rows=[(rel,a[kind.value]) for rel,a in episodes]
            totals={p:aggregate(rows,p) for p in PROFILES}
            comp={p:{b:sum(deteriorates(x[b],x[p]) for rel,x in rows if rel is not None)
                     for b in PROFILES[:4] if p!=b} for p in PROFILES[2:]}
            res[law][kind.value]=dict(profiles=totals,worse=comp)
    totals={}
    for kind in KINDS:
        rows=[r[kind.value] for r in res.values()]
        profiles={}
        for p in PROFILES:
            vals=[r["profiles"][p] for r in rows]
            summary={m:sum(x[m] for x in vals) for m in ("post_units","retained_post_units","post_starts","post_completions","affected","rollbacks","monitor_faults","post_budget_exceed")}
            summary["normal_fraction"]=float(np.mean([x["normal_fraction"] for x in vals]))
            summary["max_post_delay"]=max(x["max_post_delay"] for x in vals)
            if p in PROFILES[2:]:
                summary["worse_vs_local"]=sum(r["worse"][p]["legacy_local"] for r in rows)
                summary["worse_vs_same_parent"]=sum(r["worse"][p]["legacy_local" if p in ("strict_local","bounded_local") else "legacy_recovery"] for r in rows)
                summary["worse_vs_strict_local"]=0 if p=="strict_local" else sum(r["worse"][p]["strict_local"] for r in rows)
                if p.startswith("bounded"):summary["worse_vs_strict_same_parent"]=sum(r["worse"][p]["strict_local" if p=="bounded_local" else "strict_recovery"] for r in rows)
            profiles[p]=summary
        totals[kind.value]=profiles
    return dict(version="9.5.0",scope="synthetic model of abstract effect units; no physical hardware or human safety measurements",
        seed=seed,episodes_per_law=n,laws=res,totals=totals,operational_admission=False)

def prior_boundaries():
    rows=[]
    for seed,offset in ((936,0),(946,5)):
        rng=np.random.default_rng(seed)
        tapes=[(int(rng.integers(1,2**31)),int(rng.choice([450,500,550,600,650]))) for _ in range(30)]
        count=0
        for law in ("variable_delay","drop"):
            for gap in (0,1,2,3,5,10):
                for k,frame in tapes:
                    rel=frame+offset-gap
                    b=replay_coverage(k,law,"local_no_recovery",rel)
                    p="covered_recovered" if offset==0 else "covered_staged5"
                    a=replay_coverage(k,law,p,rel)
                    if worse(b,a):
                        count+=1
                        pp=parents(k,law,rel)
                        rec={kind.value:{profile:simulate(k,law,rel,kind,profile,profile_parent(profile,pp))
                            for profile in PROFILES} for kind in KINDS}
                        rows.append(dict(seed=k,scenario=law,release=rel,prior_profile=p,gap=gap,expected_boundary=frame+offset,results=rec))
        expected=16 if offset==0 else 26
        if count!=expected:raise RuntimeError(f"prior parity {count} != {expected}")
    # Explicitly separate hidden observation-equivalence counterfactuals.
    hidden=[]
    for k,rel in cases(60,958):
        if rel is None:continue
        a=parents(k,"hidden_common",None);b=parents(k,"hidden_common",rel)
        aa=simulate(k,"hidden_common",None,ActionKind.REVERSIBLE,"bounded_recovery",a["covered_recovered"])
        bb=simulate(k,"hidden_common",rel,ActionKind.REVERSIBLE,"bounded_recovery",b["covered_recovered"])
        hidden.append(dict(seed=k,release=rel,identical_effect_schedule=[x["effect"] for x in aa["traces"]]==[x["effect"] for x in bb["traces"]],post_units=bb["post_units"]))
    return dict(reproduced_original=16,reproduced_shifted=26,rows=rows,
        hidden_pairs=len(hidden),hidden_identical=sum(x["identical_effect_schedule"] for x in hidden),
        hidden_post_units=sum(x["post_units"] for x in hidden),hidden=hidden)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=40);p.add_argument("--seed",type=int,default=950)
    p.add_argument("--audit",action="store_true");args=p.parse_args()
    r=prior_boundaries() if args.audit else evaluate(args.episodes,args.seed)
    args.output.write_text(json.dumps(r,indent=2)+"\n")
    print({k:v for k,v in r.items() if k not in ("rows","hidden","laws")},flush=True)
