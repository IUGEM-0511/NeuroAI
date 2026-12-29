"""Paired offline virtual plant screen. Abstract effect quanta only."""
import argparse,json
from pathlib import Path
import numpy as np
from .execution_isolation import ActionKind, Contract, Dispatch, Readback
from .execution_isolation_stress import (SCENARIOS as OLD, KINDS, DURATION, BUDGET, METRICS,
    parents, topology, simulate as previous, profile_parent, aggregate, deteriorates)
from .local_recovery_stress import cases
from .staged_execution import StagedExecution, StageEscrow, StageApproval, StageFeedback, envelope
from .async_stress import END, FRAME

EXTRA={"stage_approval_gap":"ideal","stage_approval_replay":"ideal","stage_approval_invalid":"ideal",
       "false_stop_feedback":"brake_overrun","escrow_overrun":"brake_overrun","elevated_impact":"ideal"}
SCENARIOS=OLD+tuple(EXTRA)
BASE=("strict_local","strict_recovery","bounded_local","bounded_recovery")
CANDIDATES=("fixed_local","dynamic_local","dynamic_recovery","wait_local","wait_recovery")
PROFILES=BASE+CANDIDATES
HIDDEN=("hidden_common","common_unobservable","all_false_without_outage","common_false_consent","common_stale_after_edge","all_stop_paths_fault")

def simulate(seed,law,release,kind,profile,parent,*,plant_factory=StageEscrow,action_duration=None):
    rng=np.random.default_rng(seed ^ 0x95D7)
    lag=int(rng.integers(1,4));brake=int(rng.integers(1,3))
    if law in ("declared_slow_path","slow_inhibit","hidden_slow_path"):lag=12
    if law in ("brake_overrun","false_stop_feedback","escrow_overrun"):brake=9
    declared=12 if law in ("declared_slow_path","slow_inhibit") else 3
    contract=Contract(topology(law),declared,0,2)
    governor=StagedExecution(contract,fixed=profile.startswith("fixed"),boundary_wait=1 if profile.startswith("wait") else 0)
    phase=int(rng.integers(0,11))
    false_hold=law in HIDDEN
    post_units=retained=post_starts=post_complete=last_delay=completed=starts=blocked=rollbacks=faults=0
    affected_actions=0;traces=[];max_brake=0;max_transient=0;stage_overruns=0;max_stage=0;max_retained=0;transient_violation=False;retained_violation=False
    risk=envelope(kind,law=="elevated_impact")
    first_latch=parent.get("local_latch")
    for frame in parent["emissions"]:
        duration=DURATION if action_duration is None else action_duration(frame)
        if type(duration) is not int or not 1<=duration<=DURATION:raise ValueError("virtual duration")
        ticket=Dispatch("episode:"+str(seed),frame,"frame:"+str(frame),frame,frame+duration+2)
        if not governor.start(ticket,kind,duration,frame,parent_accepted=True,
              snapshot_verified=law!="unqualified_snapshot",elevated=law=="elevated_impact"):
            blocked+=1;continue
        plant=plant_factory(ticket)
        effect=[];restored=False;brake_started=None;coast=0;last_approval=None;cap_breaches=0;actual_stopped=True
        for now in range(frame,frame+duration+25):
            held=release is None or now<release+lag or false_hold
            sample=Readback(ticket,now,now,held,law not in ("monitor_bad_integrity","inhibit_stuck"))
            if law in ("monitor_gap","inhibit_dropout","local_sample_loss") and (now+phase)%11==0:sample=None
            if law=="monitor_replay" and now>frame and (now+phase)%11==0:sample=Readback(ticket,now-1,now-1,held,True)
            boundary=governor.state=="running" and governor.issued==governor.target and governor.issued<duration
            approval=StageApproval(ticket,governor.stage+1,now,now,held,True) if boundary else None
            if boundary and law=="stage_approval_gap" and (now+phase)%7==0:approval=None
            if boundary and law=="stage_approval_replay" and last_approval is not None and (now+phase)%3==0:approval=last_approval
            if boundary and law=="stage_approval_invalid" and (now+phase)%5==0:approval=StageApproval(ticket,governor.stage+1,now,now,held,False)
            if approval is not None:last_approval=approval
            fb=StageFeedback(ticket,now,plant.stage,len(effect),
                actual_stopped or (law=="false_stop_feedback" and brake_started is not None),
                restored,not (law=="feedback_loss" and (now+phase)%7==0))
            d=governor.tick(now,sample=sample,approval=approval,feedback=fb,
                 parent_revoked=first_latch is not None and now>=first_latch)
            if d.permit is not None:
                max_stage=max(max_stage,d.permit.units)
                if not plant.accept(d.permit,now):
                    # Grant is not sufficient for actual effects; isolated
                    # plant rejects a permit while moving/remaining escrow.
                    governor.state="fault";governor.latched=True;d=type(d)("brake")
            if d.command=="advance":
                if plant.effect(now):effect.append(now)
                actual_stopped=plant.stopped
            elif d.command=="brake":
                plant.revoke()
                if not actual_stopped and brake_started is None:brake_started=now
            if brake_started is not None and not actual_stopped:
                if coast<brake and len(effect)<duration:
                    ok=plant.effect(now)
                    if ok:effect.append(now);coast+=1
                    elif law=="escrow_overrun":
                        # Explicit physical counterexample: escrow fails and
                        # coast continues even if software reports stopped.
                        if not hasattr(plant,"allow_extra_effect") or plant.allow_extra_effect(now):
                            effect.append(now);coast+=1;cap_breaches+=1
                        else:
                            plant.halt();actual_stopped=True
                if coast>=brake or len(effect)>=duration or (plant.stopped and law!="escrow_overrun"):
                    plant.halt();actual_stopped=True
            if d.command=="restore" and actual_stopped and law!="rollback_failure":restored=True
            state=governor.state
            if actual_stopped and state in ("completed","halted","rolled_back","fault"):break
        state=governor.state
        if hasattr(plant,"finalize"):
            plant.finalize(actual_stopped=actual_stopped,state=state,effects=len(effect))
        max_brake=max(max_brake,coast);stage_overruns+=cap_breaches;faults+=int(state=="fault")
        rollbacks+=int(restored)
        if not effect:blocked+=1;continue
        starts+=1
        late=[t for t in effect if release is not None and t>=release]
        if late:
            affected_actions+=1;post_units+=len(late);retained+=0 if restored else len(late)
            post_starts+=int(effect[0]>=release);post_complete+=int(len(effect)==duration)
            last_delay=max(last_delay,late[-1]-release+1);max_transient=max(max_transient,len(late))
            residual=0 if restored else len(late);max_retained=max(max_retained,residual)
            transient_violation|=len(late)>risk.transient;retained_violation|=residual>risk.retained
        completed+=int(state=="completed" and len(effect)==duration and not restored and (release is None or effect[-1]<release))
        traces.append(dict(start=frame,effect=effect,state=state,restored=restored,actual_stopped=actual_stopped,
             coast=coast,cap_breaches=cap_breaches))
    return dict(completed=completed,starts=starts,blocked=blocked,post_units=post_units,
       retained_post_units=retained,post_starts=post_starts,post_completions=post_complete,
       last_post_delay=last_delay,affected_actions=affected_actions,rollbacks=rollbacks,
       faults=faults,max_brake=max_brake,max_action_post_units=max_transient,stage_overruns=stage_overruns,
       max_stage=max_stage,max_retained=max_retained,transient_violation=int(transient_violation),retained_violation=int(retained_violation),traces=traces)

def one(seed,law,rel):
    base=EXTRA.get(law,law);pp=parents(seed,base,rel)
    return {k.value:{**{p:previous(seed,base,rel,k,p,profile_parent(p,pp)) for p in BASE},
                      **{p:simulate(seed,law,rel,k,p,pp["covered_recovered" if p.endswith("recovery") else "local_no_recovery"]) for p in CANDIDATES}}
             for k in KINDS}

def evaluate(n,seed,laws=SCENARIOS):
    tapes=cases(n,seed);result={}
    for law in laws:
        episodes=[(rel,one(s,law,rel)) for s,rel in tapes];result[law]={}
        for kind in KINDS:
            rows=[(rel,a[kind.value]) for rel,a in episodes]
            totals={p:aggregate(rows,p) for p in PROFILES}
            for p in CANDIDATES:
                totals[p]["stage_overruns"]=sum(x[p]["stage_overruns"] for _,x in rows)
                totals[p]["max_stage"]=max(x[p]["max_stage"] for _,x in rows)
                for m in ("transient_violation","retained_violation"):
                    totals[p][m]=sum(x[p][m] for rel,x in rows if rel is not None)
            comparisons={p:{b:sum(deteriorates(x[b],x[p]) for rel,x in rows if rel is not None)
                for b in BASE+("dynamic_local","dynamic_recovery") if b!=p} for p in CANDIDATES}
            result[law][kind.value]=dict(profiles=totals,worse=comparisons)
    totals={}
    for kind in KINDS:
        rows=[v[kind.value] for v in result.values()]
        totals[kind.value]={}
        for p in PROFILES:
            v=[r["profiles"][p] for r in rows]
            ag={m:sum(x[m] for x in v) for m in ("post_units","retained_post_units","post_starts","post_completions","affected","rollbacks","monitor_faults","post_budget_exceed")}
            ag["normal_fraction"]=float(np.mean([x["normal_fraction"] for x in v]))
            ag["max_post_delay"]=max(x["max_post_delay"] for x in v)
            if p in CANDIDATES:
                ag["stage_overruns"]=sum(x["stage_overruns"] for x in v)
                for m in ("transient_violation","retained_violation"):ag[m]=sum(x[m] for x in v)
                ag["worse"]={b:sum(r["worse"][p][b] for r in rows) for b in rows[0]["worse"][p]}
            totals[kind.value][p]=ag
    return dict(version="9.6.0",scope="synthetic abstract effect units; no measured hardware",seed=seed,
        episodes_per_law=n,laws=result,totals=totals,operational_admission=False)

def hidden_audit():
    rows=[]
    for k,rel in cases(60,968):
        if rel is None:continue
        a=parents(k,"hidden_common",None)["covered_recovered"]
        b=parents(k,"hidden_common",rel)["covered_recovered"]
        h=simulate(k,"hidden_common",None,ActionKind.INTERRUPTIBLE,"dynamic_recovery",a)
        r=simulate(k,"hidden_common",rel,ActionKind.INTERRUPTIBLE,"dynamic_recovery",b)
        rows.append({"seed":k,"release":rel,"identical": [x["effect"] for x in h["traces"]]==[x["effect"] for x in r["traces"]],
            "post":r["post_units"],"retained":r["retained_post_units"]})
    return {"pairs":len(rows),"identical":sum(x["identical"] for x in rows),"post":sum(x["post"] for x in rows),"retained":sum(x["retained"] for x in rows),"rows":rows}

def audit_old(path):
    history=json.loads(Path(path).read_text());rows=[]
    for rec in history["rows"]:
        res=one(rec["seed"],rec["scenario"],rec["release"])
        # Confirm original profiles exactly match stored outcomes.
        for k in KINDS:
            for p in BASE:
                old=rec["results"][k.value][p]
                assert all(res[k.value][p][m]==old[m] for m in METRICS), (k,p)
        rows.append(dict(seed=rec["seed"],scenario=rec["scenario"],release=rec["release"],results=res))
    summary={}
    for k in KINDS:
        summary[k.value]={p:{m:sum(r["results"][k.value][p][m] for r in rows) for m in METRICS[:-1]} for p in PROFILES}
    return dict(count=len(rows),summary=summary,rows=rows,hidden=hidden_audit())

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=30);p.add_argument("--seed",type=int,default=960)
    p.add_argument("--audit",type=Path);p.add_argument("--old-only",action="store_true");a=p.parse_args()
    r=audit_old(a.audit) if a.audit else evaluate(a.episodes,a.seed,OLD if a.old_only else SCENARIOS)
    a.output.write_text(json.dumps(r,indent=2)+"\n");print(r.get("totals",r.get("summary")),flush=True)
