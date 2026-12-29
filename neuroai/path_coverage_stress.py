"""Paired v9.4 virtual topology and actual emission-time stress. Synthetic only."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .path_coverage import ObservationPath, BoundaryVeto, Ticket, VetoSample
from .active_health_stress import replay_active, ALL_SCENARIOS as OLD_SCENARIOS
from .active_health import ActiveLocalAuthorization, CommitSample, diagnostic_reply
from .async_authorization import AsyncAuthorization, LocalStop, answer, revoke
from .async_stress import PRIMARY,HEALTH,STEP,FRAME,LEAD,END,SCENARIOS as V91_SCENARIOS
from .local_reauthorization import RearmWitness
from .local_recovery_stress import SCENARIOS, EXTRA, ISOLATED, replay, path_delay,cases,worse
from .sustained_stress import compare,summarize

DIAG_KEYS=(b"virtual-diagnostic-key-93-a",b"virtual-diagnostic-key-93-b")
POLICIES=("covered_recovered","covered_staged5","covered_all")
NEW_LAWS={"upstream_test_bypass":"main_outage","shared_supply":"main_outage","unknown_coverage":"main_outage","inhibit_stuck":"main_outage","hidden_common":"common_unobservable","slow_inhibit":"variable_delay","inhibit_dropout":"main_outage"}
BASE=("local_no_recovery","network_no_recovery",ISOLATED)
NEW={"diagnostic_stuck_high":"main_outage","diagnostic_stuck_low":"main_outage",
     "diagnostic_loss":"main_outage","diagnostic_delay":"main_outage",
     "diagnostic_replay":"variable_delay","commit_reader_loss":"main_outage",
     "commit_cached_sample":"variable_delay","slow_commit_readback":"variable_delay",
     "common_unobservable":"all_false_without_outage"}
ALL_SCENARIOS=OLD_SCENARIOS+tuple(NEW_LAWS)

def replay_coverage(seed, scenario, policy, release, *, trace=False):
    # Additional laws have a matching v9.2 transport tape; they alter
    # diagnostic/commit observations only unless explicitly documented.
    original=scenario
    law=NEW_LAWS.get(scenario,scenario)
    if policy not in POLICIES:
        return replay_active(seed,law,policy,release,trace=trace)
    scenario=NEW.get(law,law)
    paths=[]
    for name in ("hold_a","hold_b","inhibit"):
        domains=tuple(name+":"+d for d in ("transducer","conditioner","adapter","power","clock"))
        if original=="shared_supply":domains=domains[:-2]+("common_power",domains[-1])
        exercised=domains[1:] if original=="upstream_test_bypass" else domains
        paths.append(ObservationPath(name,domains,exercised,original!="unknown_coverage"))
    gate=BoundaryVeto(paths)
    stage_delay=5 if policy=="covered_staged5" else 0
    test_ok=original!="inhibit_stuck"
    inhibit_lag=int(np.random.default_rng(seed ^ 0x94B7).integers(1,4))
    if original=="slow_inhibit":inhibit_lag=int(np.random.default_rng(seed ^ 0x94B7).integers(8,21))
    blocked=0
    emissions=[]
    inhibit_observations=[]
    def finish(t):
        nonlocal blocked
        ticket=gate.pending
        if ticket is None:return False
        # This is a physical-input model, not an oracle at the release instant.
        held=(release is None or t<release+inhibit_lag) or original=="hidden_common" or law=="common_unobservable"
        sample=VetoSample(ticket,rc(t),t,held,original!="inhibit_dropout")
        out=gate.release(rc(t),sample,session=m.session,epoch=m.epoch,
            still_authorized=(m.state=="authorized" and not m.terminal and local.allows(lc(t))
                and (m.epoch==1 or rearm.allows(ac(t),m.prompt))),test_ok=test_ok)
        if trace:inhibit_observations.append(dict(t=t,held=sample.held,valid=sample.valid,authorized=out))
        if not out:
            blocked+=1
            m._stop(gate.reason,True)
        return out
    candidate=True
    old_scenario=EXTRA.get(scenario,scenario)
    rng = np.random.default_rng(seed)
    tape = rng.random((1501, 9))
    # Offset is deliberately large. Independent bounded oscillator drift,
    # varying remote processing time and scheduler sampling are modeled.
    ro, so, lo = rng.integers(1000, 1000000, size=3)
    rr, sr, lr = 1 + rng.uniform(-.001, .001, size=3)
    if scenario == "offset_drift":
        rr, sr, lr = 1.02, .98, 1.01  # exaggerated stress, not hardware spec
    def rc(t):
        return int(ro+min(t,510)*rr) if scenario=="receiver_clock_stall" else int(ro+t*rr)-(100 if scenario=="receiver_clock_reversal" and t>=510 else 0)
    def lc(t):
        return int(lo+min(t,510)*lr) if scenario=="local_clock_stall" else int(lo+t*lr)-(100 if scenario=="local_clock_reversal" and t>=510 else 0)
    def sc(t): return int(so+t*sr)
    local = LocalStop(20)
    n = 0
    def nonce():
        nonlocal n
        n += 1
        return f"test-{seed:012d}-{n:06d}"
    if candidate:
        rearm=RearmWitness(timeout=20,response_budget=250,low_dwell=5)
        m=ActiveLocalAuthorization(PRIMARY,HEALTH,f"async-case-{seed:012d}",local,rearm,
            budget=48,nonce_factory=nonce,after_reply=True,isolate_common=True,
            diagnostic_keys=DIAG_KEYS,scope="all" if policy=="covered_all" else "recovered",
            final_read=True)
    else:
        m=AsyncAuthorization(PRIMARY,HEALTH,f"async-case-{seed:012d}",local,
                             budget=48,nonce_factory=nonce)
    # A fourth modeled clock and independent input response delay. The
    # extra RNG does not alter the original v9.1 tape or clock draws.
    extra_rng=np.random.default_rng(seed ^ 0x91A2)
    ao=int(extra_rng.integers(1000,1000000))
    ar=float(1+extra_rng.uniform(-.001,.001))
    aphase=int(extra_rng.integers(0,STEP))
    reaction=int(extra_rng.integers(35,66))
    off_delay=int(extra_rng.integers(7,16))
    alag=int(extra_rng.integers(1,12))
    def ac(t):
        return int(ao+(min(t,510) if scenario=="rearm_clock_stall" else t)*ar)
    # Independent modeled transducer propagation (not human measurements).
    # Neither direct adapter may return the true hidden release label.
    fast_rng=np.random.default_rng(seed ^ 0x93D1)
    commit_lags=tuple(int(x) for x in fast_rng.integers(1,7,size=2))
    if law=="slow_commit_readback":
        commit_lags=tuple(int(x) for x in fast_rng.integers(8,21,size=2))
    # The all-false diagnostic-bypass case deliberately matches the normal
    # readback pattern while every consent input falsely remains affirmative.
    test_bypass=law=="common_unobservable"
    probe_count=probe_failed=commit_count=0
    last_probes={}
    previous_commit=None
    prompt_time=None
    confirm_after=None
    rearm_pressed=False
    evidence={}
    scheduled_revokes=[]
    late_details=[]
    observed_frames=[]
    ignored_old=0
    m.begin(rc(0), "left")
    recover = candidate or (policy.endswith("_recovery") and not policy.endswith("_no_recovery"))
    independent = True  # all v9.3 candidates retain the v9.2 independent stop
    queue = defaultdict(list)
    sent = set()
    frames = list(range(FRAME, END, FRAME))
    challenges = {f-LEAD:f for f in frames}
    late = good = intended = recoveries = accepted = 0
    latest = first_stop = None
    local_latch = None
    wake = rng.integers(0, STEP)
    local_delay = int(rng.integers(1, 12)) if scenario != "local_slow_release" else int(rng.integers(15, 46))
    release_epoch = None
    def schedule(d, t, item):
        if d is not None and t+d <= 1500:
            queue[t+d].append(item)
    for t in range(0, END+200):
        active = t < END and (release is None or t < release)
        if release is not None and t == release:
            release_epoch = m.epoch
            for path, key in enumerate((PRIMARY, HEALTH)):
                rd=path_delay(scenario,old_scenario,t,tape[t,path],path,"revoke")
                if trace:scheduled_revokes.append(None if rd is None else t+rd)
                schedule(rd,t,("revoke",path,revoke(key,m.session,release_epoch,"left")))
        # Local watchdog is independently clocked and runs every virtual ms.
        # Without local intervention, the comparison arm models a constant
        # held input; this is an ablation, not a deployable configuration.
        if t % STEP == wake:
            loss = independent and scenario=="local_sample_loss" and 300<=t<650
            stuck = independent and (scenario in ("local_stuck_held","all_stop_paths_fault") or scenario in ("common_stale_after_edge","common_false_consent","all_false_without_outage"))
            held = True if not independent or stuck else (release is None or t < release+local_delay)
            if not loss:
                local.observe(lc(t), t, held)
        local.tick(lc(t))
        if local.latched and local_latch is None:local_latch=t
        if candidate:
            if m.prompt is not None and t%STEP==aphase:
                # User response to the local rearm prompt is scripted;
                # confirmation is a separate deliberate action, not a
                # predicted EEG label nor a value derived from stop input.
                if not rearm_pressed and t>=confirm_after and active:
                    rearm_pressed=True
                held=((t<prompt_time+off_delay and active) or rearm_pressed) and (release is None or t<release+alag)
                if scenario=="rearm_stuck_high":held=True
                if scenario=="rearm_stuck_low":held=False
                if scenario in ("common_stale_after_edge","common_false_consent"):
                    held=(t<prompt_time+off_delay and active) or rearm_pressed
                if scenario!="rearm_sample_loss":
                    rearm.observe(ac(t),t,m.prompt,held,
                        integrity_ok=scenario!="rearm_integrity_fault")
            rearm.tick(ac(t))
        # Forward challenge arrival and reply creation are event-scheduled
        # separately; sender waits its own clock. The witness checks actual
        # simulated hold at reply creation, never predicts future release.
        for kind,path,obj in queue.pop(t,()):
            if kind == "request":
                # Independent remote-clock reaction time, in sender ticks.
                wait = int(19+10*tape[t,4]) if obj.kind=="confirm" else int(1+3*tape[t,4])
                target = sc(t) + wait
                qt=t+1
                while sc(qt)<target:qt+=1
                queue[qt].append(("make",path,obj))
            elif kind == "make":
                key=(PRIMARY,HEALTH)[path]
                reply=answer(obj,key,explicit_hold=active or (scenario in ("common_false_consent","all_false_without_outage") and t<END))
                if trace and reply is not None:
                    evidence[obj.nonce]={"made":t,"epoch":obj.epoch,"kind":obj.kind}
                if reply is not None:
                    d=path_delay(scenario,old_scenario,t,tape[t,2+path],path,"reply")
                    if trace:evidence[obj.nonce]["arrival"]=None if d is None else t+d
                    schedule(d,t,("reply"+str(path),path,reply))
                    if scenario=="duplicate_reorder" and d is not None:
                        schedule(d+95,t,("reply"+str(path),path,reply))
            elif kind=="diagnostic":
                sent.add((kind,path,obj))
            else:
                # Aggregate deliveries until the next receiver poll.
                sent.add((kind,path,obj))
        if t%STEP!=0:
            continue
        pr=[o for k,p,o in sent if k=="revoke" and p==0]
        hr=[o for k,p,o in sent if k=="revoke" and p==1]
        p=[o for k,j,o in sent if k=="reply0"]
        h=[o for k,j,o in sent if k=="reply1"]
        diagnostics=[o for k,j,o in sent if k=="diagnostic"]
        sent.clear()
        before=m.state
        if trace:
            for r in p+h:
                if r.challenge.epoch<m.epoch:ignored_old+=1
                if r.challenge.nonce in evidence:evidence[r.challenge.nonce]["poll"]=t
        m.receive(rc(t),p,h,pr,hr)
        if diagnostics:m.observe_diagnostics(rc(t),diagnostics)
        if release is not None and t>=release and first_stop is None and m.state=="stopped":
            first_stop=t-release
        # Receiver deliveries/revokes precede any staged emission in this tick.
        if gate.pending is not None and t not in frames:
            ticket=gate.pending
            out=finish(t)
            if out:
                good+=int(active)
                if trace:emissions.append(t)
                if release is not None and t>=release:
                    late+=1;latest=t-release
                    if trace:late_details.append(dict(t=t,release=release,epoch=m.epoch,inhibit_lag=inhibit_lag,staged=True))
        if t in challenges:
            if recover and m.state=="stopped" and not m.terminal:
                try:
                    if candidate:
                        m.recover(rc(t),"left",lc(t),rearm_now=ac(t))
                        prompt_time=t
                        confirm_after=t+reaction
                        rearm_pressed=False
                    else:m.recover(rc(t),"left",lc(t))
                    recoveries+=1
                except ValueError:pass
            challenges_now=m.issue(rc(t),challenges[t]//FRAME,rearm_now=ac(t)) if candidate else m.issue(rc(t),challenges[t]//FRAME)
            for c in challenges_now:
                path=int(c.kind=="health")
                schedule(path_delay(scenario,old_scenario,t,tape[t,6+path],path,"request"),t,("request",path,c))
            for i,probe in m.probes.items():
                probe_count+=1
                observed=probe.pattern
                # A test that traverses a stuck readback path cannot return
                # both levels. A bypassed path is a different fault law.
                stuck_high=(scenario in ("local_stuck_held","all_stop_paths_fault","common_stale_after_edge","common_false_consent","all_false_without_outage") and i==0) or (scenario in ("rearm_stuck_high","common_stale_after_edge","common_false_consent","all_false_without_outage") and i==1)
                if law=="diagnostic_stuck_high" and i==1:stuck_high=True
                if not test_bypass and stuck_high:observed=(1,)*len(observed)
                if (scenario=="rearm_stuck_low" or law=="diagnostic_stuck_low") and i==1:observed=(0,)*len(observed)
                reply=diagnostic_reply(probe,DIAG_KEYS[i],observed)
                if observed!=probe.pattern:probe_failed+=1
                d=4+int(8*tape[t,i])
                if law=="diagnostic_loss" and i==1:d=None
                if law=="diagnostic_delay" and i==1:d=70
                if law=="diagnostic_replay" and i in last_probes:reply=last_probes[i]
                last_probes[i]=diagnostic_reply(probe,DIAG_KEYS[i],observed)
                schedule(d,t,("diagnostic",i,reply))
        if t in frames:
            was=m.state
            issued=dict(m.pending) if trace else {}
            observed=set(m.received) if trace else set()
            commit_observation=[]
            proof_snapshot=dict(remote=sorted(m.received),test_proofs=sorted(m.proved),
                  local_state=local.reason,local_sample=local.sequence,
                  rearm_state=rearm.state,rearm_sample=rearm.sequence,epoch=m.epoch,state=m.state) if trace else None
            def reader(session,epoch,command,frame,nonce,now):
                nonlocal commit_count,previous_commit
                commit_count+=1
                samples=[]
                for i,lag in enumerate(commit_lags):
                    # A synchronous *read* can have physical propagation
                    # lag. Neither sample is simply the current truth.
                    held=release is None or t<release+lag
                    if epoch>1 and i==1:held=held and rearm_pressed
                    if i==0 and scenario in ("local_stuck_held","all_stop_paths_fault","common_stale_after_edge","common_false_consent","all_false_without_outage"):held=True
                    if i==1 and scenario in ("rearm_stuck_high","common_stale_after_edge","common_false_consent","all_false_without_outage"):held=True
                    integrity=not (law=="commit_reader_loss" and i==1)
                    samples.append(CommitSample(session,epoch,command,frame,nonce,i,now,t,held,integrity))
                ans=tuple(samples)
                if law=="commit_cached_sample" and previous_commit is not None:ans=previous_commit
                previous_commit=tuple(samples)
                if trace:commit_observation.extend((s.sensor,s.now,s.sequence,s.held,s.integrity_ok) for s in ans)
                return ans
            parent_deadline=m.deadline
            output=m.virtual_frame(rc(t),t//FRAME,lc(t),predicted="left",quality_ok=True,
                                   revision_clear=True,rearm_now=ac(t),reader=reader,receiver_clock=lambda:rc(t))
            if output and (m.epoch>1 or policy=="covered_all"):
                # Parent acceptance is necessary, never sufficient.
                emit=rc(t+stage_delay)
                ticket=Ticket(m.session,m.epoch,t//FRAME,nonce(),emit,parent_deadline)
                if not gate.stage(ticket,parent_accepted=True,test_ok=test_ok):
                    blocked+=1;m._stop(gate.reason,True);output=False
                elif stage_delay:output=False
                else:output=finish(t)
            if output and trace:emissions.append(t)
            if trace:observed_frames.append(dict(t=t,**proof_snapshot,commit=commit_observation,output=output))
            accepted+=int(was=="proposed" and m.state=="authorized" and m.epoch>1)
            intended+=int(active);good+=int(active and output)
            if release is not None and t>=release and output:
                late+=1;latest=t-release
                if trace:
                    late_details.append(dict(t=t,release=release,epoch=m.epoch,
                        primary=evidence.get(issued.get("confirm",issued.get("permit")).nonce,{}) if "confirm" in issued or "permit" in issued else {},
                        health=evidence.get(issued["health"].nonce,{}) if "health" in issued else {},
                        both_received=sorted(observed),local_last=local.last,
                        local_sample_age=lc(t)-local.last,local_detect_delay=local_delay,
                        local_stuck=stuck,revokes_arrival=scheduled_revokes[:],
                        ignored_old_epoch_replies=ignored_old,
                        rearm_state=rearm.state if candidate else None,
                        rearm_sample_age=ac(t)-rearm.last if candidate and rearm.last is not None else None,
                        commit_lags=commit_lags,diagnostic_reason=m.diag_reason))
    result=dict(intended=intended,good=good,late=late,latest=latest,first_stop=first_stop,
                recoveries=recoveries,accepted=accepted,local_latch=local_latch,
                probe_count=probe_count,probe_failed=probe_failed,commit_count=commit_count,
                diagnostic_reason=m.diag_reason,commit_lags=commit_lags,blocked=blocked,inhibit_lag=inhibit_lag,coverage_qualified=gate.coverage.qualified)
    if trace:result.update(late_details=late_details,ignored_old=ignored_old,observed_frames=observed_frames,emissions=emissions,inhibit_observations=inhibit_observations)
    return result


def run(n,seed):
    pair=cases(n,seed)
    profiles=BASE[:2]+("diagnostic_commit_recovered",)+POLICIES
    rows={}
    for s in ALL_SCENARIOS:
        outcomes={p:[(rel,replay_coverage(k,s,p,rel)) for k,rel in pair] for p in profiles}
        summaries={p:summarize([x for r,x in rr if r is None],[x for r,x in rr if r is not None]) for p,rr in outcomes.items()}
        screens={}
        for p in profiles[2:]:
            cancel=[x for r,x in outcomes[p] if r is not None]
            screens[p]={q:compare([x for r,x in outcomes[q] if r is not None],cancel) for q in profiles[:3] if q!=p}
            screens[p]["gain"]=summaries[p]["normal_fraction"]-summaries[profiles[0]]["normal_fraction"]
        rows[s]=dict(policies=summaries,screens=screens)
    totals={}
    for p in profiles[2:]:
        gains=[r["screens"][p]["gain"] for r in rows.values()]
        totals[p]=dict(macro_normal_gain=float(np.mean(gains)),
            worse_vs_local=sum(r["screens"][p][profiles[0]]["worse_episodes"] for r in rows.values()),
            worse_vs_network=sum(r["screens"][p][profiles[1]]["worse_episodes"] for r in rows.values()),
            absolute_affected=sum(r["policies"][p]["affected_episodes"] for r in rows.values()),
            absolute_post_release_frames=sum(r["policies"][p]["post_release_frames"] for r in rows.values()))
        totals[p]["observed_pass"]=bool(totals[p]["worse_vs_local"]==0 and totals[p]["worse_vs_network"]==0 and min(gains)>=0 and np.mean(gains)>0)
    return dict(version="9.4.0",scope="synthetic paired fault model; no physical safety guarantee",seed=seed,episodes_per_scenario=n,scenarios=rows,policy_screens=totals,operational_admission=False)

def boundary(seed=936, count=30, shifted=False):
    rng=np.random.default_rng(seed)
    tapes=[(int(rng.integers(1,2**31)),int(rng.choice([450,500,550,600,650]))) for _ in range(count)]
    profiles=("diagnostic_commit_recovered",)+POLICIES
    rows={}
    for s in ("variable_delay","drop"):
        rows[s]={}
        for gap in (0,1,2,3,5,10):
            d={p:dict(pairs=0,worse=0,late=0) for p in profiles}
            for k,frame in tapes:
                rel=frame+(5 if shifted else 0)-gap
                b=replay_coverage(k,s,"local_no_recovery",rel)
                for p in profiles:
                    a=replay_coverage(k,s,p,rel)
                    d[p]["pairs"]+=1;d[p]["worse"]+=int(worse(b,a));d[p]["late"]+=a["late"]
            rows[s][str(gap)]=d
    totals={p:{metric:sum(r[p][metric] for s in rows.values() for r in s.values()) for metric in ("pairs","worse","late")} for p in profiles}
    return dict(scope="conditional repeated boundary tapes, not prevalence",seed=seed,shifted_boundary=shifted,scenarios=rows,totals=totals)

def audit_cases():
    rng=np.random.default_rng(936)
    tapes=[(int(rng.integers(1,2**31)),int(rng.choice([450,500,550,600,650]))) for _ in range(30)]
    rows=[]
    for scenario in ("variable_delay","drop"):
        for gap in (0,1,2,3,5,10):
            for seed,frame in tapes:
                release=frame-gap
                b=replay_coverage(seed,scenario,"local_no_recovery",release)
                old=replay_coverage(seed,scenario,"diagnostic_commit_recovered",release)
                if worse(b,old):
                    rows.append(dict(scenario=scenario,seed=seed,frame=frame,gap=gap,release=release,
                        baseline=b,v93=replay_active(seed,scenario,"diagnostic_commit_recovered",release,trace=True),
                        candidates={p:replay_coverage(seed,scenario,p,release,trace=True) for p in POLICIES}))
    if len(rows)!=22:raise RuntimeError("historical 22-case parity failed")
    hidden=[]
    for k,rel in cases(60,948):
        if rel is None:continue
        a=replay_coverage(k,"hidden_common","covered_all",None,trace=True)
        b=replay_coverage(k,"hidden_common","covered_all",rel,trace=True)
        hidden.append(dict(seed=k,release=rel,
            same_emissions=a["emissions"]==b["emissions"],
            same_inhibit=a["inhibit_observations"]==b["inhibit_observations"],
            same_parent_snapshots=a["observed_frames"]==b["observed_frames"],late=b["late"]))
    return dict(source_seed=936,case_tapes=360,remaining=22,rows=rows,
        residual_worse={p:sum(worse(r["baseline"],r["candidates"][p]) for r in rows) for p in POLICIES},
        hidden_common=dict(pairs=len(hidden),same_emissions=sum(r["same_emissions"] for r in hidden),
            same_inhibit=sum(r["same_inhibit"] for r in hidden),same_parent_snapshots=sum(r["same_parent_snapshots"] for r in hidden),
            late=sum(r["late"] for r in hidden),rows=hidden))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=40);p.add_argument("--seed",type=int,default=940)
    p.add_argument("--audit",action="store_true");p.add_argument("--boundary",action="store_true");p.add_argument("--shifted",action="store_true")
    a=p.parse_args()
    result=audit_cases() if a.audit else (boundary(a.seed,a.episodes,a.shifted) if a.boundary else run(a.episodes,a.seed))
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result.get("policy_screens",result.get("totals",result.get("residual_worse"))),flush=True)
