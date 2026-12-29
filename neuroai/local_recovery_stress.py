"""v9.2 paired recovery replay. v9.1 exact-case forensic audit plus new seeds.
No real hardware, human reaction measurements, or safety certification.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .async_authorization import AsyncAuthorization,LocalStop,answer,revoke
from .async_stress import PRIMARY,HEALTH,STEP,FRAME,LEAD,END,SCENARIOS as V91_SCENARIOS,delay,case as original_case
from .local_reauthorization import RearmWitness,LocalReauthorization
from .sustained_stress import compare,summarize

CANDIDATES=("local_edge","local_edge_ordered","local_edge_ordered_fresh")
ISOLATED="local_edge_isolated"
BASELINES=("local_no_recovery","local_recovery")
EXTRA={"rearm_stuck_high":"common_outage","rearm_stuck_low":"common_outage",
       "rearm_sample_loss":"common_outage","rearm_integrity_fault":"common_outage",
       "rearm_clock_stall":"common_outage",
       "common_stale_after_edge":"common_outage",
       "common_false_consent":"common_outage"}
SCENARIOS=V91_SCENARIOS+tuple(EXTRA)

def path_delay(s,base,t,u,path,direction):
    # Independent stop inputs falsely remain high + both revokes lost.
    # The final explicit common-mode stress also includes a stuck-positive
    # remote witness; all paths can be jointly misleading.
    if s=="all_false_without_outage":
        return None if direction=="revoke" else 3
    if s in ("common_stale_after_edge","common_false_consent"):
        if 250<=t<430 or direction=="revoke":return None
        return 3+int(3*u)
    return delay(base,t,u,path,direction)

def replay(seed, scenario, policy, release, *, trace=False):
    candidate=policy in CANDIDATES+(ISOLATED,)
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
        m=LocalReauthorization(PRIMARY,HEALTH,f"async-case-{seed:012d}",local,rearm,
            budget=48,nonce_factory=nonce,after_reply=policy!="local_edge",
            sample_age=2 if policy=="local_edge_ordered_fresh" else None,isolate_common=policy==ISOLATED)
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
    prompt_time=None
    confirm_after=None
    rearm_pressed=False
    evidence={}
    scheduled_revokes=[]
    late_details=[]
    emissions=[]
    ignored_old=0
    m.begin(rc(0), "left")
    recover = candidate or (policy.endswith("_recovery") and not policy.endswith("_no_recovery"))
    independent = policy.startswith("local_")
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
            else:
                # Aggregate deliveries until the next receiver poll.
                sent.add((kind,path,obj))
        if t%STEP!=0:
            continue
        pr=[o for k,p,o in sent if k=="revoke" and p==0]
        hr=[o for k,p,o in sent if k=="revoke" and p==1]
        p=[o for k,j,o in sent if k=="reply0"]
        h=[o for k,j,o in sent if k=="reply1"]
        sent.clear()
        before=m.state
        if trace:
            for r in p+h:
                if r.challenge.epoch<m.epoch:ignored_old+=1
                if r.challenge.nonce in evidence:evidence[r.challenge.nonce]["poll"]=t
        m.receive(rc(t),p,h,pr,hr)
        if release is not None and t>=release and first_stop is None and m.state=="stopped":
            first_stop=t-release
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
        if t in frames:
            was=m.state
            issued=dict(m.pending) if trace else {}
            observed=set(m.received) if trace else set()
            output=m.virtual_frame(rc(t),t//FRAME,lc(t),predicted="left",quality_ok=True,revision_clear=True,**({"rearm_now":ac(t)} if candidate else {}))
            accepted+=int(was=="proposed" and m.state=="authorized" and m.epoch>1)
            if trace and output:emissions.append(t)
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
                        rearm_sample_age=ac(t)-rearm.last if candidate and rearm.last is not None else None))
    result=dict(intended=intended,good=good,late=late,latest=latest,first_stop=first_stop,
                recoveries=recoveries,accepted=accepted,local_latch=local_latch)
    if trace:result.update(late_details=late_details,ignored_old=ignored_old,emissions=emissions)
    return result


def cases(n,seed):
    if type(n) is not int or n<2 or n%2:raise ValueError("even case count")
    rng=np.random.default_rng(seed)
    return [(int(rng.integers(1,2**31)),int(rng.integers(350,700)) if i%2==0 else None) for i in range(n)]

def worse(a,b):
    return b["late"]>a["late"] or (b["latest"] if b["latest"] is not None else -1)>(a["latest"] if a["latest"] is not None else -1)

def audit():
    """Reproduce ALL original cancelled cases against archived aggregate."""
    out=[]
    for s in V91_SCENARIOS:
        for k,r in cases(200,912):
            if r is None:continue
            base=original_case(k,s,"local_no_recovery",r)
            old=replay(k,s,"local_recovery",r,trace=True)
            if worse(base,old):
                exact=original_case(k,s,"local_recovery",r)
                if any(old[x]!=exact[x] for x in exact):
                    raise RuntimeError("forensic replay mismatch")
                candidates={p:replay(k,s,p,r,trace=True) for p in CANDIDATES}
                out.append(dict(scenario=s,case_seed=k,release=r,baseline=base,v91=old,candidates=candidates))
    # Verify exact archived count, and retain raw traces only privately.
    if len(out)!=28:raise RuntimeError(f"expected 28 archived worse episodes, got {len(out)}")
    return dict(version="9.2.0",source_seed=912,examined_cancelled_episodes=len(V91_SCENARIOS)*100,
                original_worse=len(out),cases=out,
                candidates={p:dict(remaining_worse=sum(worse(x["baseline"],x["candidates"][p]) for x in out),
                                   post_release_frames=sum(x["candidates"][p]["late"] for x in out)) for p in CANDIDATES})

def run(n,seed):
    pair=cases(n,seed);rows={}
    for s in SCENARIOS:
        groups={};summary={}
        for pol in BASELINES+CANDIDATES+("network_no_recovery",):
            outcomes=[(r,replay(k,s,pol,r)) for k,r in pair]
            normal=[x for r,x in outcomes if r is None];cancel=[x for r,x in outcomes if r is not None]
            groups[pol]=cancel;summary[pol]=summarize(normal,cancel)
        screens={p:dict(vs_local_no_recovery=compare(groups["local_no_recovery"],groups[p]),
                        vs_network_no_recovery=compare(groups["network_no_recovery"],groups[p]),
                        vs_v91_recovery=compare(groups["local_recovery"],groups[p]),
                        normal_gain=summary[p]["normal_fraction"]-summary["local_no_recovery"]["normal_fraction"])
                 for p in CANDIDATES+("local_recovery",)}
        rows[s]=dict(policies=summary,screens=screens)
    totals={}
    for p in CANDIDATES+("local_recovery",):
        screen=[r["screens"][p] for r in rows.values()]
        orig=[rows[s]["screens"][p] for s in V91_SCENARIOS]
        totals[p]=dict(macro_normal_gain=float(np.mean([a["normal_gain"] for a in screen])),
                       original_scenarios_gain=float(np.mean([a["normal_gain"] for a in orig])),
                       worse_vs_local=sum(a["vs_local_no_recovery"]["worse_episodes"] for a in screen),
                       worse_vs_network=sum(a["vs_network_no_recovery"]["worse_episodes"] for a in screen),
                       observed_pass=all(a["vs_local_no_recovery"]["observed_no_increase"] and a["vs_network_no_recovery"]["observed_no_increase"] for a in screen) and any(a["normal_gain"]>0 for a in screen))
    return dict(version="9.2.0",scope="synthetic explicit local rearm, conditional scenarios, no device",
                seed=seed,episodes_per_scenario=n,scenarios=rows,policy_screens=totals,operational_admission=False)

def isolated_run(n,seed):
    pair=cases(n,seed);rows={}
    for s in SCENARIOS+("all_false_without_outage",):
        outcomes={}
        summary={}
        for p in ("local_no_recovery","network_no_recovery",ISOLATED):
            r=[(rel,replay(k,s,p,rel)) for k,rel in pair]
            outcomes[p]=[x for rel,x in r if rel is not None]
            summary[p]=summarize([x for rel,x in r if rel is None],outcomes[p])
        rows[s]=dict(policies=summary,screens={ISOLATED:dict(
            vs_local_no_recovery=compare(outcomes["local_no_recovery"],outcomes[ISOLATED]),
            vs_network_no_recovery=compare(outcomes["network_no_recovery"],outcomes[ISOLATED]),
            normal_gain=summary[ISOLATED]["normal_fraction"]-summary["local_no_recovery"]["normal_fraction"])})
    ss=[r["screens"][ISOLATED] for r in rows.values()]
    orig=[rows[s]["screens"][ISOLATED] for s in V91_SCENARIOS]
    return dict(version="9.2.0",seed=seed,episodes_per_scenario=n,scenarios=rows,
                policy_screens={ISOLATED:dict(macro_normal_gain=float(np.mean([x["normal_gain"] for x in ss])),
                    original_scenarios_gain=float(np.mean([x["normal_gain"] for x in orig])),
                    worse_vs_local=sum(x["vs_local_no_recovery"]["worse_episodes"] for x in ss),
                    worse_vs_network=sum(x["vs_network_no_recovery"]["worse_episodes"] for x in ss),
                    observed_pass=all(x["vs_local_no_recovery"]["observed_no_increase"] and x["vs_network_no_recovery"]["observed_no_increase"] for x in ss) and any(x["normal_gain"]>0 for x in ss))},
                operational_admission=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=160);p.add_argument("--seed",type=int,default=922)
    p.add_argument("--audit",action="store_true");p.add_argument("--isolated",action="store_true");a=p.parse_args()
    a.output.write_text(json.dumps(audit() if a.audit else isolated_run(a.episodes,a.seed) if a.isolated else run(a.episodes,a.seed),indent=2)+"\n")
