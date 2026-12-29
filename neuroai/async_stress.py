"""Reproducible asynchronous synthetic replay; no measured network or hardware."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .async_authorization import AsyncAuthorization, LocalStop, answer, revoke
from .sustained_stress import compare, summarize

PRIMARY = b"virtual-primary-key-91"
HEALTH = b"virtual-health-key-91!"
STEP = 5
FRAME = 50
LEAD = 40
END = 1000
SCENARIOS = (
    "ideal", "offset_drift", "variable_delay", "slow_round_trip",
    "drop", "duplicate_reorder", "main_outage", "health_outage",
    "common_outage", "both_revokes_lost", "delayed_both_revokes_lost",
    "local_sample_loss", "local_stuck_held", "all_stop_paths_fault",
    "local_slow_release", "receiver_clock_reversal", "local_clock_reversal",
    "late_old_epoch_reply", "receiver_clock_stall", "local_clock_stall",
)
POLICIES = ("network_no_recovery", "network_recovery",
            "local_no_recovery", "local_recovery")
# Global simulation time is exclusive to the simulator; the receiver uses
# its clock only, remote sender uses its own clock for waiting, local gate
# uses third clock. No network packet supplies any remote timestamp.

def delay(s, t, u, path, direction):
    if s == "offset_drift" or s == "ideal":
        return 3
    if s == "variable_delay":
        return (2, 6, 12, 19)[min(3, int(u*4))]
    if s == "slow_round_trip":
        return (10, 20, 35)[min(2, int(u*3))]
    if s == "drop":
        return None if u < .12 else 3 + int(7*u)
    if s == "duplicate_reorder":
        return 5 + int(25*u)
    if s == "main_outage" and path == 0 and 300 <= t < 650:
        return None
    if s == "health_outage" and path == 1 and 300 <= t < 650:
        return None
    if s in ("common_outage", "all_stop_paths_fault") and 300 <= t < 650:
        return None
    if direction == "revoke" and s in ("both_revokes_lost", "delayed_both_revokes_lost", "all_stop_paths_fault"):
        return None
    if s == "delayed_both_revokes_lost":
        return 13
    if s == "late_old_epoch_reply" and direction == "reply" and 300 <= t < 380:
        return 190
    return 3 + int(3*u)


def case(seed, scenario, policy, release):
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
    m = AsyncAuthorization(PRIMARY, HEALTH, f"async-case-{seed:012d}",
                           local, budget=48, nonce_factory=nonce)
    m.begin(rc(0), "left")
    recover = policy.endswith("_recovery") and not policy.endswith("_no_recovery")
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
                schedule(delay(scenario, t, tape[t,path], path, "revoke"),
                         t, ("revoke", path, revoke(key,m.session,release_epoch,"left")))
        # Local watchdog is independently clocked and runs every virtual ms.
        # Without local intervention, the comparison arm models a constant
        # held input; this is an ablation, not a deployable configuration.
        if t % STEP == wake:
            loss = independent and scenario=="local_sample_loss" and 300<=t<650
            stuck = independent and scenario in ("local_stuck_held", "all_stop_paths_fault")
            held = True if not independent or stuck else (release is None or t < release+local_delay)
            if not loss:
                local.observe(lc(t), t, held)
        local.tick(lc(t))
        if local.latched and local_latch is None:local_latch=t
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
                reply=answer(obj,key,explicit_hold=active)
                if reply is not None:
                    d=delay(scenario,t,tape[t,2+path],path,"reply")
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
        m.receive(rc(t),p,h,pr,hr)
        if release is not None and t>=release and first_stop is None and m.state=="stopped":
            first_stop=t-release
        if t in challenges:
            if recover and m.state=="stopped" and not m.terminal:
                try:m.recover(rc(t),"left",lc(t)); recoveries+=1
                except ValueError:pass
            for c in m.issue(rc(t),challenges[t]//FRAME):
                path=int(c.kind=="health")
                schedule(delay(scenario,t,tape[t,6+path],path,"request"),t,("request",path,c))
        if t in frames:
            was=m.state
            output=m.virtual_frame(rc(t),t//FRAME,lc(t),predicted="left",quality_ok=True,revision_clear=True)
            accepted+=int(was=="proposed" and m.state=="authorized" and m.epoch>1)
            intended+=int(active);good+=int(active and output)
            if release is not None and t>=release and output:
                late+=1;latest=t-release
    return dict(intended=intended,good=good,late=late,latest=latest,first_stop=first_stop,
                recoveries=recoveries,accepted=accepted,local_latch=local_latch)


def run(n=200,seed=910):
    if type(n) is not int or n<2 or n%2:raise ValueError("even case count")
    rng=np.random.default_rng(seed)
    cases=[(int(rng.integers(1,2**31)),int(rng.integers(350,700)) if i%2==0 else None) for i in range(n)]
    rows={}
    for s in SCENARIOS:
        c={};summary={}
        for pol in POLICIES:
            outcomes=[(r,case(k,s,pol,r)) for k,r in cases]
            normal=[x for r,x in outcomes if r is None];cancel=[x for r,x in outcomes if r is not None]
            c[pol]=cancel;summary[pol]=summarize(normal,cancel)
        screens={}
        for candidate in ("network_recovery","local_recovery"):
            base="network_no_recovery" if candidate=="network_recovery" else "local_no_recovery"
            screens[candidate]={"vs_matched_no_recovery":compare(c[base],c[candidate]),
                                "vs_network_no_recovery":compare(c["network_no_recovery"],c[candidate]),
                                "normal_gain":summary[candidate]["normal_fraction"]-summary[base]["normal_fraction"]}
        rows[s]={"policies":summary,"screens":screens,
                 "local_isolation_vs_network_recovery":compare(c["network_recovery"],c["local_recovery"])}
    totals={}
    for pol in ("network_recovery","local_recovery"):
        screens=[r["screens"][pol] for r in rows.values()]
        totals[pol]={"macro_normal_gain":float(np.mean([x["normal_gain"] for x in screens])),
                     "observed_pass":all(x["vs_matched_no_recovery"]["observed_no_increase"] and x["vs_network_no_recovery"]["observed_no_increase"] for x in screens) and any(x["normal_gain"]>0 for x in screens),
                     "worse_vs_matched":sum(x["vs_matched_no_recovery"]["worse_episodes"] for x in screens),
                     "worse_vs_network":sum(x["vs_network_no_recovery"]["worse_episodes"] for x in screens)}
    return dict(version="9.1.0",scope="synthetic asynchronous virtual clocks and explicit witnesses; no hardware",seed=seed,episodes_per_scenario=n,
                scenarios=rows,policy_screens=totals,operational_admission=False)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--output",type=Path,required=True);a.add_argument("--episodes",type=int,default=200);a.add_argument("--seed",type=int,default=910)
    args=a.parse_args(); args.output.write_text(json.dumps(run(args.episodes,args.seed),indent=2)+"\n")
