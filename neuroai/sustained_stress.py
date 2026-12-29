"""Paired synthetic stress: no hardware/network timing or actual consent measured."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import beta
from .revoke_recovery import DualAuthorization,RECOVERABLE as OLD_FAULTS
from .authorization_transport import signed
from .revoke_recovery_stress import latency,safety_latency,MAIN,SAFE
from .sustained_authorization import SustainedAuthorization,sign,RECOVERABLE
TICK=5;FRAME=50;END=1000;HEART=10
SCENARIOS=("ideal","main_50ms","jitter","drop","main_outage","duplicate","reorder","main_revoke_lost","safety_outage","both_outage","both_revoke_lost","delay_safety_outage","delay_both_revoke_lost","safety_slow","safety_drop","health_only_loss","main_5ms_drop","main_fast_jitter")
POLICIES=("v89_dual","v89_recovery","health_no_recovery","health_explicit_recovery","health_tick0_recovery","health_age5_recovery")
def due(t,delay):return int(math.ceil((t+delay)/TICK)*TICK)
def slat(s,t,u,kind):
    if s=="safety_slow":return 40
    if s=="safety_drop":return None if u<.25 else 5
    if s=="health_only_loss" and kind=="health" and 300<=t<650:return None
    if kind=="health" and s in ("both_revoke_lost","delay_both_revoke_lost"):return 5
    return safety_latency(s,t)
def case(seed,s,policy,release):
    rng=np.random.default_rng(seed);tape=rng.random((1451,3));health=policy.startswith("health");recovery=policy.endswith("recovery") and policy!="health_no_recovery"
    session=f"virtual-session-{seed:012d}";strict_age={"health_tick0_recovery":0,"health_age5_recovery":5}.get(policy)
    m=SustainedAuthorization(MAIN,SAFE,session,recovery_frame_age_ms=strict_age) if health else DualAuthorization(MAIN,SAFE)
    ep=m.begin(0,"left");sender_epoch=ep;health_epoch=ep;seq=0;hseq=0;next_send=0
    proposal=None;safety_proposal=None;last_recover=-200;queue=defaultdict(list);sq=defaultdict(list)
    intended=good=late=0;latest=None;recoveries=accepted=0;status_at_release=None
    def packet(key,epoch,seq,t,kind):
        return sign(key,session,epoch,"left",seq,t,kind) if health else signed(key,epoch,"left",seq,t,kind)
    def send(t,kind):
        nonlocal seq,next_send
        delay=latency(s,t,seq,kind,tape[t,0],tape[t,1])
        if s=="main_5ms_drop":delay=None if tape[t,0]<.15 else 5
        if s=="main_fast_jitter":delay=(0,5,10,25)[int(tape[t,0]*4)]
        pkt=packet(MAIN,sender_epoch,seq,t,kind)
        if delay is not None:
            at=due(t,delay);queue[at].append(pkt)
            if s=="duplicate":queue[at+100].append(pkt)
        if kind=="revoke":
            sd=slat(s,t,tape[t,2],"revoke")
            if sd is not None:sq[due(t,sd)].append(packet(SAFE,health_epoch,hseq,t,"revoke"))
        seq+=1;next_send=t+FRAME
    for t in range(0,1300,TICK):
        active=t<END and (release is None or t<release)
        # Real-valued release time (integer ms) between receiver ticks; the
        # next receive tick batches arrived messages before virtual output.
        if release is not None and t-TICK<release<=t:send(release,"revoke")
        if safety_proposal is not None and t==safety_proposal[1]:
            health_epoch=safety_proposal[0];hseq=0;safety_proposal=None
        if health and t%HEART==0:
            # Liveness can continue after withdrawal: not consent evidence.
            sd=slat(s,t,tape[t,2],"health")
            if sd is not None:sq[due(t,sd)].append(packet(SAFE,health_epoch,hseq,t,"health"))
            hseq+=1
        if active:
            if proposal is not None and t==proposal[1]:
                sender_epoch=proposal[0];seq=0;next_send=t;proposal=None
            if t==next_send:send(t,"confirm" if seq==0 else "renew")
        was_proposed=m.state=="proposed"
        m.receive(t,queue.pop(t,()),sq.pop(t,()))
        if was_proposed and m.state=="authorized" and m.epoch>1:accepted+=1
        if release is not None and t>=release and status_at_release is None and m.state=="stopped":status_at_release=t-release
        if t%FRAME==0:
            emit=m.virtual_frame(t,predicted="left",quality_ok=True,revision_clear=True)
            intended+=int(active);good+=int(active and emit)
            if release is not None and t>=release and emit:
                late+=1;latest=t-release if latest is None else max(latest,t-release)
        # New epoch proposal, then synthetic 10ms notification and 25ms
        # conscious re-confirmation. Receiver never observes true intent.
        allowed=RECOVERABLE if health else OLD_FAULTS
        if recovery and t<END and m.state=="stopped" and m.reason in allowed and not m.veto and t-last_recover>=150:
            try:ep=m.recover(t,"left")
            except ValueError:continue
            recoveries+=1;last_recover=t;proposal=(ep, int(math.ceil((t+35+strict_age)/FRAME)*FRAME-strict_age) if strict_age is not None else t+35);safety_proposal=(ep,t+10);next_send=-1
    return dict(intended=intended,good=good,late=late,latest=latest,first_stop=status_at_release,recoveries=recoveries,accepted=accepted)

def compare(base,candidate):
    if len(base)!=len(candidate) or not base:raise ValueError("paired cases")
    worse=sum(c["late"]>b["late"] or (c["latest"] if c["latest"] is not None else -1)>(b["latest"] if b["latest"] is not None else -1) for b,c in zip(base,candidate))
    newly_affected=sum(b["late"]==0 and c["late"]>0 for b,c in zip(base,candidate))
    n=len(base);upper=float(beta.ppf(.95,worse+1,n-worse)) if worse<n else 1.
    return dict(pairs=n,worse_episodes=int(worse),newly_affected=int(newly_affected),one_sided_95_upper_worse_probability=upper,observed_no_increase=worse==0)
def summarize(normal,cancel):
    return dict(normal_intended=sum(r["intended"] for r in normal),normal_emitted=sum(r["good"] for r in normal),normal_fraction=sum(r["good"] for r in normal)/sum(r["intended"] for r in normal),
        post_release_frames=sum(r["late"] for r in cancel),affected_episodes=sum(r["late"]>0 for r in cancel),max_post_release_ms=max((r["latest"] for r in cancel if r["latest"] is not None),default=None),first_stop_observed_p95_ms=float(np.quantile([r["first_stop"] for r in cancel if r["first_stop"] is not None],.95)) if any(r["first_stop"] is not None for r in cancel) else None,
        recoveries=sum(r["recoveries"] for r in normal+cancel),accepted_reconfirmations=sum(r["accepted"] for r in normal+cancel))
def run(n=300,seed=900):
    if n<2 or n%2:raise ValueError("even number")
    rng=np.random.default_rng(seed);cases=[(int(rng.integers(1,2**31)),int(rng.integers(350,700)) if i%2==0 else None) for i in range(n)]
    out={}
    for s in SCENARIOS:
        groups={};rows={}
        for pol in POLICIES:
            r=[(rel,case(k,s,pol,rel)) for k,rel in cases]
            normal=[a for rel,a in r if rel is None];cancel=[a for rel,a in r if rel is not None]
            groups[pol]=cancel;rows[pol]=summarize(normal,cancel)
        against_v89=compare(groups["v89_dual"],groups["health_explicit_recovery"])
        against_health=compare(groups["health_no_recovery"],groups["health_explicit_recovery"])
        screens={}
        for pol in ("health_explicit_recovery","health_tick0_recovery","health_age5_recovery"):
            screens[pol]=dict(vs_v89=compare(groups["v89_dual"],groups[pol]),vs_health=compare(groups["health_no_recovery"],groups[pol]),
                normal_gain_vs_health=rows[pol]["normal_fraction"]-rows["health_no_recovery"]["normal_fraction"])
        out[s]=dict(policies=rows,recovery_vs_v89=against_v89,recovery_vs_health=against_health,normal_gain_vs_health=rows["health_explicit_recovery"]["normal_fraction"]-rows["health_no_recovery"]["normal_fraction"],screens=screens)
    admit=all(x["recovery_vs_v89"]["observed_no_increase"] and x["recovery_vs_health"]["observed_no_increase"] for x in out.values()) and any(x["normal_gain_vs_health"]>0 for x in out.values())
    screens={pol:dict(observed_pass=all(x["screens"][pol]["vs_v89"]["observed_no_increase"] and x["screens"][pol]["vs_health"]["observed_no_increase"] for x in out.values()) and any(x["screens"][pol]["normal_gain_vs_health"]>0 for x in out.values()),overall_normal_gain=float(np.mean([x["screens"][pol]["normal_gain_vs_health"] for x in out.values()]))) for pol in ("health_explicit_recovery","health_tick0_recovery","health_age5_recovery")}
    return dict(version="9.0.0",candidate_screens=screens,seed=seed,episodes_per_scenario=n,scope="synthetic path faults/shared clock; no deployment approval",observed_recovery_screen=admit,operational_admission=False,scenarios=out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--episodes",type=int,default=300);p.add_argument("--seed",type=int,default=900);a=p.parse_args();a.output.write_text(json.dumps(run(a.episodes,a.seed),indent=2)+"\n")
