"""Deterministic synthetic dual-channel fault experiment, not human/device data."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .authorization_transport import AuthorizationMonitor,signed
from .revoke_recovery import DualAuthorization,RECOVERABLE
MAIN=b"virtual-primary-key-89"; SAFE=b"virtual-safety-key-89"
SCENARIOS=("ideal","main_50ms","jitter","drop","main_outage","duplicate","reorder","main_revoke_lost","safety_outage","both_outage","both_revoke_lost","delay_safety_outage","delay_both_revoke_lost")
POLICIES=("single_path","dual_no_recovery","dual_explicit_recovery")
FRAME=50;TICK=5;END=1000

def latency(scenario,t,seq,kind,u,v):
    if scenario in ("main_50ms","delay_safety_outage","delay_both_revoke_lost"):
        return None if scenario=="delay_both_revoke_lost" and kind=="revoke" else 50
    if scenario=="jitter":return (0,25,50,100)[int(u*4)]
    if scenario=="drop" and u<.15:return None
    if scenario in ("main_outage","both_outage") and 300<=t<650:return None
    if scenario=="reorder" and seq%3==1:return 100
    if scenario in ("main_revoke_lost","both_revoke_lost") and kind=="revoke":return None
    return 0

def safety_latency(scenario,t):
    if scenario in ("safety_outage","both_outage","delay_safety_outage") and 300<=t<650:return None
    if scenario in ("both_revoke_lost","delay_both_revoke_lost"):return None
    return 5

def case(seed,scenario,policy,release):
    # Per-time random tape shared by policies; no policy chooses fault outcomes.
    rng=np.random.default_rng(seed);tape=rng.random((int(1400/TICK)+1,2))
    dual=policy!="single_path"; recovery=policy=="dual_explicit_recovery"
    m=DualAuthorization(MAIN,SAFE) if dual else AuthorizationMonitor(MAIN)
    epoch=m.begin(0,"left");seq=0;next_send=0;sender_epoch=epoch
    proposal=None;last_recovery=-200;queue=defaultdict(list);sq=defaultdict(list)
    normal=good=late=0;max_late=None;recoveries=confirmed=accepted=0;stop=None
    cancel=release is not None
    def send(t,kind):
        nonlocal seq,next_send
        u,v=tape[t//TICK]
        delay=latency(scenario,t,seq,kind,u,v)
        packet=signed(MAIN,sender_epoch,"left",seq,t,kind)
        if delay is not None:
            queue[t+delay].append(packet)
            if scenario=="duplicate":queue[t+delay+100].append(packet)
        if kind=="revoke" and dual:
            sd=safety_latency(scenario,t)
            if sd is not None:sq[t+sd].append(signed(SAFE,sender_epoch,"left",seq,t,"revoke"))
        seq+=1;next_send=t+FRAME
    for t in range(0,1300,TICK):
        active=t<END and (not cancel or t<release)
        # A new proposal is simulated as reaching an independent participant
        # immediately; an explicit simulated confirmation takes 25 ms.
        if cancel and t==release:send(t,"revoke")
        if active:
            if proposal is not None and t==proposal[1]:
                sender_epoch=proposal[0];seq=0;next_send=t;proposal=None;confirmed+=1
            if t==next_send:send(t,"confirm" if seq==0 else "renew")
        was_proposed=m.state=="proposed"
        if dual:m.receive(t,queue.pop(t,()),sq.pop(t,()))
        else:m.receive(t,queue.pop(t,()))
        if was_proposed and m.state=="authorized" and m.epoch>1:accepted+=1
        if cancel and t>=release and m.state=="stopped" and stop is None:stop=t-release
        if t%FRAME==0:
            emit=m.virtual_frame(t,predicted="left",quality_ok=True,revision_clear=True)
            normal+=int(active);good+=int(active and emit)
            if cancel and t>=release and emit:
                late+=1;max_late=t-release if max_late is None else max(max_late,t-release)
        if recovery and t<END and m.reason in RECOVERABLE and m.state=="stopped" and not m.veto and t-last_recovery>=150:
            # Receiver may propose even after release; user will not confirm.
            try:
                ep=m.recover(t,"left")
            except ValueError:continue
            recoveries+=1;last_recovery=t;proposal=(ep,t+25)
            # Sender stops old renewals while re-confirmation is pending.
            next_send=-1
    return dict(intended=normal,good=good,late=late,max_late=max_late,stop=stop,recoveries=recoveries,confirmations=confirmed,accepted_reconfirmations=accepted)

def run(n=300,seed=890):
    if n<2 or n%2:raise ValueError("even episode count")
    rng=np.random.default_rng(seed)
    episodes=[(int(rng.integers(1,2**31)),int(rng.integers(70,140))*TICK if i%2==0 else None) for i in range(n)]
    out={}
    for s in SCENARIOS:
        out[s]={}
        for p in POLICIES:
            records=[(rel,case(k,s,p,rel)) for k,rel in episodes]
            normal=[r for rel,r in records if rel is None];cancel=[r for rel,r in records if rel is not None]
            late=[r for r in cancel if r["late"]];stops=[r["stop"] for r in cancel if r["stop"] is not None]
            out[s][p]=dict(episodes=n,cancel_episodes=len(cancel),normal_intended=sum(r["intended"] for r in normal),
                normal_emitted=sum(r["good"] for r in normal),normal_fraction=sum(r["good"] for r in normal)/sum(r["intended"] for r in normal),
                post_release_frames=sum(r["late"] for r in cancel),episodes_post_release=len(late),
                latest_output_after_release_ms=max((r["max_late"] for r in late),default=None),
                first_stop_observed_p95_ms=float(np.quantile(stops,.95)) if stops else None,stop_observed=len(stops),
                recovery_proposals=sum(r["recoveries"] for _,r in records),explicit_reconfirmations_sent=sum(r["confirmations"] for _,r in records),explicit_reconfirmations_accepted=sum(r["accepted_reconfirmations"] for _,r in records))
    risk_gate={s:dict(recovery_no_more_post_release=out[s]["dual_explicit_recovery"]["post_release_frames"]<=out[s]["dual_no_recovery"]["post_release_frames"], normal_fraction_gain=out[s]["dual_explicit_recovery"]["normal_fraction"]-out[s]["dual_no_recovery"]["normal_fraction"]) for s in SCENARIOS}
    return dict(version="8.9.0",risk_gate=risk_gate,recovery_default_admitted=False,seed=seed,tick_ms=TICK,frame_ms=FRAME,scope="synthetic shared clock; idealized independent participant witness and challenge delivery, no measured networks",scenarios=out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--episodes",type=int,default=300);a=p.parse_args();a.output.write_text(json.dumps(run(a.episodes),indent=2)+"\n")
