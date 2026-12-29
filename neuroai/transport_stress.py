"""Seeded synthetic fault injection; no EEG labels or real network timing."""
import argparse
import json
from pathlib import Path
import numpy as np
from .authorization_transport import AuthorizationMonitor, signed
KEY=b"virtual-test-only-key-88"
SCENARIOS=("ideal","delay_50","delay_150","jitter","drop","outage","duplicate","reorder","revoke_lost")
POLICIES={"lease_only":(150,150,False),"single_50":(150,50,True),"single_100":(150,100,True)}

def episode(rng,scenario,cancel):
    release=int(rng.integers(7,15))*50 if cancel else 1000
    stop=release if cancel else 1000
    queue={}
    seq=0
    for t in range(0,1000,50):
        if t>stop:break
        kind="revoke" if cancel and t==release else ("confirm" if not seq else "renew")
        m=signed(KEY,1,"left",seq,t,kind)
        seq+=1
        if scenario=="revoke_lost" and kind=="revoke":continue
        if scenario=="drop" and rng.random()<.15:continue
        if scenario=="outage" and 300<=t<650:continue
        delay=0
        if scenario=="delay_50":delay=50
        if scenario=="delay_150":delay=150
        if scenario=="jitter":delay=int(rng.choice([0,50,100,150]))
        if scenario=="reorder":delay=100 if seq%3==2 else 0
        queue.setdefault(t+delay,[]).append(m)
        if scenario=="duplicate":queue.setdefault(t+delay+100,[]).append(m)
        if kind=="revoke":break
    return release,queue

def run(n=300,seed=880):
    out={}
    for scenario in SCENARIOS:
        rng=np.random.default_rng(seed)
        cases=[(i%2==0,*episode(rng,scenario,i%2==0)) for i in range(n)]
        out[scenario]={}
        for name,(lease,age,one) in POLICIES.items():
            total=good=normal_total=normal_good=late=episodes_late=max_late=0
            stop_reasons={}
            for cancel,release,queue in cases:
                monitor=AuthorizationMonitor(KEY,lease_ms=lease,max_age_ms=age,single_use=one)
                monitor.begin(0,"left")
                had_late=False
                for t in range(0,1250,50):
                    monitor.receive(t,queue.get(t,[]))
                    active=t<release and t<1000
                    total+=int(active)
                    normal_total+=int(active and not cancel)
                    # Receiver can request frames after release; user intent is
                    # hidden from receiver, only synthetic truth knows release.
                    emitted=monitor.virtual_frame(t,predicted="left",quality_ok=True,revision_clear=True)
                    good+=int(emitted and active)
                    normal_good+=int(emitted and active and not cancel)
                    if cancel and t>=release and emitted:
                        late+=1
                        had_late=True
                        max_late=max(max_late,t-release)
                episodes_late+=int(had_late)
                stop_reasons[monitor.reason]=stop_reasons.get(monitor.reason,0)+1
            out[scenario][name]=dict(episodes=n,cancel_episodes=sum(c[0] for c in cases),
                intended_frames=total,emitted_intended=good,intended_fraction=good/total,
                normal_intended_frames=normal_total,normal_emitted=normal_good,
                normal_fraction=normal_good/normal_total if normal_total else None,
                post_release_frames=late,episodes_post_release=episodes_late,
                max_post_release_ms=max_late if late else None,final_reasons=stop_reasons)
    return dict(version="8.8.0",scope="synthetic clock/fault injection, not real cancellation or network guarantees",
                seed=seed,step_ms=50,policies=POLICIES,scenarios=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--episodes",type=int,default=300)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.episodes),indent=2)+"\n")
