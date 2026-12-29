"""Real behavioral revision timing with simulated authorization transport.

No real consent, cancellation, device or measured EEG latency in this replay.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .revision_evidence_data import parse,verified
from .continuous_authorization import ContinuousAuthorizationGate,Witness
from .revision_guard import RevisionEvidence
from .revocable_intent import Phase

def replay(revision_ms,delay_ms,lease_ms,step=50,strict=False):
    """User-held witness ceases at measured behavior proxy time; explicit cancel
    may arrive late or be lost. Heartbeat and output clock assumed synchronous.
    """
    g=ContinuousAuthorizationGate(lease_ms=lease_ms,ttl_ms=10000,grace_ms=100,spacing_ms=step,require_current_witness=strict)
    clear=dict(prediction="left",confidence=.9,quality=True,revision=RevisionEvidence.CLEAR)
    g.frame(0,**clear);token=g.proposal.token;seq=0;outputs=[]
    for now in range(step,10001,step):
        cancelled=delay_ms is not None and now>=revision_ms+delay_ms
        w=Witness(token,seq,now,True) if now<revision_ms else None
        if w is not None:seq+=1
        result=g.frame(now,**clear,witness=w,cancel=cancelled,emit=True)
        if result is not None:outputs.append(result.time_ms)
        if g.phase in (Phase.CANCELLED,Phase.EXPIRED,Phase.STOPPED,Phase.UNCERTAIN):break
        if g.phase is Phase.PROPOSED and now>=revision_ms:
            # A first confirmation never arrived before the revision; no outputs.
            break
    late=[x for x in outputs if x>=revision_ms]
    return dict(after=len(late),last_late_ms=max(late)-revision_ms if late else 0,outputs=len(outputs))

def run(meta,manifest):
    times=[];excluded=0
    for r in manifest:
        if not r["path"].endswith("_beh.csv"):continue
        p=Path(meta)/r["path"];verified(p,r);rows,e=parse(p);excluded+=e
        # Exact same chronological 60/40 split as v8.6.
        times.extend(1000*(z.change-z.move) for z in rows[int(len(rows)*.6):] if z.label)
    within=[v for v in times if 0<v<10000]
    results=[]
    for lease in (100,250,500):
        for delay in (0,100,250,500,None):
            values=[replay(time,delay,lease) for time in within];n=len(values)
            results.append(dict(lease_ms=lease,delay_ms=delay,n=n,any_after=sum(v["after"]>0 for v in values),fraction_any=float(np.mean([v["after"]>0 for v in values])),total_after=sum(v["after"] for v in values),max_last_late_ms=max(v["last_late_ms"] for v in values)))
    for delay in (0,100,250,500,None):
        values=[replay(time,delay,250,strict=True) for time in within]
        results.append(dict(lease_ms=250,strict_current_witness=True,delay_ms=delay,n=len(values),any_after=sum(v["after"]>0 for v in values),fraction_any=float(np.mean([v["after"]>0 for v in values])),total_after=sum(v["after"] for v in values),max_last_late_ms=max(v["last_late_ms"] for v in values)))
    return dict(source="MetaRDK prior behavioral checkpoint; revision timing only",held_revision_events=len(times),within_horizon=len(within),outside_horizon=len(times)-len(within),excluded_source_trials=excluded,policy="50 ms frames, independent heartbeat ends at proxy revision; lost/delayed cancel simulated; no measured user authorization or hardware latency",results=results)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--meta",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(run(a.meta,json.loads(a.manifest.read_text())),indent=2)+"\n")
