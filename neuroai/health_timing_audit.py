"""Reproduce the v9.2 four-case audit and v9.3 timing/observability bounds."""
import argparse,json
from pathlib import Path
from .local_recovery_stress import SCENARIOS,ISOLATED,replay,cases,worse
from .active_health_stress import POLICIES,replay_active

def audit():
    rows=[]
    counts={}
    for s in SCENARIOS+("all_false_without_outage",):
        counts[s]=0
        for seed,release in cases(160,924):
            if release is None:continue
            base=replay(seed,s,"local_no_recovery",release)
            old=replay(seed,s,ISOLATED,release)
            if worse(base,old):
                counts[s]+=1
                rows.append(dict(scenario=s,seed=seed,release=release,baseline=base,
                    isolated=replay(seed,s,ISOLATED,release,trace=True),
                    candidates={p:replay_active(seed,s,p,release,trace=True) for p in POLICIES}))
    if len(rows)!=4 or counts["variable_delay"]!=3 or counts["drop"]!=1:
        raise RuntimeError("v9.2 benchmark parity failed")
    result=dict(seed=924,cases_scanned=2240,scenario_counts=counts,cases=rows,
                residual_worse={p:sum(worse(c["baseline"],c["candidates"][p]) for c in rows) for p in POLICIES})
    return result

def sensitivity(rows):
    lags=[]
    for lag in (0,1,2,3,5,10,20):
        outcomes=[replay_active(c["seed"],c["scenario"],"diagnostic_commit_all",c["release"],commit_lag_override=lag) for c in rows]
        lags.append(dict(lag=lag,worse_cases=sum(worse(c["baseline"],r) for c,r in zip(rows,outcomes)),late_frames=sum(r["late"] for r in outcomes)))
    paired=[]
    for seed,release in cases(120,934):
        if release is None:continue
        a=replay_active(seed,"common_unobservable","diagnostic_commit_all",None,trace=True)
        b=replay_active(seed,"common_unobservable","diagnostic_commit_all",release,trace=True)
        paired.append(dict(seed=seed,release=release,
            same_observed_frame_snapshots=a["observed_frames"]==b["observed_frames"],
            same_emitted_schedule=[r["t"] for r in a["observed_frames"] if r["output"]]==[r["t"] for r in b["observed_frames"] if r["output"]],
            late_frames=b["late"]))
    return dict(scope="synthetic sensitivity only; optimistic zero-lag is not hardware proof",
        lag_sweep=lags,counterfactual_pairs=len(paired),
        matching_observed_frame_snapshots=sum(x["same_observed_frame_snapshots"] for x in paired),
        matching_emitted_schedule=sum(x["same_emitted_schedule"] for x in paired),
        post_release_frames=sum(x["late_frames"] for x in paired),cases=paired)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--audit-output",type=Path,required=True)
    p.add_argument("--timing-output",type=Path,required=True)
    a=p.parse_args();r=audit()
    a.audit_output.write_text(json.dumps(r,indent=2)+"\n")
    a.timing_output.write_text(json.dumps(sensitivity(r["cases"]),indent=2)+"\n")
