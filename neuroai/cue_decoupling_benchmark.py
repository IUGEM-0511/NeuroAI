"""Reproducible v4.5 matched-cue experiment, validation lock before audit."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import cue_decoupling_data as data
from . import cue_decoupling as m

POLICY=dict(version="4.5.0",split=data.SPLIT,classes=data.CLASS,paired=list(data.PAIRED),
    exclusions={"kaya-9":"upstream ambiguity: NoMT duplicate of another participant's HaLT session"},
    reference="First 20% of annotated recording protocol; explicit negative calibration; same profile across each person's files; early labeled HaLT only for local baseline fitting.",
    window_seconds=data.WIDTH,hop_seconds=data.HOP,persistence=m.PERSIST,
    risk=m.RISK,baseline_grid=list(m.BASE_GRID),direction_grid=list(m.DIRECTION_GRID),
    veto_grid=list(m.WITNESS_GRID),recovery_grid=list(m.RECOVERY_GRID),recovery_direction_grid=[.65,.8],
    match="Within-person same cue category, different instructed task/recording. Not randomized causal identification.",
    sit="Only first 180 offline trials, fixation, observation, idle and non-hand imagery. Rest permitting movement and ambiguous preparation excluded.",
    comparison="Per-state commands, episodes, incorrect side, per-direction negative trials and frames; select on validation only; conservative offline research budgets.",
    release=False)

def rows(phase):
    rr=[];ms={d:data.manifest(d) for d in data.BASE}
    for part,domain,p,task,prefix in data.records():
        if part!=phase:continue
        path=data.ROOT/"features"/f"{domain}-{p}-{task}.npz"
        a=json.loads(path.with_suffix(".json").read_text())
        suffix="_eeg.bdf" if domain=="kaya" else "_eeg.set"
        expect=dict(schema=data.SCHEMA,domain=domain,person=p,task=task,
            sources=[ms[domain][prefix+s] for s in (suffix,"_eeg.json","_channels.tsv","_events.tsv")],sha256=data.hashfile(path))
        if a!=expect:raise ValueError("Feature provenance mismatch")
        with np.load(path,allow_pickle=False) as z:r={k:z[k] for k in z.files}
        n=len(r["ok"])
        if r["x"].shape!=(n,11,4) or any(r[k].shape!=(n,) for k in ("y","cue","trial","tick","pre")) or not np.isfinite(r["x"][r["ok"]]).all() or np.any(np.diff(r["tick"])<=0):
            raise ValueError("Feature shape, quality or chronology invalid")
        if not set(np.unique(r["y"])).issubset(data.CLASS):raise ValueError("Unrecognized state")
        rr.append(dict(r,person=f"{domain}-{p}",task=task))
    for p in sorted({r["person"] for r in rr}):
        z=[r for r in rr if r["person"]==p]
        ref=m.profile(np.concatenate([r["x"][r["pre"]] for r in z]),
            np.concatenate([r["ok"][r["pre"]] for r in z]),np.concatenate([r["y"][r["pre"]] for r in z]))
        for r in z:
            if ref is None:r["ok"][:]=False
            else:r["x"]=m.normalize(r["x"],ref)
    return rr

def lock(p,d):
    canonical=json.loads(json.dumps(d))
    if p.exists() and json.loads(p.read_text())!=canonical:raise ValueError(f"Frozen protocol changed: {p}")
    p.write_text(json.dumps(canonical,indent=2,allow_nan=False)+"\n")

def summary(rows,p):
    a=m.Audit(rows).metric(p)
    per={}
    for person in sorted({r["person"] for r in rows}):
        ix=[i for i,r in enumerate(rows) if r["person"]==person]
        per[person]=m.Audit([rows[i] for i in ix]).metric([p[i] for i in ix])
    # For passive viewing, continuous exposure across cue states, count each
    # command episode only once even if it crosses a cue-class transition.
    n=0;frames=0;active=0
    for r,z in zip(rows,p):
        if r["task"]!="NoMT":continue
        frames+=len(z);active+=int((z>0).sum())
        n+=int(((z>0)&np.r_[True,(np.diff(r["tick"])!=1)|(z[1:]!=z[:-1])]).sum())
    return dict(metrics=a,totals=m.totals(a),budget=m.passes(a),per_person=per,
        continuous_passive=dict(episodes=n,active_frames=active,hours=frames*.1/3600,episodes_per_hour=n*36000/frames if frames else None),
        local_people=sorted({r["person"] for r in rows if r["local"]}))

def restore_counts(rows,base,new):
    restored=lost=wrong_restored=0
    for r,a,b in zip(rows,base,new):
        for t in np.unique(r["trial"][r["y"]==2]):
            q=(r["trial"]==t)&(r["y"]==2);aa=a[q];bb=b[q]
            old=(aa==2).any() and not (aa==1).any()
            nxt=(bb==2).any() and not (bb==1).any()
            restored+=int(not (aa>0).any() and nxt)
            lost+=int(old and not nxt)
        wrong_restored+=int(((a==0)&(b==2)&(r["y"]!=2)).sum())
    return dict(restored_abstained_right_trials=restored,lost_correct_right_trials=lost,
                new_wrong_right_frames=wrong_restored)

def coverage(rows):
    return {r["person"]+"/"+r["task"]:dict(frames=len(r["y"]),quality_rejected=int((~r["ok"]).sum()),
        reference_frames=int(r["pre"].sum()),audit_frames=int((~r["pre"]).sum()),
        trials={str(c):int(len(np.unique(r["trial"][(r["y"]==c)&~r["pre"]]))) for c in np.unique(r["y"])})
        for r in rows}

def run(report):
    report.mkdir(parents=True,exist_ok=True)
    lock(report/"frozen_protocol.json",POLICY)
    fit=rows("fit");val=rows("validation")
    baseline,witness=m.fit(fit);v=m.scores(val,baseline,witness)
    frozen=m.calibrate(v);lock(report/"frozen_thresholds.json",frozen)
    print("FROZEN", {k:{x:y for x,y in a.items() if x!="metrics"}|m.totals(a["metrics"]) for k,a in frozen.items()},flush=True)
    # Only now load independent audit feature values; never reselect thresholds.
    test=rows("audit");a=m.scores(test,baseline,witness)
    lock(report/"coverage.json",dict(fit=coverage(fit),validation=coverage(val),audit=coverage(test)))
    b=frozen["baseline"];bp=[m.baseline_commands(r,b["mt"],b["dt"]) for r in a]
    results={"baseline":summary(a,bp)}
    for name in ("veto","recovery"):
        t=frozen[name];p=[m.protected_commands(r,z,t["vt"],t["rt"],t["st"]) for r,z in zip(a,bp)]
        results[name]=summary(a,p)
        results[name]["paired"]=m.compare(results["baseline"]["metrics"],results[name]["metrics"])
        results[name]["restoration"]=restore_counts(a,bp,p)
        # This is not a release permission. Explicit observed net gain only.
        results[name]["observed_net_gain"]=bool(results[name]["budget"] and results[name]["paired"]["no_increase"] and
            results[name]["totals"]["right_correct"]>results["baseline"]["totals"]["right_correct"] and
            results[name]["totals"]["correct"]>=results["baseline"]["totals"]["correct"])
    out=dict(policy=POLICY,thresholds=frozen,methods=results,matched_cue_auc=m.matched_auc(a),
             validation_matched_cue_auc=m.matched_auc(v),release=False)
    lock(report/"metrics.json",out)
    for k,res in results.items():print(k,res["totals"],"budget",res["budget"],"paired",res.get("paired",{}).get("no_increase"),"right restoration",res.get("restoration"),flush=True)
    print("matched cue AUC",out["matched_cue_auc"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--report",type=Path,default=Path("reports/v4.5.0"))
    run(p.parse_args().report)
