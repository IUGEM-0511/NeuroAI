"""Export public aggregate-only results; keep participant-level data local."""
import argparse
import json
from pathlib import Path

import numpy as np

SCORE_KEYS=("mean_subject_balanced_accuracy","std_subject_balanced_accuracy","pooled_accuracy",
            "pooled_balanced_accuracy","n_trials","n_subjects_with_epochs","n_subjects_scored","confusion_matrix")


def aggregate_score(score):
    return {k:score[k] for k in SCORE_KEYS}


def public_calibration(m):
    base=m["zero_shot"];full=m["budgets"]["full"]["metrics"]
    a={p["subject"]:p["balanced_accuracy"] for p in base["per_subject"]}
    b={p["subject"]:p["balanced_accuracy"] for p in full["per_subject"]}
    delta=np.array([b[s]-a[s] for s in sorted(a.keys()&b.keys())])
    q=np.quantile(np.random.default_rng(42).choice(delta,(10000,len(delta)),replace=True).mean(1),[.025,.975])
    out={k:m[k] for k in ("version","protocol","selection","source","portable_predictions_verified","zero_shot_selective")}
    out["privacy"]="Aggregate only: no participant-level metrics, file identities, individual selection details or personal model weights."
    out["session_totals"]={}
    for session,manifest in [("T",m["calibration_manifest"]),("E",m["evaluation_manifest"])]:
        out["session_totals"][session]={k:sum(row[k] for row in manifest) for k in ("annotated","excluded_artifact","excluded_quality","retained")}
        out["session_totals"][session]["participants"]=len(manifest)
    out["zero_shot"]=aggregate_score(base)
    out["paired_bootstrap_interval"]=q.tolist()
    out["budgets"]={n:{"metrics":aggregate_score(v["metrics"]),"calibration_trials":v["calibration_trials"],
                        "selective":v["selective"],
                        "candidate_diagnostics":{k:aggregate_score(s) for k,s in v["candidate_diagnostics"].items()}}
                    for n,v in m["budgets"].items()}
    return out


def public_replay(r):
    out={k:r[k] for k in ("version","protocol","limitations","single_window_cpu_ms") }
    if "canonical_batch_comparison" in r:out["canonical_batch_comparison"]=r["canonical_batch_comparison"]
    out["windows"]={offset:{"metrics":aggregate_score(v["metrics"]),"scheduled":v["scheduled"],
                            "rejected":v["rejected"],"threshold_0_8":v["threshold_0_8"]}
                    for offset,v in r["windows"].items()}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",default="reports/v0.5.0")
    p.add_argument("--output",default="reports/v0.5.0/public");a=p.parse_args()
    source=Path(a.input);dest=Path(a.output);dest.mkdir(parents=True,exist_ok=True)
    m=public_calibration(json.loads((source/"metrics.json").read_text()))
    r=public_replay(json.loads((source/"replay_metrics.json").read_text()))
    for name,value in [("metrics.json",m),("replay_metrics.json",r)]:
        (dest/name).write_text(json.dumps(value,indent=2)+"\n")
    from .calibration_report import render
    render(dest)

if __name__=="__main__":main()
