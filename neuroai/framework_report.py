"""Aggregate-only HTML report for the v1 research framework."""
import argparse,json
from pathlib import Path
from html import escape

def report(d):
    o,n=(d["bnci2a"][v] for v in ("v09","v10"))
    pct=lambda x:f"{x*100:.2f}%";f=lambda x:f"{x:.3f}"
    rows=[("Five-state mean-participant BA",pct(o["five_state"]["mean_subject_balanced_accuracy"]),pct(n["five_state"]["mean_subject_balanced_accuracy"])),
        ("Idle event rate",pct(o["idle_command_window_rate"]),pct(n["idle_command_window_rate"])),
        ("Active issued accuracy",pct(o["active_issued_accuracy"]),pct(n["active_issued_accuracy"])),
        ("Correct active events",str(o["active_correct_commands"]),str(n["active_correct_commands"])),
        ("Trial coverage",pct(o["correct_trial_coverage"]),pct(n["correct_trial_coverage"])),
        ("Unscored events",str(o["unscored_command_events"]),str(n["unscored_command_events"])),
        ("Conditional first correct delay, s",f(o["median_first_correct_delay_s"]),f(n["median_first_correct_delay_s"]))]
    t=d["transfer"];transfer=[(label,pct(t[key]["mean_subject_balanced_accuracy"]),str(t[key]["n_windows"]))
        for key,label in (("zero_target_calibration","Pooled, zero target T"),("one_target_T_run","Pooled + first target T run"),("full_T_hybrid_reference","Full T hybrid reference"))]
    rest=[]
    for cohort,states in d["rest"].items():
        for k,r in states.items():
            rest.append((cohort,k.replace("_"," "),str(r["recordings"]),f(r["model_minutes"]),str(r["v09_events"]),str(r["v10_events"]),
                         f(r["v09_events_per_model_minute"]),f(r["v10_events_per_model_minute"])))
    def table(head,items):
        return "<table><thead><tr>"+"".join("<th>"+escape(c)+"</th>" for c in head)+"</tr></thead><tbody>"+"".join(
          "<tr>"+"".join("<td>"+escape(c)+"</td>" for c in r)+"</tr>" for r in items)+"</tbody></table>"
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroAI v1.0.0 | Research benchmark</title><style>
body{font:16px system-ui,sans-serif;background:#eef3f7;color:#182b3b;margin:0;padding:24px}main{max-width:1060px;background:white;margin:auto;padding:30px;border-radius:12px}
h2{margin-top:2em}p{line-height:1.6}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px;text-align:left;border-bottom:1px solid #d8e1e8}th{background:#e6eef4}.note{padding:16px;background:#eef4f8;border-left:4px solid #327785}
</style><main><h1>NeuroAI v1.0.0 research framework</h1>"""+f"""
<p>{escape(d["protocol"])}</p>
<h2>Paired E replay</h2><div class="scroll">{table(["Metric","v0.9","v1.0"],rows)}</div>
<p>Historical cross-session regression with {n["continuous_windows"]:,} windows and {n["eligible_trials"]:,} eligible trials.
Default conservative policy restores the v0.8 command decisions; five-state display scores remain the frozen v0.9 hybrid.</p>
<h2>Exploratory cross-person calibration experiment</h2>
<div class="scroll">{table(["Condition","Mean participant BA","Labeled windows"],transfer)}</div>
<p>Each pooled fit excludes one target's T data; the one-run condition fits a local classifier only on the first T run with fixed 50/50 probability fusion. {t["total_target_first_run_labeled_windows"]:,} target first-run windows across nine folds. Full T hybrid reference has a different architecture and more data. The target E data only score predictions; earlier research used this same historical cohort, so this is not a blind dataset.</p>
<h2>External resting EEG</h2><div class="scroll">{table(["Cohort","Baseline","Files","Model-min","v0.9 events","v1.0 events","v0.9 / min","v1.0 / min"],rest)}</div>
<div class="note">Model-minutes measure recording × frozen model exposure, not unique people or independent recording minutes.
Command accuracy is conditional on emission, and unscored transitions/artifact windows are not all known errors. No medical, clinical, or safety-critical control claims. Only aggregate metrics shown.</div></main></html>"""

def main():
    p=argparse.ArgumentParser();p.add_argument("--directory",default="reports/v1.0.0");a=p.parse_args()
    folder=Path(a.directory);d=json.loads((folder/"metrics.json").read_text());(folder/"report.html").write_text(report(d))
if __name__=="__main__":main()
